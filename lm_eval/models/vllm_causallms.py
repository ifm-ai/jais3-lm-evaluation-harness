from __future__ import annotations

import logging
import os
from collections import Counter, defaultdict
from importlib.metadata import version
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import jinja2
from more_itertools import distribute
from packaging.version import parse as parse_version
from tqdm import tqdm
from vllm import LLM, SamplingParams, TokensPrompt
from vllm.lora.request import LoRARequest

from lm_eval.api.model import GenerationWithMetadata, TemplateLM
from lm_eval.api.registry import register_model
from lm_eval.models.utils import (
    DEFAULT_MAX_LENGTH,
    Collator,
    _add_special_kwargs,
    compile_think_end_token,
    configure_pad_token,
    handle_stop_sequences,
    has_bos_prefix,
    maybe_truncate,
    normalize_gen_kwargs,
    postprocess_generated_text,
    resolve_max_length,
    split_reasoning,
    undistribute,
)
from lm_eval.utils import (
    get_rolling_token_windows,
    make_disjoint_window,
)


if parse_version(version("vllm")) >= parse_version("0.8.3"):
    try:
        # Moved since vllm-project/vllm#30200
        from vllm.renderers.hf import resolve_chat_template as resolve_hf_chat_template
    except ImportError:
        from vllm.entrypoints.chat_utils import resolve_hf_chat_template

try:
    # Moved since vllm-project/vllm#29793
    from vllm.tokenizers import get_tokenizer  # type: ignore
except ModuleNotFoundError:
    from vllm.transformers_utils.tokenizer import get_tokenizer

if TYPE_CHECKING:
    import re

    from transformers import PreTrainedTokenizerBase

    from lm_eval.api.instance import Instance

eval_logger = logging.getLogger(__name__)


TRUNCATION_SIDES = ("none", "left", "right", "middle")


def _range_stats(values, fmt="{:,.0f}", unit=""):
    """'min – max (mean m)' for a non-empty list of numbers."""
    lo, hi, mean = min(values), max(values), sum(values) / len(values)
    if lo == hi:
        return f"{fmt.format(lo)}{unit}"
    return f"{fmt.format(lo)}{unit} – {fmt.format(hi)}{unit} (mean {fmt.format(mean)}{unit})"


def _pct(count, total):
    return f"{count:,} / {total:,} ({100 * count / total:.1f}%)"


@register_model("vllm")
class VLLM(TemplateLM):
    _DEFAULT_MAX_LENGTH = DEFAULT_MAX_LENGTH
    tokenizer: PreTrainedTokenizerBase

    def __init__(
        self,
        pretrained: str,
        dtype: Literal["float16", "bfloat16", "float32", "auto"] = "auto",
        revision: str | None = None,
        trust_remote_code: bool = False,
        tokenizer: str | None = None,
        tokenizer_mode: Literal["auto", "slow"] = "auto",
        tokenizer_revision: str | None = None,
        add_bos_token: bool | None = None,
        prefix_token_id: int | None = None,
        tensor_parallel_size: int = 1,
        quantization: str | None = None,
        max_gen_toks: int = 256,
        batch_size: str | int = "auto",
        max_batch_size=None,
        max_length: int | None = None,
        max_model_len: int | None = None,
        seed: int = 1234,
        data_parallel_size: int = 1,
        lora_local_path: str | None = None,
        # VLLM: enable thinking tags in the prompt.
        enable_thinking: bool | None = None,
        chat_template_args: dict | None = None,
        # End marker for thinking tags - splits to get response after this token (if provided).
        # Interpreted as a regex; the response starts after its LAST match.
        think_end_token: str | None = None,
        # Attach per-request completion metadata (reasoning split, token counts,
        # finish reason) to `Instance.generation_metadata`.
        log_completion_metadata: bool = False,
        max_lora_rank: int = 16,
        # Prompts that leave less than min_gen_toks of room in the context window
        # raise ("none", the default) or are cut from this side to leave exactly
        # min_gen_toks. Prompts are never cut to make room for max_gen_toks.
        truncation_side: Literal["none", "left", "right", "middle"] = "none",
        min_gen_toks: int = 1,
        **kwargs,
    ):
        super().__init__()

        if not find_spec("vllm"):
            raise ModuleNotFoundError(
                "attempted to use 'vllm' LM type, but package `vllm` is not installed. "
                "Please install vllm via `pip install lm-eval[vllm]` or `pip install -e .[vllm]`"
            )
        if "swap_space" in kwargs:
            eval_logger.warning("swap_space is no longer supported by vLLM; ignoring.")
            kwargs.pop("swap_space")

        assert max_length is None or max_model_len is None, (
            "Either max_length or max_model_len may be provided, but not both"
        )
        if "device" in kwargs:
            eval_logger.warning(
                "The `device` argument is ignored by the vLLM backend. To select "
                "which GPU(s) vLLM can use, set the `CUDA_VISIBLE_DEVICES` "
                "environment variable before running lm-eval."
            )
            kwargs.pop("device")
        self.think_end_token = compile_think_end_token(think_end_token)
        self.log_completion_metadata = log_completion_metadata
        self._max_length = max_model_len if max_model_len is not None else max_length
        self.tensor_parallel_size = int(tensor_parallel_size)
        # truncation strategy for prompts that leave less than min_gen_toks of room
        if truncation_side not in TRUNCATION_SIDES:
            raise ValueError(
                f"truncation_side must be one of {TRUNCATION_SIDES}, got {truncation_side!r}"
            )
        if int(min_gen_toks) < 1:
            raise ValueError(f"min_gen_toks must be at least 1, got {min_gen_toks}")
        self.truncation_side = truncation_side
        self.min_gen_toks = int(min_gen_toks)
        self.data_parallel_size = int(data_parallel_size)
        if self.data_parallel_size > 1 and kwargs.get("enable_expert_parallel", False):
            raise ValueError(
                "data_parallel_size > 1 is not supported with enable_expert_parallel=True. "
                "lm-eval dispatches data parallelism through independent Ray workers, which "
                "does not provide a single coordinated MoE expert-parallel engine. "
                "Use tensor_parallel_size > 1 with data_parallel_size=1 instead."
            )
        if self.data_parallel_size > 1 and not find_spec("ray"):
            raise ModuleNotFoundError(
                "ray is required for data parallelism. Please install ray using `pip install ray`."
            )
        self.model_args = {
            "model": pretrained,
            "revision": revision,
            "dtype": dtype,
            "tokenizer": tokenizer,
            "tokenizer_mode": tokenizer_mode,
            "tokenizer_revision": tokenizer_revision,
            "trust_remote_code": trust_remote_code,
            "tensor_parallel_size": int(tensor_parallel_size),
            "max_model_len": int(self._max_length) if self._max_length else None,
            "max_num_seqs": kwargs.get("max_num_seqs", max_batch_size),
            "quantization": quantization,
            "seed": int(seed),
            "enable_lora": bool(lora_local_path),
            "max_lora_rank": int(max_lora_rank),
        }
        self.model_args.update(kwargs)
        self.batch_size = (
            "auto"
            if isinstance(batch_size, str) and "auto" in batch_size
            else int(batch_size)
        )
        if self.data_parallel_size <= 1:
            self.model = LLM(**self.model_args)  # type: ignore[invalid-argument-type]
        else:
            # note: DP is always dispatched through ray actors; the mp data-parallel
            # path was dropped upstream for dense models.
            eval_logger.warning(
                "You might experience occasional issues with model weight downloading when data_parallel is in use. To ensure stable performance, run with data_parallel_size=1 until the weights are downloaded and cached."
            )
            self.batch_size = "auto"
            eval_logger.info("Manual batching is not compatible with data parallelism.")

        self.add_bos_token = add_bos_token

        from transformers import AutoConfig

        self._config = AutoConfig.from_pretrained(
            pretrained, trust_remote_code=trust_remote_code, revision=revision
        )
        self.tokenizer: PreTrainedTokenizerBase = get_tokenizer(
            tokenizer or pretrained,
            tokenizer_mode=tokenizer_mode,
            trust_remote_code=trust_remote_code or False,
            revision=tokenizer_revision,
            **(
                {"add_bos_token": self.add_bos_token}
                if self.add_bos_token is not None
                else {}
            ),  # type :ignore[invalid-argument-type]
        )
        self.tokenizer = configure_pad_token(self.tokenizer, model_config=self._config)
        self.chat_template_args = chat_template_args or {}
        self.enable_thinking = self.chat_template_args.pop(
            "enable_thinking", enable_thinking
        )

        if self.enable_thinking and think_end_token is None:
            raise ValueError(
                f"Got enable_thinking={self.enable_thinking}, but {think_end_token=}. think_end_token is required when using `enable_thinking=True`. Please provide it, and refer to https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md."
            )

        if parse_version(version("vllm")) >= parse_version("0.8.3") and hasattr(
            self.tokenizer, "name_or_path"
        ):
            kwargs_resolve_hf_chat_template = {
                "tokenizer": self.tokenizer,
                "chat_template": None,
                "tools": None,
            }

            if parse_version(version("vllm")) >= parse_version("0.9.0"):
                if self.data_parallel_size <= 1:
                    kwargs_resolve_hf_chat_template["model_config"] = (
                        self.model.llm_engine.model_config
                    )
                else:
                    from vllm.engine.arg_utils import EngineArgs

                    engine_args = EngineArgs(**self.model_args)  # type: ignore
                    model_config = engine_args.create_model_config()

                    kwargs_resolve_hf_chat_template["model_config"] = model_config
            else:
                kwargs_resolve_hf_chat_template["trust_remote_code"] = trust_remote_code

            self.hf_chat_template = resolve_hf_chat_template(
                **kwargs_resolve_hf_chat_template  # type: ignore
            )
        else:
            self.hf_chat_template = None

        self.custom_prefix_token_id = prefix_token_id
        if prefix_token_id is not None:
            eval_logger.info(
                "Loglikelihood prefix token id used in evaluation: %s",
                self.prefix_token_id,
            )

        self._max_gen_toks = max_gen_toks

        if lora_local_path is not None:
            assert parse_version(version("vllm")) > parse_version("0.3.0"), (
                "lora adapters only compatible with vllm > v0.3.0."
            )
            self.lora_request = LoRARequest("finetuned", 1, lora_local_path)
        else:
            self.lora_request = None

    @property
    def eot_token_id(self):
        # we use EOT because end of *text* is more accurate for what we're doing than end of *sentence*
        return self.tokenizer.eos_token_id

    @property
    def prefix_token_id(self):
        # it is used as prefix for loglikelihood
        if self.custom_prefix_token_id is not None:
            return self.custom_prefix_token_id
        if self.tokenizer.bos_token_id is not None:
            return self.tokenizer.bos_token_id
        return self.tokenizer.eos_token_id

    @property
    def max_length(self) -> int:
        # a positive value is a fixed window; -1 (vLLM auto-fit) or None means
        # vLLM chose the window at startup, so read it back from the engine
        if self._max_length and self._max_length > 0:
            return self._max_length
        if self.data_parallel_size <= 1:
            return self.model.llm_engine.model_config.max_model_len
        # With data parallelism there is no engine to query, so resolve the
        # context length from the config the same way the HF backend does.
        return resolve_max_length(
            self._config, self.tokenizer, default=self._DEFAULT_MAX_LENGTH
        )

    @property
    def max_gen_toks(self):
        return self._max_gen_toks

    def apply_chat_template(
        self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True
    ) -> str:
        """Method to apply a chat template to a list of chat history between user and model."""
        try:
            chat_templated = self.tokenizer.apply_chat_template(
                chat_history,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt,
                chat_template=self.hf_chat_template,
                enable_thinking=self.enable_thinking,
                **self.chat_template_args,
            )
        except jinja2.exceptions.TemplateError:
            eval_logger.warning(
                "Failed to apply chat template. removing the system role in chat history."
            )
            chat_templated = self.tokenizer.apply_chat_template(
                [msg for msg in chat_history if msg["role"] != "system"],
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=not add_generation_prompt,
                chat_template=self.hf_chat_template,
                enable_thinking=self.enable_thinking,
                **self.chat_template_args,
            )

        return cast("str", chat_templated)

    @property
    def tokenizer_name(self) -> str:
        return self.tokenizer.name_or_path.replace("/", "__")

    @overload
    def tok_encode(
        self, string: str, add_special_tokens=None, **kwargs
    ) -> list[int]: ...
    @overload
    def tok_encode(
        self, string: list[str], add_special_tokens=None, **kwargs
    ) -> list[list[int]]: ...

    def tok_encode(
        self,
        string: str | list[str],
        add_special_tokens=None,
        **kwargs,
    ) -> list[int] | list[list[int]]:  # type:ignore[invalid-method-override]
        assert self.tokenizer
        if not string:
            return []

        _string: list[str] = [string] if isinstance(string, str) else string
        _bos_token = (
            self.tokenizer.decode(self.prefix_token_id)
            if self.prefix_token_id is not None
            else None
        )

        special_tokens_kwargs = {
            **kwargs,
            **_add_special_kwargs(add_special_tokens, self.add_bos_token),
        }
        # MistralTokenizer.__call__ has a strict signature with no **kwargs and
        # only accepts add_special_tokens/truncation/max_length, so skip the
        # HF-only return_attention_mask optimization for it.
        extra_call_kwargs = (
            {"return_attention_mask": False}
            if hasattr(self.tokenizer, "name_or_path")
            else {}
        )

        # this is to handle chat templates, which usually add bos token.
        # this handles a mixed case where some messages have bos token and some don't,
        # which should not (ever) be the case but to be exhaustive.
        has_prefix_flags = [has_bos_prefix(s, _bos_token) for s in _string]
        idx_has = [i for i, f in enumerate(has_prefix_flags) if f]
        idx_not = [i for i, f in enumerate(has_prefix_flags) if not f]

        strs_has = [_string[i] for i in idx_has]
        strs_not = [_string[i] for i in idx_not]

        enc_has = []
        # If the text already has BOS, do not add special tokens (to avoid double BOS).
        if strs_has:
            kwargs_off = {**special_tokens_kwargs, "add_special_tokens": False}
            enc_has = (
                self.tokenizer(
                    strs_has,
                    **extra_call_kwargs,
                    **kwargs_off,
                ).input_ids
                if strs_has
                else []
            )

        enc_not = (
            self.tokenizer(
                strs_not,
                **extra_call_kwargs,
                **special_tokens_kwargs,
            ).input_ids
            if strs_not
            else []
        )
        out: list[list[int]] = [None] * len(_string)  # type: ignore
        for j, i in enumerate(idx_has):
            out[i] = enc_has[j]
        for j, i in enumerate(idx_not):
            out[i] = enc_not[j]

        # we do not truncate here, as vllm can handle each request separately

        return out[0] if isinstance(string, str) else out

    def _model_generate(
        self,
        requests: list[list[int]],
        generate: bool = False,
        sampling_params: list[SamplingParams] | SamplingParams | None = None,
    ):
        if not generate or sampling_params is None:
            sampling_params = SamplingParams(
                temperature=0, prompt_logprobs=1, max_tokens=1, detokenize=False
            )
        if not isinstance(sampling_params, list):
            sampling_params = cast(
                "list[SamplingParams]", [sampling_params] * len(requests)
            )
        if self.data_parallel_size > 1:
            import ray

            # num_gpus reserves GPUs per actor so ray sets CUDA_VISIBLE_DEVICES
            # correctly; without it the inner LLM sees 0 devices and asserts
            # in gpu_worker.init_device.
            @ray.remote(num_gpus=self.tensor_parallel_size)
            def dp_replica(
                model_args: dict,
                sampling_params: list[SamplingParams],
                requests: list[list[int]],
                lora_request: LoRARequest,
            ):
                # inner LLM must not itself use ray — nested placement groups
                # deadlock on V1. Let vLLM auto-pick (uni for TP=1, mp for TP>1).
                model_args = {
                    k: v
                    for k, v in model_args.items()
                    if k != "distributed_executor_backend"
                }
                # ray propagates driver env vars into actors. VLLM_DP_* can
                # leak in from EngineArgs/chat-template resolution on the
                # driver and make the inner LLM (DP=1) compute a nonzero
                # DP-adjusted local_rank → AssertionError in gpu_worker.
                for _k in (
                    "VLLM_DP_RANK",
                    "VLLM_DP_RANK_LOCAL",
                    "VLLM_DP_SIZE",
                    "VLLM_DP_MASTER_IP",
                    "VLLM_DP_MASTER_PORT",
                ):
                    os.environ.pop(_k, None)
                llm = LLM(**model_args)
                return llm.generate(
                    [TokensPrompt(prompt_token_ids=request) for request in requests],
                    sampling_params=sampling_params,
                    lora_request=lora_request,
                )

            # dispatch requests to all self.data_parallel_size workers, in interleaved fashion
            # interleaved important to balance context lengths across workers
            requests = [list(x) for x in distribute(self.data_parallel_size, requests)]  # type: ignore
            sampling_params = [
                list(sp) for sp in distribute(self.data_parallel_size, sampling_params)
            ]  # type: ignore
            inputs = (
                (self.model_args, sp, req, self.lora_request)
                for req, sp in zip(requests, sampling_params, strict=True)  # type: ignore
            )
            object_refs = [dp_replica.remote(*x) for x in inputs]
            results = ray.get(object_refs)
            # Invoke ray.shutdown() to prevent hang-ups if subsequent calls required.
            ray.shutdown()
            # flatten results
            return undistribute(results)
        else:
            outputs = self.model.generate(
                [TokensPrompt(prompt_token_ids=request) for request in requests],
                sampling_params=sampling_params,
                use_tqdm=self.batch_size == "auto",
                lora_request=self.lora_request,
            )
            return outputs

    def loglikelihood(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[tuple[float, bool]]:
        if self.enable_thinking:
            task_names = {req.task_name for req in requests if req.task_name}
            raise ValueError(
                f"enable_thinking=True is not compatible with loglikelihood tasks. "
                f"Please use generative tasks only when using `enable_thinking=True`. "
                f"Triggered by task(s): {', '.join(sorted(task_names))}"
            )
        return super().loglikelihood(requests, disable_tqdm=disable_tqdm)

    def loglikelihood_rolling(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[float]:
        adaptive_batch_size = None
        if self.batch_size == "auto":
            adaptive_batch_size = len(requests)

        # First, collect all windows from all requests
        all_windows = []  # List of (request_idx, window) tuples
        request_window_counts = []  # Track number of windows per request

        for req_idx, (string,) in enumerate(
            tqdm(
                [req.args for req in requests],
                disable=(disable_tqdm or (self.rank != 0)),
            )
        ):
            rolling_token_windows: list[tuple[list[int], list[int]]] = list(
                map(
                    make_disjoint_window,
                    get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.prefix_token_id,
                        # max_seq_len - (1 for context) - (1 for generation)
                        max_seq_len=self.max_length - 2,
                        context_len=1,
                    ),
                )
            )

            # TODO: Right now, we pass single EOT token to the Encoder and the full context to the decoder, in seq2seq case
            windows = [(None,) + x for x in rolling_token_windows]

            # Store windows with their request index
            all_windows.extend((req_idx, window) for window in windows)
            request_window_counts.append(len(windows))

        all_nlls = []
        batch_size = adaptive_batch_size or int(self.batch_size)
        for i in range(0, len(all_windows), batch_size):
            batch = all_windows[i : i + batch_size]
            # Extract just the windows for processing, keeping track of request indices
            batch_indices, batch_windows = zip(*batch, strict=True)

            batch_nlls = self._loglikelihood_tokens(
                requests=batch_windows,
                disable_tqdm=False,
            )
            # Store results with their request indices
            all_nlls.extend(zip(batch_indices, batch_nlls, strict=True))

        # Reconstruct per-request loglikelihoods
        loglikelihoods = []
        current_idx = 0
        for window_count in request_window_counts:
            # Get all nlls for this request
            request_nlls = all_nlls[current_idx : current_idx + window_count]
            # Sum up the nlls for this request (discarding is_greedy)
            request_total = sum(nll[0] for _, nll in request_nlls)
            loglikelihoods.append(request_total)
            current_idx += window_count

            string = requests[len(loglikelihoods) - 1].args[0]
            self.cache_hook.add_partial(
                "loglikelihood_rolling", (string,), request_total
            )

        return loglikelihoods

    def _encode_metadata_text(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _decode_metadata_ids(self, token_ids: list[int]) -> str:
        # Match the detokenization settings applied in `modify_gen_kwargs`.
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            spaces_between_special_tokens=False,
        )

    @staticmethod
    def _find_last_subsequence(
        sequence: list[int], subsequence: list[int]
    ) -> int | None:
        if not subsequence or len(subsequence) > len(sequence):
            return None
        for idx in range(len(sequence) - len(subsequence), -1, -1):
            if sequence[idx : idx + len(subsequence)] == subsequence:
                return idx
        return None

    def _token_index_for_char(self, token_ids: list[int], char_pos: int) -> int:
        """Smallest k such that decoding token_ids[:k] covers `char_pos` characters."""
        lo, hi = 0, len(token_ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(self._decode_metadata_ids(token_ids[:mid])) >= char_pos:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def _count_split_tokens(
        self, text: str, token_ids: list[int], match: re.Match
    ) -> tuple[int, int, str]:
        """Return (reasoning_token_count, answer_token_count, method) for a split at `match`.

        Methods, in order of preference:
        - "delimiter_ids": the matched tag's own token ids occur in `token_ids`
          (the common case, where closing tags are special tokens);
        - "decode_offsets": the tag boundaries are located by decoding prefixes of
          `token_ids` (multi-token tags that merge with neighbouring text);
        - "retokenized": approximate counts from re-encoding the two halves, used
          only when decoding `token_ids` does not reproduce the generated text.
        """
        delimiter_ids = self._encode_metadata_text(match.group(0))
        start = self._find_last_subsequence(token_ids, delimiter_ids)
        if start is not None:
            return start, len(token_ids) - start - len(delimiter_ids), "delimiter_ids"

        if self._decode_metadata_ids(token_ids) == text:
            start = self._token_index_for_char(token_ids, match.start() + 1) - 1
            end = self._token_index_for_char(token_ids, match.end())
            return max(start, 0), len(token_ids) - end, "decode_offsets"

        return (
            len(self._encode_metadata_text(text[: match.start()])),
            len(self._encode_metadata_text(text[match.end() :].lstrip())),
            "retokenized",
        )

    def _process_completion(
        self, completion: Any, until: list[str] | None
    ) -> tuple[str, dict[str, Any]]:
        """Split a vLLM completion into the scored answer and its metadata.

        With `think_end_token` set, the answer is the text after the LAST match. If
        there is no match, the outcome depends on why generation stopped:
        - finish_reason == "length": the model was cut off while thinking, so the
          answer is empty and the whole text is kept as reasoning (truncated);
        - otherwise: the model answered without a thinking section, so the whole
          text is the answer.
        Task stop sequences are applied to the answer afterwards.
        """
        raw_text: str = completion.text
        token_ids = list(getattr(completion, "token_ids", None) or [])
        finish_reason = getattr(completion, "finish_reason", None)
        metadata: dict[str, Any] = {
            "finish_reason": finish_reason,
            "stop_reason": getattr(completion, "stop_reason", None),
            "generated_token_count": len(token_ids),
            "word_count": len(raw_text.split()),
        }

        if self.think_end_token is None:
            return postprocess_generated_text(raw_text, until, None), metadata

        reasoning, answer, match = split_reasoning(raw_text, self.think_end_token)
        truncated = match is None and finish_reason == "length"
        if truncated:
            reasoning, answer = raw_text, ""
        answer = postprocess_generated_text(answer, until, None)
        if not self.log_completion_metadata:
            return answer, metadata

        if match is not None:
            reasoning_token_count, answer_token_count, count_method = (
                self._count_split_tokens(raw_text, token_ids, match)
            )
        elif truncated:
            reasoning_token_count, answer_token_count = len(token_ids), 0
            count_method = "generated_token_count"
        else:
            reasoning_token_count, answer_token_count = 0, len(token_ids)
            count_method = "generated_token_count"

        return answer, metadata | {
            "has_think_end_token": match is not None,
            "think_end_token": self.think_end_token.pattern,
            "matched_think_end_token": match.group(0) if match else None,
            "truncated": truncated,
            "reasoning": reasoning,
            "reasoning_word_count": len(reasoning.split()),
            "answer_word_count": len(answer.split()),
            "reasoning_token_count": reasoning_token_count,
            "answer_token_count": answer_token_count,
            "token_count_method": count_method,
        }

    def _plan_generation(
        self,
        requests: list[Instance],
        context_encoding: list[list[int]],
        all_gen_kwargs: list[dict],
        eos: str,
    ) -> list[dict[str, Any]]:
        """Decide each request's prompt tokens and generation budget, in request order.

        Per request, with room = context window - prompt length:
        - room >= max_gen_toks: unchanged;
        - min_gen_toks <= room < max_gen_toks: keep the prompt, budget = room;
        - room < min_gen_toks: with truncation_side="none" the run fails before
          generating; otherwise the prompt is cut from that side to leave exactly
          min_gen_toks. min_gen_toks is capped by the request's own max_gen_toks.
        Logs one summary per task; nothing is logged per request.
        """
        window = self.max_length
        if self.truncation_side != "none" and window <= self.min_gen_toks:
            raise ValueError(
                f"The model's context window ({window}) must be larger than "
                f"min_gen_toks ({self.min_gen_toks}) to truncate prompts."
            )
        plans, too_long = [], []
        for req, toks, gen_kwargs in zip(requests, context_encoding, all_gen_kwargs, strict=True):
            requested = self.modify_gen_kwargs(
                gen_kwargs, eos=eos, default_max_gen_toks=self.max_gen_toks
            )[2]
            min_gen = max(1, min(self.min_gen_toks, requested))
            needs_truncation = window - len(toks) < min_gen
            if needs_truncation and self.truncation_side == "none":
                too_long.append((str(req.task_name), len(toks), len(toks) - (window - min_gen)))
                plans.append(None)
                continue
            new_toks, max_gen_toks = maybe_truncate(
                toks,
                max_gen_toks=requested,
                max_model_len=window,
                min_gen_toks=min_gen,
                side=self.truncation_side if needs_truncation else "left",
                shrink_gen_toks=True,
                verbose=False,
                allow_prompt_truncation=needs_truncation,
            )
            assert len(new_toks) + max_gen_toks <= window
            truncated = len(new_toks) < len(toks)
            plans.append({
                "tokens": new_toks,
                "max_gen_toks": max_gen_toks,
                "metadata": {
                    "max_model_len": window,
                    "prompt_token_count": len(new_toks),
                    "original_prompt_token_count": len(toks),
                    "prompt_truncated": truncated,
                    "prompt_truncation_side": self.truncation_side if truncated else None,
                    "requested_max_gen_toks": requested,
                    "max_gen_toks": max_gen_toks,
                },
            })

        if too_long:
            self._raise_prompts_too_long(too_long, requests, window)
        self._log_generation_plan(requests, plans, window)
        return plans

    def _raise_prompts_too_long(self, too_long, requests, window):
        totals = Counter(str(req.task_name) for req in requests)
        by_task = defaultdict(list)
        for task, prompt_len, to_remove in too_long:
            by_task[task].append((prompt_len, to_remove))
        lines = []
        for task in sorted(by_task):
            items = by_task[task]
            lines.append(
                f"  [{task}] {_pct(len(items), totals[task])} prompts | prompt length "
                f"(tokens): {_range_stats([p for p, _ in items])} | tokens to remove: "
                f"{_range_stats([r for _, r in items])} | % of prompt to remove: "
                f"{_range_stats([100 * r / p for p, r in items], '{:.1f}', '%')}"
            )
        raise ValueError(
            f"Prompt truncation is disabled (truncation_side='none') and {len(too_long):,} "
            f"prompt(s) leave less than min_gen_toks ({self.min_gen_toks:,}) tokens to "
            f"generate in the {window:,}-token context window:\n"
            + "\n".join(lines)
            + "\nSet truncation_side to left, right or middle, lower min_gen_toks, raise "
            "max_model_len, or drop these tasks."
        )

    def _log_generation_plan(self, requests, plans, window):
        by_task = defaultdict(list)
        for req, plan in zip(requests, plans, strict=True):
            by_task[str(req.task_name)].append(plan["metadata"])
        truncated_tasks = []
        for task, metas in by_task.items():
            n = len(metas)
            requested = [m["requested_max_gen_toks"] for m in metas]
            actual = [m["max_gen_toks"] for m in metas]
            reduced = sum(a < r for a, r in zip(actual, requested))
            cut = [m for m in metas if m["prompt_truncated"]]
            lines = [
                f"[{task}] {n:,} request{'s' if n != 1 else ''} | context window "
                f"{window:,} tokens | min_gen_toks {self.min_gen_toks:,} | "
                f"truncation {self.truncation_side}",
                f"  Prompt length (tokens):         {_range_stats([m['original_prompt_token_count'] for m in metas])}",
                f"  Requested max_gen_toks:         {_range_stats(requested)}",
                f"  Actual max_gen_toks:            {_range_stats(actual)}",
                f"  Budget reduced to fit window:   {_pct(reduced, n)}",
                f"  Prompts truncated:              {_pct(len(cut), n)}",
            ]
            if cut:
                removed = [m["original_prompt_token_count"] - m["prompt_token_count"] for m in cut]
                share = [100 * r / m["original_prompt_token_count"] for r, m in zip(removed, cut)]
                lines += [
                    f"    cut from the {self.truncation_side} to leave min_gen_toks to generate",
                    f"    tokens removed:               {_range_stats(removed)}",
                    f"    % of prompt removed:          {_range_stats(share, '{:.1f}', '%')}",
                ]
                truncated_tasks.append(
                    f"{task}: {_pct(len(cut), n)} prompts, up to {max(share):.1f}% of a prompt removed"
                )
            (eval_logger.warning if cut else eval_logger.info)("\n".join(lines))
        if truncated_tasks:
            eval_logger.warning(
                f"Prompts were truncated in {len(truncated_tasks)} task(s): "
                + "; ".join(truncated_tasks)
                + ". Truncation changes the benchmark input: check whether these results "
                "can be trusted (per-sample details are in the completion metadata)."
            )

    def generate_until(
        self, requests: list[Instance], disable_tqdm: bool = False
    ) -> list[str]:
        assert self.tokenizer
        res = []
        completion_metadata = []

        # batch tokenize contexts
        context, all_gen_kwargs = zip(*(req.args for req in requests), strict=True)
        context_encoding = self.tok_encode(context)
        # eos is needed to resolve each request's generation budget
        eos = self.tokenizer.decode(self.eot_token_id)
        # ChatGLM: eos_token_id can be a low id that decodes to "" while tokenizer_config's
        # eos_token (e.g. "</s>") is correct — prefer the string when decode is empty.
        if not eos and getattr(self.tokenizer, "eos_token", None):
            eos = self.tokenizer.eos_token

        # Decide every request's prompt and budget before generating anything,
        # log one summary per task, and raise if prompts don't fit (no truncation).
        plans = self._plan_generation(requests, context_encoding, all_gen_kwargs, eos)
        reqs = [
            ((a, plan["tokens"]), c, plan)
            for a, c, plan in zip(context, all_gen_kwargs, plans, strict=True)
        ]

        def _collate_gen(_requests):
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end
            return -len(_requests[0][1]), _requests[0][0]

        re_ords = Collator(
            reqs,
            _collate_gen,
            group_by=None,
        )
        chunks = re_ords.get_batched(
            n=int(self.batch_size) if self.batch_size != "auto" else 0, batch_fn=None
        )

        pbar = tqdm(
            total=len(reqs),
            disable=(disable_tqdm or (self.rank != 0)),
            desc="Running generate_until requests",
        )
        for chunk in chunks:
            context_and_encoding, all_gen_kwargs, chunk_plans = zip(*chunk, strict=True)
            context, context_encoding = zip(*context_and_encoding, strict=True)
            sampling_params = []
            _cache_gen_kwargs = []
            for gen_kwargs, plan in zip(all_gen_kwargs, chunk_plans, strict=True):
                assert isinstance(gen_kwargs, dict), (
                    f"Expected `gen_kwargs` to be of type `dict` but got {type(gen_kwargs)}"
                )

                kwargs, until, _ = self.modify_gen_kwargs(
                    gen_kwargs, eos=eos, default_max_gen_toks=self.max_gen_toks
                )
                # prompt and budget were decided (and summarized) in _plan_generation
                max_gen_toks = plan["max_gen_toks"]

                # When a reasoning model is active, task-level stop sequences
                # (e.g. the fewshot delimiter "\n\n") should not go to vLLM —
                # they often exist inside <think> blocks and cause it to truncate
                # before any response is produced.  Only EOS should be passed
                # to vLLM; task stops are applied in postprocess_generated_text
                # after thinking content is stripped.
                if self.think_end_token:
                    eos_only = [s for s in until if s == eos]
                    sampling_params.append(
                        SamplingParams(max_tokens=max_gen_toks, stop=eos_only, **kwargs)
                    )
                else:
                    sampling_params.append(
                        SamplingParams(max_tokens=max_gen_toks, stop=until, **kwargs)
                    )
                _cache_gen_kwargs.append(
                    kwargs | {"until": until, "max_gen_toks": max_gen_toks}
                )

            # perform batched generation
            cont = self._model_generate(
                requests=list(context_encoding),
                generate=True,
                sampling_params=sampling_params,
            )

            # cache generations
            for output, _context, _gen_kwargs, plan in zip(
                cont, context, _cache_gen_kwargs, chunk_plans, strict=True
            ):
                # strip thinking content, then use secondary stop seqs to cut off
                # should-have-been-stopped content post-hoc
                generated_text, metadata = self._process_completion(
                    output.outputs[0], _gen_kwargs.get("until")
                )
                metadata = metadata | plan["metadata"]
                res.append(generated_text)
                if self.log_completion_metadata:
                    completion_metadata.append(metadata)
                self.cache_hook.add_partial(
                    "generate_until",
                    (_context, _gen_kwargs),
                    GenerationWithMetadata(generated_text, metadata)
                    if self.log_completion_metadata
                    else generated_text,
                )
                pbar.update(1)

        pbar.close()
        # reorder all group of results back to original unsorted form
        res = re_ords.get_original(res)
        if self.log_completion_metadata:
            completion_metadata = re_ords.get_original(completion_metadata)
            for req, metadata in zip(requests, completion_metadata, strict=True):
                req.generation_metadata.append(metadata)
        return res

    def _loglikelihood_tokens(
        self,
        requests: list[tuple[tuple[str, str], list[int], list[int]]],
        disable_tqdm: bool = False,
    ) -> list[tuple[float, bool]]:  # type:ignore[invalid-method-override]
        max_cxt_len = self.max_length - 1  # vLLM requires at least one generation token
        res = []

        def _collate(x):
            toks = x[1] + x[2]
            return -len(toks), tuple(toks)

        # Reorder requests by length and batch
        re_ord = Collator(requests, sort_fn=_collate)
        chunks = re_ord.get_batched(
            n=int(self.batch_size) if self.batch_size != "auto" else 0, batch_fn=None
        )

        pbar = tqdm(
            total=len(requests),
            disable=disable_tqdm,
            desc="Running loglikelihood requests",
        )
        for chunk in chunks:
            inputs = []
            ctxlens = []
            for _, context_enc, continuation_enc in chunk:
                if (full_length := len(context_enc + continuation_enc)) > max_cxt_len:
                    eval_logger.warning(
                        "Context length %s exceeds max length (%s). Truncating context.",
                        full_length,
                        max_cxt_len,
                    )
                inp = (context_enc + continuation_enc)[-max_cxt_len:]
                ctxlen = len(context_enc) - max(
                    0, len(context_enc) + len(continuation_enc) - max_cxt_len
                )

                inputs.append(inp)
                ctxlens.append(ctxlen)

            outputs = self._model_generate(requests=inputs, generate=False)

            for output, ctxlen, (cache_key, _, _), inp in zip(
                outputs, ctxlens, chunk, inputs, strict=True
            ):
                answer = self._parse_logprobs(
                    tokens=inp,
                    outputs=output,
                    ctxlen=ctxlen,
                )

                res.append(answer)

                if cache_key is not None:
                    # special case: loglikelihood_rolling produces a number of loglikelihood requests
                    # all with cache key None. instead do add_partial on the per-example level
                    # in the loglikelihood_rolling() function for those.
                    self.cache_hook.add_partial("loglikelihood", cache_key, answer)
                pbar.update(1)
        pbar.close()
        return re_ord.get_original(res)

    @staticmethod
    def _parse_logprobs(tokens: list, outputs, ctxlen: int) -> tuple[float, bool]:
        """Process logprobs and tokens.

        :param tokens: list
            Input tokens (potentially left-truncated)
        :param outputs: RequestOutput
            Contains prompt_logprobs
        :param ctxlen: int
            Length of context (so we can slice them away and only keep the predictions)
        :return:
            continuation_logprobs: float
                Log probabilities of continuation tokens
            is_greedy: bool
                Whether argmax matches given continuation exactly
        """
        # The first entry of prompt_logprobs is None because the model has no previous tokens to condition on.
        continuation_logprobs_dicts = outputs.prompt_logprobs

        def coerce_logprob_to_num(logprob):
            # vLLM changed the return type of logprobs from float
            # to a Logprob object storing the float value + extra data
            # (https://github.com/vllm-project/vllm/pull/3065).
            # If we are dealing with vllm's Logprob object, return
            # the logprob value stored as an attribute. Otherwise,
            # return the object itself (which should be a float
            # for older versions of vLLM).
            return getattr(logprob, "logprob", logprob)

        continuation_logprobs_dicts = [
            {
                token: coerce_logprob_to_num(logprob)
                for token, logprob in logprob_dict.items()
            }
            if logprob_dict is not None
            else None
            for logprob_dict in continuation_logprobs_dicts
        ]

        # Calculate continuation_logprobs
        # assume ctxlen always >= 1
        continuation_logprobs = sum(
            logprob_dict.get(token)
            for token, logprob_dict in zip(
                tokens[ctxlen:], continuation_logprobs_dicts[ctxlen:], strict=True
            )
        )

        # Determine if is_greedy
        is_greedy = True
        for token, logprob_dict in zip(
            tokens[ctxlen:], continuation_logprobs_dicts[ctxlen:], strict=True
        ):
            # Get the token with the maximum log probability from the logprob_dict
            if logprob_dict:  # Ensure the logprob_dict is not None
                top_token = max(logprob_dict, key=logprob_dict.get)
                if top_token != token:
                    is_greedy = False
                    break

        return continuation_logprobs, is_greedy

    @staticmethod
    def modify_gen_kwargs(
        gen_kwargs: dict[str, Any],
        eos: str | list[str] | None = None,
        default_max_gen_toks: int = 256,
    ) -> tuple[dict[str, Any], list[str], int]:
        """Process generation kwargs into vLLM-compatible format.

        Args:
            gen_kwargs: Raw generation kwargs from the request.
            eos: EOS token string for stop sequence handling.
            default_max_gen_toks: Default max tokens if not specified in gen_kwargs.

        Returns:
            A tuple of (kwargs, stop_sequences, max_gen_toks) where:
            - kwargs: Processed kwargs ready for SamplingParams
            - stop_sequences: List of stop sequences including EOS
            - max_gen_toks: Maximum tokens to generate
        """
        _gen_kwargs = normalize_gen_kwargs(
            gen_kwargs, default_max_gen_toks=default_max_gen_toks
        )

        # Extract and process stop sequences
        until = handle_stop_sequences(
            _gen_kwargs.pop("until", None), eos=eos[0] if isinstance(eos, list) else eos
        )
        # Cohere/Aya models emit <|END_RESPONSE|> right before their EOS.
        if "<|END_RESPONSE|>" not in until:
            until.append("<|END_RESPONSE|>")

        # Extract max_tokens
        max_gen_toks = int(_gen_kwargs.pop("max_gen_toks", default_max_gen_toks))

        # do_sample and temperature normalization is handled by `normalize_gen_kwargs` utility
        _gen_kwargs.pop("do_sample", None)
        # HF defaults
        _gen_kwargs = {
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
        } | _gen_kwargs
        return _gen_kwargs, until, max_gen_toks
