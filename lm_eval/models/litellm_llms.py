"""LiteLLM AI Gateway model backend for lm-evaluation-harness.

Provides a unified interface to 100+ LLM providers through the LiteLLM SDK.

Usage::

    lm_eval --model litellm \
        --model_args model=anthropic/claude-3-sonnet \
        --tasks hellaswag \
        --num_fewshot 0 \
        --apply_chat_template

See https://docs.litellm.ai/docs/providers for supported providers.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING

from lm_eval.api.model import GenerationWithMetadata
from lm_eval.api.registry import register_model
from lm_eval.models.openai_completions import LocalChatCompletion


if TYPE_CHECKING:
    import asyncio


eval_logger = logging.getLogger(__name__)


# --- Custom OpenAI-compatible providers ---------------------------------------
# litellm doesn't ship these providers, so we register them at runtime
# (equivalent to adding them to litellm/llms/openai_like/providers.json).
# litellm doesn't know which params their models accept, and with
# drop_params=True it would silently strip valid ones such as reasoning_effort.
# For these providers we send every param and let the server reject bad values.
# Use them as ``--model_args model=<slug>/<server model id>``,
# e.g. ``ifm/IFM/K2-Horizon-375B-A23B``.
CUSTOM_PROVIDERS = {
    "ifm": {
        "base_url": "https://api.ifm.ai/v1",
        "api_key_env": "IFM_API_KEY",
        "api_base_env": "IFM_API_BASE",  # optional override of base_url
    },
}


def register_custom_providers() -> None:
    from litellm.llms.openai_like.json_loader import (
        JSONProviderRegistry,
        SimpleProviderConfig,
    )

    for slug, config in CUSTOM_PROVIDERS.items():
        if not JSONProviderRegistry.exists(slug):
            JSONProviderRegistry._providers[slug] = SimpleProviderConfig(slug, config)


def is_custom_provider(model: str) -> bool:
    return model.split("/", 1)[0] in CUSTOM_PROVIDERS


# --- Request logging ------------------------------------------------------------
# ``log_requests=first|all`` logs the HTTP request litellm sends to the provider
# as a curl command, after litellm's param mapping (e.g. reasoning_effort ->
# reasoning.effort on OpenAI's Responses API), so the args actually sent can be
# checked. It uses litellm's ``log_pre_api_call`` callback because the
# per-request ``litellm_request_debug`` flag is lost on the Responses API route.
LOG_REQUESTS_MODES = ("none", "first", "all")
SENSITIVE_HEADERS = ("authorization", "api-key", "x-api-key", "x-goog-api-key")


def mask_headers(headers: dict) -> dict:
    """Keep the first 4 characters of secret header values (``Bear****``)."""
    return {
        key: f"{str(value)[:4]}****"
        if str(key).lower() in SENSITIVE_HEADERS
        else value
        for key, value in (headers or {}).items()
    }


def make_request_logger(mode: str):
    from litellm.integrations.custom_logger import CustomLogger

    class RequestLogger(CustomLogger):
        def __init__(self):
            super().__init__()
            self.mode = mode
            self.logged = 0

        def log_pre_api_call(self, model, messages, kwargs):
            if self.mode == "first" and self.logged:
                return
            try:
                additional_args = kwargs.get("additional_args") or {}
                header_flags = " ".join(
                    f"-H '{key}: {value}'"
                    for key, value in mask_headers(
                        additional_args.get("headers") or {}
                    ).items()
                )
                self.logged += 1
                eval_logger.warning(
                    "LiteLLM request #%d sent to the provider (log_requests=%s):\n"
                    "curl -X POST %s \\\n%s \\\n-d '%s'",
                    self.logged,
                    self.mode,
                    additional_args.get("api_base", "<unknown api_base>"),
                    header_flags,
                    additional_args.get("complete_input_dict", "<unknown body>"),
                )
            except Exception as e:  # never fail a request because of logging
                eval_logger.warning("Could not log the LiteLLM request: %r", e)

    return RequestLogger()


@register_model("litellm", "litellm-chat", "litellm-chat-completions")
class LiteLLMChatCompletion(LocalChatCompletion):
    """LiteLLM chat completion model backend.

    Uses ``litellm.completion()`` to route requests to 100+ LLM providers.
    LiteLLM reads provider API keys from environment variables automatically
    (OPENAI_API_KEY, ANTHROPIC_API_KEY, COHERE_API_KEY, etc.).

    Model identifiers use provider prefixes::

        gpt-4o                              # OpenAI
        anthropic/claude-3-sonnet           # Anthropic
        gemini/gemini-pro                   # Google
        bedrock/anthropic.claude-3-sonnet   # AWS Bedrock
        azure/my-deployment                 # Azure OpenAI
    """

    def __init__(
        self,
        base_url=None,
        tokenizer_backend=None,
        tokenized_requests=None,
        log_requests="none",
        **kwargs,
    ):
        if log_requests not in LOG_REQUESTS_MODES:
            raise ValueError(
                f"log_requests must be one of {LOG_REQUESTS_MODES}, got {log_requests!r}"
            )
        try:
            import litellm
        except ModuleNotFoundError:
            raise ModuleNotFoundError(
                "attempted to use 'litellm' LM type, but package `litellm` "
                "is not installed. Please install via "
                "`pip install 'lm-eval[litellm]'` or `pip install litellm`",
            ) from None

        register_custom_providers()
        super().__init__(
            base_url=base_url,
            tokenizer_backend=tokenizer_backend,
            tokenized_requests=tokenized_requests,
            **kwargs,
        )
        self._litellm = litellm
        # Custom providers validate params on their side (see CUSTOM_PROVIDERS above);
        # for everyone else, drop unsupported params (e.g. seed on Azure AI).
        self._send_all_params = is_custom_provider(self.model)
        self._litellm.drop_params = not self._send_all_params
        if log_requests != "none":
            self._litellm.callbacks = [*self._litellm.callbacks, make_request_logger(log_requests)]
            eval_logger.info("Logging LiteLLM requests: log_requests=%s", log_requests)

    def _create_payload(self, *args, **kwargs) -> dict:
        payload = super()._create_payload(*args, **kwargs)
        if self._send_all_params:
            # Without this list, litellm silently drops params it doesn't know.
            payload["allowed_openai_params"] = [
                k for k in payload if k not in ("messages", "model", "timeout")
            ]
        return payload

    def model_call(
        self,
        messages,
        *,
        generate=True,
        gen_kwargs=None,
        **kwargs,
    ) -> dict | None:
        gen_kwargs = copy.deepcopy(gen_kwargs)
        try:
            payload = self._create_payload(
                self.create_message(messages),
                generate=generate,
                gen_kwargs=gen_kwargs,
                seed=self._seed,
                eos=self.eos_string,
                **kwargs,
            )
            payload.setdefault("timeout", self.timeout)
            response = self._litellm.completion(**payload)
            return response.model_dump()
        except Exception as e:
            eval_logger.error(
                "LiteLLM completion failed for model %s: %s", self.model, e
            )
            raise

    def parse_generation_metadata(self, outputs, **kwargs) -> list[dict]:
        """Keep the complete serialized LiteLLM response for each generation."""
        if not isinstance(outputs, list):
            outputs = [outputs]

        metadata = []
        for output in outputs:
            # Stay aligned with parse_generations(), including its one-result
            # fallback for blocked or malformed responses.
            response_count = len(self.parse_generations(outputs=output))
            metadata.extend([output] * response_count)
        return metadata

    async def amodel_call(
        self,
        session,
        sem: asyncio.Semaphore,
        messages,
        *,
        generate=True,
        cache_keys=None,
        ctxlens: list[int] | None = None,
        gen_kwargs: dict | None = None,
        **kwargs,
    ) -> list[str] | list[GenerationWithMetadata] | list[tuple[float, bool]] | None:
        gen_kwargs = copy.deepcopy(gen_kwargs)
        payload = self._create_payload(
            self.create_message(messages),
            generate=generate,
            gen_kwargs=gen_kwargs,
            seed=self._seed,
            **kwargs,
        )
        payload.setdefault("timeout", self.timeout)
        cache_method = "generate_until" if generate else "loglikelihood"
        acquired = await sem.acquire()
        try:
            response = await self._litellm.acompletion(**payload)
            outputs = response.model_dump()
            answers = (
                self.parse_generations(outputs=outputs)
                if generate
                else self.parse_logprobs(
                    outputs=outputs, tokens=messages, ctxlens=ctxlens
                )
            )
            if generate:
                generation_metadata = self.parse_generation_metadata(outputs=outputs)
                if len(generation_metadata) != len(answers):
                    raise ValueError(
                        "Parsed generation metadata must have the same length as "
                        "the parsed generations."
                    )
                answers = [
                    GenerationWithMetadata(answer, metadata)
                    for answer, metadata in zip(
                        answers, generation_metadata, strict=True
                    )
                ]
            if cache_keys:
                for res, cache in zip(answers, cache_keys, strict=True):
                    text = res.text if isinstance(res, GenerationWithMetadata) else res
                    if text is not None:
                        self.cache_hook.add_partial(cache_method, cache, res)
            return answers
        except BaseException as e:
            eval_logger.error("LiteLLM async completion failed: %r, retrying.", e)
            raise
        finally:
            if acquired:
                sem.release()

    def loglikelihood(self, requests, **kwargs):
        raise NotImplementedError(
            "Loglikelihood is not supported for LiteLLM chat completions. "
            "Most providers do not return logprobs via the chat API. "
            "Use generate_until tasks (e.g. --tasks gsm8k) instead."
        )

    def loglikelihood_rolling(self, requests, **kwargs):
        raise NotImplementedError(
            "Rolling loglikelihood is not supported for LiteLLM chat "
            "completions. Use generate_until tasks instead."
        )
