import logging
import os
from typing import Callable

from ..config import LLMConfig
from ..types import LLMExchange
from .anthropic_provider import AnthropicMessagesProvider
from .base import LLMProvider
from .deepseek_provider import DeepSeekChatProvider
from .openai_provider import OpenAIResponsesProvider

log = logging.getLogger(__name__)

PROVIDER_CLASSES: dict[str, Callable[[str | None], LLMProvider]] = {
    "openai": OpenAIResponsesProvider,
    "deepseek": DeepSeekChatProvider,
    "anthropic": AnthropicMessagesProvider,
}


class MockProvider:
    """Returns prepared answers in order. For tests."""

    def __init__(self, responses: list[LLMExchange]):
        self._responses = list(responses)
        self._cursor = 0

    def generate(self, messages, config) -> LLMExchange:
        if self._cursor >= len(self._responses):
            raise IndexError("MockProvider ran out of responses.")
        response = self._responses[self._cursor]
        self._cursor += 1
        return response


class KeyFailoverProvider:
    """Moves to the next API key when the active account runs out of balance.

    Out of balance means HTTP 402 or an "insufficient balance" message. Every
    other error is raised unchanged.
    """

    def __init__(self, build_provider: Callable[[str | None], LLMProvider], key_envs: list[str]):
        self._build_provider = build_provider
        self._key_envs = list(key_envs)
        self._active_index = 0
        self._active_provider: LLMProvider | None = None

    @property
    def active_api_key_env(self) -> str:
        return self._key_envs[self._active_index]

    def generate(self, messages, config) -> LLMExchange:
        while True:
            if self._active_provider is None:
                self._active_provider = self._build_provider(os.getenv(self.active_api_key_env))
            try:
                return self._active_provider.generate(messages, config)
            except Exception as exc:
                last_key = self._active_index + 1 >= len(self._key_envs)
                if last_key or not _is_insufficient_balance_error(exc):
                    raise
                exhausted_env = self.active_api_key_env
                self._active_index += 1
                self._active_provider = None
                log.warning("Insufficient balance on %s; switching to %s", exhausted_env, self.active_api_key_env)


def _is_insufficient_balance_error(exc: BaseException) -> bool:
    return getattr(exc, "status_code", None) == 402 or "insufficient balance" in str(exc).lower()


def create_provider(config: LLMConfig) -> LLMProvider:
    build = PROVIDER_CLASSES.get(config.provider.lower())
    if build is None:
        raise ValueError(f"Unsupported LLM provider: {config.provider}")
    key_envs = [config.api_key_env] if config.api_key_env else []
    for name in config.backup_api_key_envs:
        if not name or name in key_envs:
            continue
        if os.getenv(name):
            key_envs.append(name)
        else:
            log.warning("Backup API key variable %s is not set; ignoring it", name)
    if len(key_envs) > 1:
        return KeyFailoverProvider(build, key_envs)
    return build(os.getenv(config.api_key_env) if config.api_key_env else None)
