from typing import Protocol

from ..config import LLMConfig
from ..types import LLMExchange


class LLMProvider(Protocol):
    def generate(self, messages: list[dict[str, str]], config: LLMConfig) -> LLMExchange:
        ...
