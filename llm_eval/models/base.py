from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelResponse:
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None


class BaseModel(ABC):
    def __init__(self, config: dict):
        self.config = config
        self.name = config["name"]
        self.model_id = config["model_id"]

    @abstractmethod
    def generate(self, prompt: str, system: Optional[str] = None) -> ModelResponse:
        """Send prompt to model and return response."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
