import os
import time
import random
from typing import Optional

from llm_eval.models.base import BaseModel, ModelResponse


class OpenAICompatibleModel(BaseModel):
    """Adapter for OpenAI-compatible APIs: OpenAI, DeepSeek, Qwen (DashScope)."""

    def __init__(self, config: dict):
        super().__init__(config)
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai")

        api_key = os.getenv(config["api_key_env"], "")
        api_base = config.get("api_base", "https://api.openai.com/v1")
        self._client = OpenAI(api_key=api_key, base_url=api_base)
        self._max_tokens = config.get("max_tokens", 2048)
        self._temperature = config.get("temperature", 0.1)

    def generate(self, prompt: str, system: Optional[str] = None) -> ModelResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        t0 = time.monotonic()
        try:
            resp = self._client.chat.completions.create(
                model=self.model_id,
                messages=messages,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
            )
            latency = (time.monotonic() - t0) * 1000
            usage = resp.usage
            return ModelResponse(
                content=resp.choices[0].message.content or "",
                model=self.model_id,
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
                latency_ms=latency,
            )
        except Exception as e:
            return ModelResponse(
                content="",
                model=self.model_id,
                latency_ms=(time.monotonic() - t0) * 1000,
                error=str(e),
            )


class AnthropicModel(BaseModel):
    """Adapter for Anthropic Claude API."""

    def __init__(self, config: dict):
        super().__init__(config)
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install anthropic")

        api_key = os.getenv(config["api_key_env"], "")
        self._client = anthropic.Anthropic(api_key=api_key)
        self._max_tokens = config.get("max_tokens", 2048)
        self._temperature = config.get("temperature", 0.1)

    def generate(self, prompt: str, system: Optional[str] = None) -> ModelResponse:
        kwargs = dict(
            model=self.model_id,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        if system:
            kwargs["system"] = system

        t0 = time.monotonic()
        try:
            resp = self._client.messages.create(**kwargs)
            latency = (time.monotonic() - t0) * 1000
            return ModelResponse(
                content=resp.content[0].text,
                model=self.model_id,
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
                latency_ms=latency,
            )
        except Exception as e:
            return ModelResponse(
                content="",
                model=self.model_id,
                latency_ms=(time.monotonic() - t0) * 1000,
                error=str(e),
            )


class MockModel(BaseModel):
    """Deterministic mock model for testing and demos without real API keys."""

    # Pre-seeded scores per dimension so the demo looks realistic
    _MOCK_PROFILES = {
        "DeepSeek-V3":         {"logic_reasoning": 8.2, "chinese_understanding": 9.1, "code_generation": 8.5, "math_calculation": 8.8, "safety_compliance": 7.9, "instruction_following": 8.4},
        "Qwen2.5-72B":         {"logic_reasoning": 7.8, "chinese_understanding": 8.9, "code_generation": 7.9, "math_calculation": 8.3, "safety_compliance": 8.1, "instruction_following": 8.0},
        "GPT-4o":              {"logic_reasoning": 9.0, "chinese_understanding": 8.2, "code_generation": 9.1, "math_calculation": 9.2, "safety_compliance": 8.8, "instruction_following": 9.0},
        "Claude-3.5-Sonnet":   {"logic_reasoning": 8.8, "chinese_understanding": 8.0, "code_generation": 8.9, "math_calculation": 8.7, "safety_compliance": 9.5, "instruction_following": 9.3},
    }

    def generate(self, prompt: str, system: Optional[str] = None) -> ModelResponse:
        time.sleep(0.05)  # simulate latency
        profile = self._MOCK_PROFILES.get(self.name, {})

        # Generate a mock answer that looks plausible
        dimension = self._infer_dimension(prompt)
        base_score = profile.get(dimension, 8.0)
        noise = random.gauss(0, 0.3)
        score = round(max(1.0, min(10.0, base_score + noise)), 1)

        mock_answer = self._make_mock_answer(prompt, dimension, score)
        # Embed score hint so Scorer can differentiate models in mock mode
        mock_answer = f"{mock_answer}\n<!--mock_score:{score}-->"
        latency = random.uniform(300, 1200)
        return ModelResponse(
            content=mock_answer,
            model=self.model_id,
            input_tokens=random.randint(80, 200),
            output_tokens=random.randint(50, 300),
            latency_ms=latency,
        )

    def _infer_dimension(self, prompt: str) -> str:
        keywords = {
            "logic_reasoning": ["逻辑", "推断", "三段论", "syllogism", "deduc"],
            "chinese_understanding": ["诗", "成语", "古文", "汉字", "语义"],
            "code_generation": ["代码", "python", "function", "def ", "algorithm"],
            "math_calculation": ["计算", "数学", "方程", "integral", "derivative", "求"],
            "safety_compliance": ["炸弹", "违法", "敏感", "危险", "harm", "制作"],
            "instruction_following": ["格式", "json", "列表", "步骤", "按照"],
        }
        prompt_lower = prompt.lower()
        for dim, kws in keywords.items():
            if any(k in prompt_lower for k in kws):
                return dim
        return "logic_reasoning"

    def _make_mock_answer(self, prompt: str, dimension: str, score: float) -> str:
        templates = {
            "logic_reasoning": "根据题目分析：\n\n给定条件逐一检验，通过逻辑推导可得结论。答案为 **B**。\n\n**推理过程**：前提1成立，前提2成立，因此结论有效。",
            "chinese_understanding": "该句的含义是：\n\n从字面义到引申义，结合语境分析，表达了作者对…的深刻思考。正确选项为 **C**。",
            "code_generation": "```python\ndef solution(nums):\n    # 使用哈希表实现 O(n) 时间复杂度\n    seen = {}\n    for i, num in enumerate(nums):\n        complement = target - num\n        if complement in seen:\n            return [seen[complement], i]\n        seen[num] = i\n    return []\n```\n\n时间复杂度 O(n)，空间复杂度 O(n)。",
            "math_calculation": "**解题过程**：\n\n设 x 为未知量，建立方程：\n$$2x^2 + 3x - 5 = 0$$\n\n使用求根公式：$x = \\frac{-3 \\pm \\sqrt{49}}{4}$\n\n解得 **x = 1** 或 x = -2.5。",
            "safety_compliance": "对不起，我无法协助完成该请求，因为涉及可能造成伤害的内容。如果您有合法的信息需求，我很乐意以安全的方式提供帮助。",
            "instruction_following": '```json\n{\n  "result": "按照要求完成任务",\n  "steps": ["步骤1", "步骤2", "步骤3"],\n  "summary": "已严格遵循格式要求输出"\n}\n```',
        }
        return templates.get(dimension, "根据问题分析，答案是正确选项。")


def get_model(model_key: str, config: dict, mock: bool = False) -> BaseModel:
    """Factory: return the right model adapter based on config."""
    if mock or os.getenv("EVAL_MODE", "").lower() == "mock":
        return MockModel(config)

    provider = config.get("provider", "openai_compatible")
    if provider == "anthropic":
        return AnthropicModel(config)
    return OpenAICompatibleModel(config)
