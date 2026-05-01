"""LLM Evaluation Toolkit — multi-dimensional benchmark for DeepSeek/Qwen/GPT/Claude."""

__version__ = "0.1.0"
__author__ = "Yan Biao"

from llm_eval.runner import EvalRunner
from llm_eval.scorer import Scorer
from llm_eval.reporter import Reporter

__all__ = ["EvalRunner", "Scorer", "Reporter"]
