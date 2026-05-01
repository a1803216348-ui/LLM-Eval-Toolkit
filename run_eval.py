#!/usr/bin/env python3
"""
Quick-start entry point:
  python run_eval.py                    # mock mode, all models & dims
  python run_eval.py --mock --max-q 5  # fast demo (5 questions each)
  python run_eval.py --models gpt claude --dims code_generation math_calculation
  python run_eval.py --report           # also generate HTML/MD report
"""

import argparse
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="LLM Evaluation Toolkit")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Model keys: deepseek qwen gpt claude")
    parser.add_argument("--dims", nargs="+", default=None,
                        help="Dimensions to evaluate")
    parser.add_argument("--max-q", type=int, default=None,
                        help="Max questions per dimension")
    parser.add_argument("--mock", action="store_true",
                        help="Use mock models (no API keys needed)")
    parser.add_argument("--report", action="store_true",
                        help="Generate HTML + MD report after evaluation")
    parser.add_argument("--app", action="store_true",
                        help="Launch Streamlit dashboard after evaluation")
    args = parser.parse_args()

    # Load .env if present
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    from llm_eval.runner import EvalRunner
    runner = EvalRunner(mock=args.mock)
    results = runner.run(
        model_keys=args.models,
        dimensions=args.dims,
        max_questions=args.max_q,
    )

    if args.report:
        from llm_eval.reporter import Reporter
        from rich.console import Console
        console = Console()
        reporter = Reporter(results)
        paths = reporter.generate_all()
        console.print(f"\n[bold green]✓ Markdown report → {paths['markdown']}[/bold green]")
        console.print(f"[bold green]✓ HTML report    → {paths['html']}[/bold green]")

    if args.app:
        import subprocess
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])

    return results


if __name__ == "__main__":
    main()
