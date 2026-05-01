"""Command-line entry point: llm-eval run / llm-eval report / llm-eval app"""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="llm-eval",
        description="LLM Evaluation Toolkit — benchmark DeepSeek/Qwen/GPT/Claude",
    )
    sub = parser.add_subparsers(dest="command")

    # run
    run_p = sub.add_parser("run", help="Run evaluation benchmark")
    run_p.add_argument("--models", nargs="+", default=None,
                       help="Model keys (deepseek qwen gpt claude)")
    run_p.add_argument("--dims", nargs="+", default=None,
                       help="Dimensions to evaluate")
    run_p.add_argument("--max-q", type=int, default=None,
                       help="Max questions per dimension (for quick test)")
    run_p.add_argument("--mock", action="store_true",
                       help="Use mock models (no API keys needed)")
    run_p.add_argument("--report", action="store_true",
                       help="Auto-generate report after evaluation")

    # report
    rep_p = sub.add_parser("report", help="Generate report from saved results")
    rep_p.add_argument("results_file", nargs="?", help="Path to results JSON (default: latest)")

    # app
    sub.add_parser("app", help="Launch Streamlit visualization dashboard")

    args = parser.parse_args()

    if args.command == "run":
        _cmd_run(args)
    elif args.command == "report":
        _cmd_report(args)
    elif args.command == "app":
        _cmd_app()
    else:
        parser.print_help()


def _cmd_run(args):
    from dotenv import load_dotenv
    load_dotenv()

    from llm_eval.runner import EvalRunner
    from llm_eval.reporter import Reporter
    from rich.console import Console

    console = Console()
    runner = EvalRunner(mock=args.mock)
    results = runner.run(
        model_keys=args.models,
        dimensions=args.dims,
        max_questions=args.max_q,
    )

    if args.report:
        reporter = Reporter(results)
        paths = reporter.generate_all()
        console.print(f"\n[green]Report (MD) → {paths['markdown']}[/green]")
        console.print(f"[green]Report (HTML) → {paths['html']}[/green]")


def _cmd_report(args):
    import json
    from pathlib import Path
    from llm_eval.reporter import Reporter
    from rich.console import Console

    console = Console()
    results_dir = Path("results")

    if args.results_file:
        results_path = Path(args.results_file)
    else:
        # Pick latest
        files = sorted(results_dir.glob("eval_*.json"))
        if not files:
            console.print("[red]No results found. Run `llm-eval run` first.[/red]")
            sys.exit(1)
        results_path = files[-1]

    console.print(f"Loading: {results_path}")
    with open(results_path, encoding="utf-8") as f:
        results = json.load(f)

    reporter = Reporter(results)
    paths = reporter.generate_all()
    console.print(f"[green]MD  → {paths['markdown']}[/green]")
    console.print(f"[green]HTML → {paths['html']}[/green]")


def _cmd_app():
    import subprocess
    app_path = Path(__file__).parent.parent / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)])
