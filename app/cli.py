"""CLI entrypoint for ForgeAI factory and standalone agent runner."""

from __future__ import annotations

import argparse
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.factory import ForgeFactory, GroundabilityBlockedError
from app.llm.client import OllamaUnavailableError
from app.runner.agent_runner import AgentRunner

console = Console()


def cmd_build(args: argparse.Namespace) -> int:
    brief_text = (
        Path(args.brief_file).read_text(encoding="utf-8").strip()
        if args.brief_file
        else args.brief
    )
    if not brief_text:
        console.print("[red]Error: Provide --brief or --brief-file.[/red]")
        return 1

    factory = ForgeFactory()
    try:
        artifacts = factory.run(
            brief=brief_text,
            document_folder=args.docs,
            output_dir=args.out,
            input_fn=(None if args.unattended else input),
            unattended=args.unattended,
            min_eval_cases=args.min_cases,
            max_opt_iterations=args.max_iters,
            progress_cb=lambda msg: console.print(f"[cyan]-> {msg}[/cyan]"),
        )
    except OllamaUnavailableError as exc:
        console.print(Panel(str(exc), title="Ollama Unavailable", border_style="red"))
        return 2
    except GroundabilityBlockedError as exc:
        console.print(
            Panel(
                str(exc),
                title="Blocked by Groundability Guard",
                border_style="yellow",
            )
        )
        return 3

    rep = artifacts.final_report
    table = Table(title=f"ForgeAI Build Summary: {rep.agent_name}")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Output Directory", str(artifacts.output_dir))
    table.add_row("Attached Tools", ", ".join(t.name for t in rep.agent_definition.tools) or "None")
    table.add_row("Eval Cases", str(len(artifacts.eval_set.cases)))
    table.add_row("Iterations Run", str(artifacts.optimization_log.iterations_executed))
    table.add_row("Initial Score", f"{rep.initial_evaluation.overall_score:.3f} ({rep.initial_evaluation.pass_rate:.1%})")
    table.add_row("Final Score", f"{rep.final_score:.3f} ({rep.final_pass_rate:.1%})")
    table.add_row("Stopped Reason", rep.stopped_reason)
    console.print(table)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    try:
        runner = AgentRunner.from_json(args.agent)
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Failed to load agent definition: {exc}[/red]")
        return 1

    console.print(
        Panel(
            f"Loaded [bold]{runner.agent_def.name}[/bold]\n"
            f"Tools: {[t.name for t in runner.agent_def.tools]}\n"
            f"Sources: {runner.agent_def.document_sources}\n"
            "Type 'exit' or 'quit' to stop.",
            title="ForgeAI Generic Agent Runner",
            border_style="green",
        )
    )
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        try:
            res = runner.answer(q)
        except OllamaUnavailableError as exc:
            console.print(f"[red]{exc}[/red]")
            return 2
        status = "[yellow]REFUSED[/yellow]" if res.refused else "[green]GROUNDED[/green]"
        console.print(f"\nAgent ({status}, {res.latency_ms:.0f} ms):\n{res.answer}")
        if res.tool_calls:
            console.print(f"[dim]Tools used: {[t.tool_name for t in res.tool_calls]}[/dim]")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forgeai", description="ForgeAI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Run the full ForgeAI factory on a brief + docs folder")
    p_build.add_argument("--brief", type=str, default="", help="One-paragraph agent brief")
    p_build.add_argument("--brief-file", type=str, default="", help="Path to text file with brief")
    p_build.add_argument("--docs", type=str, required=True, help="Path to documents folder")
    p_build.add_argument("--out", type=str, required=True, help="Output artifacts directory")
    p_build.add_argument("--unattended", action="store_true", help="Skip interactive Q&A prompts")
    p_build.add_argument("--min-cases", type=int, default=20, help="Minimum eval cases (>=20)")
    p_build.add_argument("--max-iters", type=int, default=3, help="Max optimizer iterations (<=3)")
    p_build.set_defaults(func=cmd_build)

    p_chat = sub.add_parser("chat", help="Run interactive chat with any generated AgentDefinition JSON")
    p_chat.add_argument("--agent", type=str, required=True, help="Path to agent_definition.json")
    p_chat.set_defaults(func=cmd_chat)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
