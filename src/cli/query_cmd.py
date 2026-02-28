"""
CLI query interface.

Usage:
    python -m src.cli.query_cmd "What is the minimum CET1 ratio under Basel III?"
    python -m src.cli.query_cmd "What are DORA requirements?" --regulation "DORA"
    python -m src.cli.query_cmd "Explain PSD2 exemptions" --show-sources
"""

import argparse
import sys

import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

load_dotenv()

console = Console()


def main():
    parser = argparse.ArgumentParser(description="FinReg RAG CLI query")
    parser.add_argument("question", help="Regulatory question to answer")
    parser.add_argument("--regulation", help="Filter to specific regulation (e.g. 'Basel III')")
    parser.add_argument("--top-k", type=int, default=5, help="Number of sources to retrieve")
    parser.add_argument("--show-sources", action="store_true", help="Show retrieved chunk text")
    parser.add_argument("--prompt-version", help="Prompt version override (e.g. 'v2')")
    args = parser.parse_args()

    with open("config/settings.yaml") as f:
        settings = yaml.safe_load(f)

    console.print(f"\n[bold blue]FinReg RAG[/bold blue] — Querying: [italic]{args.question}[/italic]\n")

    from src.pipeline.rag_graph import build_rag_graph
    graph = build_rag_graph(settings)

    initial_state = {
        "question": args.question,
        "regulation_filter": [args.regulation] if args.regulation else None,
        "top_k": args.top_k,
        "include_source_text": args.show_sources,
        "prompt_version": args.prompt_version,
        "latency_ms": {},
    }

    with console.status("[bold green]Processing..."):
        result = graph.invoke(initial_state)

    # Display result
    if result.get("declined"):
        console.print(Panel(
            f"[red bold]DECLINED[/red bold]\n\n{result.get('decline_reason', 'Insufficient evidence.')}",
            title="Result",
            border_style="red",
        ))
    else:
        console.print(Panel(
            result.get("final_answer", ""),
            title="[green]Answer[/green]",
            border_style="green",
        ))

    # Display citations
    citations = result.get("citations", [])
    if citations:
        table = Table(title="Sources", show_header=True, header_style="bold cyan")
        table.add_column("#", width=4)
        table.add_column("Document", min_width=30)
        table.add_column("Authority", width=15)
        table.add_column("Page", width=6)
        table.add_column("Relevance", width=10)

        for c in citations:
            table.add_row(
                str(c.get("source_number", "")),
                c.get("source_name", ""),
                c.get("authority", ""),
                str(c.get("page_num", "—")),
                f"{c.get('relevance_score', 0):.3f}",
            )
        console.print(table)

    # Latency summary
    latency = result.get("latency_ms", {})
    console.print(
        f"\n[dim]Latency — retrieval: {latency.get('retrieval_ms', '?')}ms | "
        f"rerank: {latency.get('rerank_ms', '?')}ms | "
        f"generation: {latency.get('generation_ms', '?')}ms[/dim]"
    )


if __name__ == "__main__":
    main()
