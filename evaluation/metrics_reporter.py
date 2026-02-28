"""
Reads evaluation_results.json and checks against thresholds.yaml.
Exits with code 1 if any metric is below threshold (CI gate).

Run:
    python -m evaluation.metrics_reporter --results evaluation_results.json --thresholds evaluation/thresholds.yaml
    python -m evaluation.metrics_reporter ... --fail-on-regression   # Used in CI
"""

import argparse
import json
import sys
from pathlib import Path

import yaml
from loguru import logger
from rich.console import Console
from rich.table import Table

console = Console()


def check_thresholds(overall: dict, thresholds: dict) -> list[str]:
    """Check overall scores against thresholds. Returns list of failed metrics."""
    failures = []
    threshold_overall = thresholds.get("overall", {})
    for metric, threshold in threshold_overall.items():
        score = overall.get(metric, 0.0)
        if score < threshold:
            failures.append(
                f"{metric}: {score:.4f} < threshold {threshold:.4f} (gap: {threshold - score:.4f})"
            )
    return failures


def main():
    parser = argparse.ArgumentParser(description="RAGAS metrics reporter + CI gate")
    parser.add_argument("--results", required=True, help="Path to evaluation_results.json")
    parser.add_argument("--thresholds", required=True, help="Path to thresholds.yaml")
    parser.add_argument("--fail-on-regression", action="store_true",
                        help="Exit 1 if any metric below threshold (use in CI)")
    args = parser.parse_args()

    with open(args.results) as f:
        results = json.load(f)
    with open(args.thresholds) as f:
        thresholds = yaml.safe_load(f)

    overall = results.get("overall", {})
    per_reg = results.get("per_regulation", {})
    threshold_overall = thresholds.get("overall", {})
    threshold_per_reg = thresholds.get("per_regulation", {})

    # ── Overall metrics table ─────────────────────────────────────────────────
    table = Table(title="RAGAS Evaluation Results", show_header=True, header_style="bold cyan")
    table.add_column("Metric", min_width=25)
    table.add_column("Score", width=10)
    table.add_column("Threshold", width=10)
    table.add_column("Status", width=10)

    overall_pass = True
    for metric, threshold in threshold_overall.items():
        score = overall.get(metric, 0.0)
        passed = score >= threshold
        if not passed:
            overall_pass = False
        status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        table.add_row(metric, f"{score:.4f}", f"{threshold:.4f}", status)

    console.print(table)

    # ── Per-regulation table ──────────────────────────────────────────────────
    if per_reg:
        reg_table = Table(title="Per-Regulation Results", show_header=True, header_style="bold magenta")
        reg_table.add_column("Regulation", min_width=20)
        reg_table.add_column("Faithfulness", width=14)
        reg_table.add_column("Relevancy", width=12)
        reg_table.add_column("Correctness", width=12)

        for reg, scores in per_reg.items():
            reg_threshold = threshold_per_reg.get(reg, {})
            f_score = scores.get("faithfulness", 0.0)
            f_thresh = reg_threshold.get("faithfulness", threshold_overall.get("faithfulness", 0.85))
            f_color = "green" if f_score >= f_thresh else "red"

            reg_table.add_row(
                reg,
                f"[{f_color}]{f_score:.3f}[/{f_color}]",
                f"{scores.get('answer_relevancy', 0):.3f}",
                f"{scores.get('answer_correctness', 0):.3f}",
            )
        console.print(reg_table)

    # ── Summary ───────────────────────────────────────────────────────────────
    failures = check_thresholds(overall, thresholds)
    console.print(f"\n[bold]Evaluation date:[/bold] {results.get('evaluation_date', 'unknown')}")
    console.print(f"[bold]Questions evaluated:[/bold] {results.get('questions_evaluated', 0)}")

    if failures:
        console.print("\n[red bold]QUALITY GATE FAILED:[/red bold]")
        for f in failures:
            console.print(f"  [red]✗ {f}[/red]")

        if args.fail_on_regression:
            logger.error("CI gate: quality thresholds not met. Blocking merge.")
            sys.exit(1)
    else:
        console.print("\n[green bold]✓ All quality thresholds passed.[/green bold]")


if __name__ == "__main__":
    main()
