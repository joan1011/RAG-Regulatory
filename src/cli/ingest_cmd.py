"""
CLI ingestion command — delegates to src.ingestion.pipeline.

Usage:
    python -m src.cli.ingest_cmd
    python -m src.cli.ingest_cmd --source bis
    python -m src.cli.ingest_cmd --dry-run
    python -m src.cli.ingest_cmd --skip-download
"""

import argparse
from dotenv import load_dotenv

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="FinReg RAG document ingestion")
    parser.add_argument("--source", help="Only ingest this authority (e.g. 'bis', 'bafin')")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    from src.ingestion.pipeline import run_ingestion
    run_ingestion(
        dry_run=args.dry_run,
        source_filter=args.source,
        skip_download=args.skip_download,
    )


if __name__ == "__main__":
    main()
