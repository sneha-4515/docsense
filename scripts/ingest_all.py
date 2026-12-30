"""Ingest PDFs from the configured raw_pdfs directory.

Run from the repository root:
    python scripts/ingest_all.py [--input-dir PATH] [--force]
"""
import argparse
from pathlib import Path

from _common import ROOT
from core.config import get_settings
from core.embedder import Embedder
from core.ingestion import ingest_pdf


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Directory to scan recursively (default: configured raw_pdfs directory).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest documents even if their contents have not changed.",
    )
    args = parser.parse_args()

    input_dir = args.input_dir or get_settings().raw_dir
    if args.input_dir and not input_dir.is_absolute():
        input_dir = ROOT / input_dir
    if not input_dir.is_dir():
        parser.error(f"PDF directory does not exist: {input_dir}")

    pdfs = sorted(
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not pdfs:
        parser.error(f"No PDF files found in: {input_dir}")

    embedder = Embedder()
    ready = skipped = failed = 0
    for path in pdfs:
        result = ingest_pdf(path, embedder, force=args.force)
        name = path.relative_to(input_dir)
        if result["status"] == "error":
            failed += 1
            print(f"FAIL {name}: {result.get('error', 'unknown ingestion error')}")
        elif result.get("skipped"):
            skipped += 1
            print(f"SKIP {name}: unchanged")
        else:
            ready += 1
            print(f"OK   {name}: {result['chunks']} chunks, {result['pages']} pages")

    print(f"\nready={ready} skipped={skipped} failed={failed} total={len(pdfs)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
