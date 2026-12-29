"""Reconstruct the MedAgent medical knowledge vector index with backup and validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.kb_builder import (
    DEFAULT_BACKUP_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_INDEX_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DOCS_DIR,
    DEFAULT_REGISTRY_CSV,
    rebuild_knowledge_index,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-docs-dir", type=Path, default=DEFAULT_RAW_DOCS_DIR)
    parser.add_argument("--registry-csv", type=Path, default=DEFAULT_REGISTRY_CSV)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    parser.add_argument("--no-backup", action="store_true", help="Disable baseline index backup.")
    parser.add_argument(
        "--exclude-restricted",
        action="store_true",
        help="Omit documents flagged as restricted in source_registry.csv for open distribution.",
    )
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = rebuild_knowledge_index(
        raw_docs_dir=args.raw_docs_dir,
        registry_csv_path=args.registry_csv,
        processed_dir=args.processed_dir,
        index_dir=args.index_dir,
        backup_dir=None if args.no_backup else args.backup_dir,
        embedding_model_name=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        exclude_restricted=args.exclude_restricted,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
