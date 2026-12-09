"""Import the checked-in scenario conversation corpus into the PostgreSQL ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from src.integrations.ledger.store import LedgerStore


def main() -> int:
    repository_root = Path(__file__).resolve().parents[3]
    load_dotenv(repository_root / ".env")
    parser = argparse.ArgumentParser(
        description="Import raw scenario conversations into the patient ledger."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=repository_root / "scenarios" / "generated" / "conversations",
        help="corpus directory (default: scenarios/generated/conversations)",
    )
    args = parser.parse_args()
    result = LedgerStore().import_corpus(args.directory)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
