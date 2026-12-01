from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from backend.app.drive import index_public_folder


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Index public Google Drive photos into the local YuNet/ArcFace SQLite database."
    )
    index_mode = parser.add_mutually_exclusive_group()
    index_mode.add_argument(
        "--force",
        action="store_true",
        help="Re-download and reprocess every photo, even if its metadata is unchanged.",
    )
    index_mode.add_argument(
        "--rebuild",
        action="store_true",
        help="Clear old index records and rebuild from the currently listed Drive photos.",
    )
    arguments = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    try:
        totals = index_public_folder(
            force_reindex=arguments.force,
            rebuild=arguments.rebuild,
        )
    except Exception:
        logging.exception("Public Google Drive indexing failed.")
        return 1
    return 1 if totals["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
