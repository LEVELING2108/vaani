"""Command line entry point: python -m ingestion.pib 2010304 2147017"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from ingestion.pib.client import AccessDeniedError, PibClient, build_http_client
from ingestion.pib.collect import collect_releases


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m ingestion.pib", description=__doc__)
    parser.add_argument("release_ids", nargs="+", type=int, help="PRID numbers from PIB links")
    parser.add_argument(
        "--languages", nargs="+", choices=["en", "hi", "mr"], default=["en", "hi", "mr"]
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    with build_http_client() as http:
        client = PibClient(http, cache_dir=args.data_dir / "raw" / "pib")
        try:
            saved, failed = collect_releases(
                client, args.release_ids, set(args.languages), args.data_dir / "processed" / "pib"
            )
        except AccessDeniedError as error:
            logging.error("%s", error)
            return 2

    counts = Counter(release.language for release in saved)
    logging.info("saved %s releases %s, failed %s", len(saved), dict(counts), failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
