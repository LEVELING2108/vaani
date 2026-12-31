"""Command line entry point: python -m ingestion.pdf data/raw/pdf/file.pdf --language mr"""

import argparse
import logging
import sys
from pathlib import Path

from ingestion.pdf.ocr import OcrError
from ingestion.pdf.reader import NotAPdfError, read_pdf


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m ingestion.pdf", description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--language", choices=["en", "hi", "mr"], required=True)
    parser.add_argument("--source-url", help="where the file came from, for a single file")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/pdf"))
    args = parser.parse_args()
    if args.source_url and len(args.files) > 1:
        parser.error("--source-url works with one file at a time")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failed = False

    for path in args.files:
        try:
            document = read_pdf(path, args.language, args.source_url)
        except (NotAPdfError, OcrError, OSError) as error:
            logging.error("%s", error)
            failed = True
            continue
        output = args.output_dir / f"{path.stem}.json"
        output.write_text(document.model_dump_json(indent=2), encoding="utf-8", newline="\n")
        logging.info(
            "%s: %s pages, numbers confirmed %s, repaired %s, to review %s",
            output,
            len(document.pages),
            sum(page.numbers_confirmed for page in document.pages),
            sum(page.numbers_repaired for page in document.pages),
            sum(len(page.needs_review) for page in document.pages),
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
