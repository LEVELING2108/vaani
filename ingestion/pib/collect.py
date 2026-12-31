"""Collects releases together with their translations and saves them as JSON."""

import logging
from collections.abc import Iterable
from pathlib import Path

from ingestion.pib.client import DownloadError, PibClient
from ingestion.pib.models import Language, Release
from ingestion.pib.parser import ReleaseParseError, parse_release

logger = logging.getLogger(__name__)


def collect_releases(
    client: PibClient, release_ids: Iterable[int], languages: set[Language], output_dir: Path
) -> tuple[list[Release], list[int]]:
    """Save each release and its translations. Returns the saved releases and the failed ids."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Release] = []
    failed: list[int] = []
    queue = list(release_ids)
    seen: set[int] = set()

    while queue:
        release_id = queue.pop(0)
        if release_id in seen:
            continue
        seen.add(release_id)

        try:
            release = parse_release(client.get_page(release_id), release_id)
        except (DownloadError, ReleaseParseError) as error:
            logger.error("%s", error)
            failed.append(release_id)
            continue

        queue += [linked for lang, linked in release.translations.items() if lang in languages]
        if release.language in languages:
            path = output_dir / f"{release_id}.json"
            path.write_text(release.model_dump_json(indent=2), encoding="utf-8", newline="\n")
            saved.append(release)
            logger.info("saved %s (%s) %s", release_id, release.language, path)

    return saved, failed
