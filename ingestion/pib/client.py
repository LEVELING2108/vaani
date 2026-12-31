"""Downloads PIB pages slowly and keeps a copy, so no page is fetched twice."""

import logging
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from ingestion.pib.parser import RELEASE_URL

logger = logging.getLogger(__name__)

USER_AGENT = "scheme-document-downloader/0.1"
ATTEMPTS = 3


class DownloadError(RuntimeError):
    """This page could not be downloaded."""


class AccessDeniedError(RuntimeError):
    """The site asked us to stop, so the whole run should stop."""


class PibClient:
    def __init__(
        self,
        http: httpx.Client,
        cache_dir: Path,
        delay_seconds: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http
        self._cache_dir = cache_dir
        self._delay_seconds = delay_seconds
        self._sleep = sleep

    def get_page(self, release_id: int) -> str:
        """Return the HTML of a release, from the local copy when there is one."""
        cached = self._cache_dir / f"{release_id}.html"
        if cached.exists():
            return cached.read_text(encoding="utf-8")

        html = self._download(release_id)
        # a missing release is also 200 OK, so check the content before keeping it
        if "pibReleaseBody" not in html:
            raise DownloadError(f"release {release_id}: not found on PIB")

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        partial = cached.with_suffix(".part")
        partial.write_text(html, encoding="utf-8", newline="")
        partial.replace(cached)
        return html

    def _download(self, release_id: int) -> str:
        url = RELEASE_URL.format(release_id=release_id)
        problem = ""
        for attempt in range(1, ATTEMPTS + 1):
            # pause before every request, and longer after each failure
            self._sleep(self._delay_seconds * attempt)
            try:
                response = self._http.get(url)
            except httpx.TransportError as error:
                problem = type(error).__name__
            else:
                if response.status_code in (403, 429):
                    raise AccessDeniedError(f"PIB answered {response.status_code}, stopping")
                if response.is_success:
                    return response.text
                problem = f"status {response.status_code}"
                if response.is_client_error:
                    break
            logger.warning("release %s: %s on attempt %s", release_id, problem, attempt)
        raise DownloadError(f"release {release_id}: {problem}")


def build_http_client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True)
