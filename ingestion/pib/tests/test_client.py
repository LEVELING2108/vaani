from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from ingestion.pib.client import AccessDeniedError, DownloadError, PibClient
from ingestion.pib.tests.pages import MISSING_PAGE, release_page

Handler = Callable[[httpx.Request], httpx.Response]


def make_client(handler: Handler, cache_dir: Path) -> tuple[PibClient, list[float]]:
    """A client with a fake network. The list records each pause instead of waiting."""
    pauses: list[float] = []
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return PibClient(http, cache_dir, delay_seconds=2, sleep=pauses.append), pauses


def test_downloads_once_then_uses_the_local_copy(tmp_path: Path) -> None:
    client, pauses = make_client(lambda _: httpx.Response(200, text=release_page()), tmp_path)

    first = client.get_page(101)

    assert client.get_page(101) == first
    assert pauses == [2]


def test_missing_release_is_an_error_and_is_not_kept(tmp_path: Path) -> None:
    client, _ = make_client(lambda _: httpx.Response(200, text=MISSING_PAGE), tmp_path)

    with pytest.raises(DownloadError, match="not found"):
        client.get_page(101)
    assert list(tmp_path.iterdir()) == []


def test_retries_with_longer_pauses(tmp_path: Path) -> None:
    replies = iter([httpx.Response(503), httpx.Response(200, text=release_page())])
    client, pauses = make_client(lambda _: next(replies), tmp_path)

    assert "pibReleaseBody" in client.get_page(101)
    assert pauses == [2, 4]


def test_gives_up_after_repeated_network_errors(tmp_path: Path) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    client, pauses = make_client(fail, tmp_path)

    with pytest.raises(DownloadError, match="ConnectTimeout"):
        client.get_page(101)
    assert pauses == [2, 4, 6]


@pytest.mark.parametrize("status", [403, 429])
def test_stops_at_once_when_the_site_refuses(tmp_path: Path, status: int) -> None:
    client, pauses = make_client(lambda _: httpx.Response(status), tmp_path)

    with pytest.raises(AccessDeniedError):
        client.get_page(101)
    assert len(pauses) == 1
