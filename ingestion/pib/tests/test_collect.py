from pathlib import Path

import httpx
import pytest

from ingestion.pib.client import AccessDeniedError, PibClient
from ingestion.pib.collect import collect_releases
from ingestion.pib.models import Release
from ingestion.pib.tests.pages import ENGLISH_BODY, MARATHI_BODY, MISSING_PAGE, release_page

PAGES = {
    "100": release_page(ENGLISH_BODY, release_id=100, links='<a href="?PRID=101">हिन्दी</a>'),
    "101": release_page(release_id=101),
    "103": release_page(MARATHI_BODY, release_id=103, links='<a href="?PRID=101">हिन्दी</a>'),
}


def fake_pib(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text=PAGES.get(request.url.params["PRID"], MISSING_PAGE))


@pytest.fixture
def client(tmp_path: Path) -> PibClient:
    http = httpx.Client(transport=httpx.MockTransport(fake_pib))
    return PibClient(http, tmp_path / "raw", sleep=lambda _: None)


def test_follows_translations_and_saves_each_release_once(
    client: PibClient, tmp_path: Path
) -> None:
    saved, failed = collect_releases(client, [101], {"en", "hi", "mr"}, tmp_path / "out")

    assert sorted(release.release_id for release in saved) == [100, 101, 103]
    assert failed == []
    stored = Release.model_validate_json((tmp_path / "out" / "103.json").read_text("utf-8"))
    assert stored.language == "mr"


def test_language_filter_also_applies_to_the_starting_release(
    client: PibClient, tmp_path: Path
) -> None:
    saved, _ = collect_releases(client, [101], {"mr"}, tmp_path / "out")

    assert [release.release_id for release in saved] == [103]


def test_one_bad_release_does_not_stop_the_rest(client: PibClient, tmp_path: Path) -> None:
    saved, failed = collect_releases(client, [999, 100], {"en"}, tmp_path / "out")

    assert [release.release_id for release in saved] == [100]
    assert failed == [999]


def test_a_refusal_stops_the_whole_run(tmp_path: Path) -> None:
    http = httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(403)))
    client = PibClient(http, tmp_path / "raw", sleep=lambda _: None)

    with pytest.raises(AccessDeniedError):
        collect_releases(client, [100, 101], {"en"}, tmp_path / "out")
