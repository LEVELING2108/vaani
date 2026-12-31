import pytest

from ingestion.pib.language import detect_language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The scheme pays Rs 6,000 a year.", "en"),
        ("यह योजना किसानों के लिए है और इसका लाभ सीधे खाते में मिलता है।", "hi"),
        ("ही योजना शेतकऱ्यांसाठी आहे आणि लाभ थेट खात्यात जमा होतो.", "mr"),
        ("योजनेची माहिती PM-KISAN आणि DBT पोर्टलवर उपलब्ध आहे.", "mr"),
        ("এই প্রকল্পটি কৃষকদের জন্য।", None),
        ("यो योजना किसानहरूको लागि हो।", None),
        ("6,000", None),
    ],
)
def test_detect_language(text: str, expected: str | None) -> None:
    assert detect_language(text) == expected
