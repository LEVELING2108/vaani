"""Small pages with the same structure as real PIB release pages."""

HINDI_BODY = """
<p><span>योजना के अंतर्गत प्रति वर्ष 6,000 रुपये
का लाभ दिया जाता है।</span></p>
<p>&nbsp;</p>
<p>यह फरवरी 2019 में शुरू हुई।</p>
<p>*****</p>
<p><strong>एमजी/आरपीएम/केसी/<span>डीए</span></strong></p>
"""

MARATHI_BODY = "<p>या योजनेअंतर्गत दरवर्षी 6,000 रुपये दिले जातात आणि ही केंद्र सरकारची योजना आहे.</p>"
ENGLISH_BODY = "<p>Eligible farmer families receive Rs 6,000 every year.</p>"


def release_page(
    body: str = HINDI_BODY,
    release_id: int = 101,
    html_lang: str = "en",
    date: str = "प्रविष्टि तिथि:\n   22 JUL 2025 6:06PM by PIB Delhi",
    title: str = "पीएम-किसान के पात्रता मानदंड",
    links: str = (
        '<a href="https://pib.gov.in/PressReleasePage.aspx?PRID=100"> English </a> , '
        '<a href="https://pib.gov.in/PressReleasePage.aspx?PRID=102"> Urdu </a> , '
        '<a href="https://pib.gov.in/PressReleasePage.aspx?PRID=103"> Marathi </a>'
    ),
) -> str:
    return f"""<html lang="{html_lang}"><body>
    <div id="MinistryName">कृषि एवं किसान कल्याण मंत्रालय</div>
    <h1 id="Titleh2">{title}</h1>
    <div id="PrDateTime">{date}</div>
    <div id="pibReleaseBody">{body}</div>
    <span id="ReleaseId">(रिलीज़ आईडी: {release_id})</span>
    <div class="ReleaseLang">इन भाषाओं में पढ़ें: {links}</div>
    <a href="https://twitter.com/intent/tweet?url=PRID=999">English</a>
    </body></html>"""


MISSING_PAGE = "<html><body>The Page you have requested is not available at present.</body></html>"
