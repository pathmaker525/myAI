"""Read short, public descriptions from a fixed set of research APIs.

Only the search terms leave this program. Responses are data. A returned
link is for the reader, never a new address for the program to fetch.
"""
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import quote, urlencode
from urllib.request import build_opener, HTTPRedirectHandler, Request


@dataclass(frozen=True)
class Document:
    """Keep provenance attached to a passage through storage and retrieval."""
    provider: str
    url: str
    title: str
    body: str


class NoRedirect(HTTPRedirectHandler):
    """Keep even an HTTP redirect from forwarding a task to another site."""
    def redirect_request(self, *args, **kwargs):
        return None


def fetch(endpoint, params):
    """Bound each HTTPS response and reject API errors before parsing data."""
    request = Request(endpoint + "?" + urlencode(params), headers={
        "User-Agent": "myAI-study/0.1 (https://github.com/pathmaker525/myAI)",
        "Accept": "application/json",
    })
    with build_opener(NoRedirect).open(request, timeout=12) as response:
        payload = response.read(2_000_001)
    if len(payload) > 2_000_000:
        raise ValueError("API response too large")
    data = json.loads(payload)
    if not isinstance(data, dict) or data.get("error"):
        raise ValueError("API returned an error")
    return data


def clean(text):
    """Remove markup and control characters before printing external text."""
    plain = re.sub(r"<[^>]{1,300}>", " ", html.unescape(text or ""))
    return " ".join("".join(c for c in plain if c.isspace() or
                            unicodedata.category(c)[0] != "C").split())


def wikipedia(query):
    """Search and retrieve article introductions in one HTTP request."""
    data = fetch("https://en.wikipedia.org/w/api.php", dict(
        action="query", generator="search", gsrsearch=query, gsrlimit=5,
        prop="extracts", exintro=1, explaintext=1, exlimit=5,
        exchars=1200, format="json", formatversion=2))
    for page in data.get("query", {}).get("pages", []):
        # A numeric ID still resolves when an article changes its title.
        if isinstance(page.get("pageid"), int):
            yield Document("Wikipedia", f"https://en.wikipedia.org/?curid={page['pageid']}",
                           clean(page.get("title")), clean(page.get("extract")))


def openalex(query):
    """Read paper abstracts, which OpenAlex represents as word positions."""
    data = fetch("https://api.openalex.org/works", dict(
        search=query, per_page=10, select="id,title,abstract_inverted_index"))
    for work in data.get("results", []):
        url = work.get("id") or ""
        if not re.fullmatch(r"https://openalex\.org/W[0-9]+", url):
            continue
        # For {"red": [0,2], "blue": [1]}, sorting pairs by position
        # reconstructs "red blue red" without losing repeated words.
        index = work.get("abstract_inverted_index") or {}
        words = sorted((i, word) for word, positions in index.items()
                       for i in positions if isinstance(i, int) and 0 <= i < 500)
        if words:
            yield Document("OpenAlex", url, clean(work.get("title")),
                           clean(" ".join(word for _, word in words)))


def crossref(query):
    """Request only records with abstracts. A DOI identifies the publication."""
    data = fetch("https://api.crossref.org/works", {
        "query.bibliographic": query, "filter": "has-abstract:true",
        "rows": 6, "select": "DOI,title,abstract"})
    for item in data.get("message", {}).get("items", []):
        titles = item.get("title")
        doi = item.get("DOI")
        if titles and isinstance(doi, str) and doi.startswith("10."):
            yield Document("Crossref", "https://doi.org/" + quote(doi),
                           clean(titles[0]), clean(item.get("abstract")))


PROVIDERS = {"Wikipedia": wikipedia, "OpenAlex": openalex, "Crossref": crossref}
