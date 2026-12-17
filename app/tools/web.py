"""Web tools: SSRF-guarded page fetch and Wikipedia search."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx
from pydantic import BaseModel, Field, HttpUrl

from app.tools.resilience import CircuitBreaker, ToolError, call_with_resilience

USER_AGENT = "research-assistant-demo/0.1 (+https://github.com/)"
MAX_BYTES = 2_000_000
MAX_REDIRECTS = 3
DEFAULT_MAX_CHARS = 6000

_fetch_breaker = CircuitBreaker("fetch_url", threshold=8, reset_s=30)
_wiki_breaker = CircuitBreaker("wikipedia_search", threshold=5, reset_s=30)


# ---------------------------------------------------------------- schemas
class FetchUrlInput(BaseModel):
    url: HttpUrl = Field(..., description="Absolute http(s) URL of a public web page.")
    max_chars: int = Field(DEFAULT_MAX_CHARS, ge=500, le=20000, description="Truncate page text to this many characters.")


class FetchUrlOutput(BaseModel):
    url: str
    title: str
    text: str
    truncated: bool


class WikiSearchInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=200, description="Search terms.")
    limit: int = Field(5, ge=1, le=10, description="Number of results.")


class WikiResult(BaseModel):
    title: str
    url: str
    snippet: str


class WikiSearchOutput(BaseModel):
    query: str
    results: list[WikiResult]


# ---------------------------------------------------------------- SSRF guard
def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip)
    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


async def assert_public_url(url: str) -> None:
    """Reject non-http(s) schemes and hosts that resolve to private/internal IPs
    (blocks SSRF into the cloud metadata service, localhost, the VPC, etc.)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ToolError("only absolute http(s) URLs are allowed")
    host = parsed.hostname
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ToolError(f"cannot resolve host {host!r}") from exc
    ips = {info[4][0] for info in infos}
    if not ips or not all(_is_public_ip(ip) for ip in ips):
        raise ToolError(f"host {host!r} resolves to a non-public address")


# ---------------------------------------------------------------- HTML -> text
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag == "title":
            self._in_title = True
        if tag in ("p", "br", "li", "h1", "h2", "h3", "h4", "tr", "div"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    return parser.title.strip(), text


# ---------------------------------------------------------------- tools
async def _get_following_safe_redirects(client: httpx.AsyncClient, url: str) -> httpx.Response:
    for _ in range(MAX_REDIRECTS + 1):
        await assert_public_url(url)
        resp = await client.get(url)
        if resp.is_redirect and "location" in resp.headers:
            url = urljoin(url, resp.headers["location"])
            continue
        resp.raise_for_status()
        return resp
    raise ToolError("too many redirects")


async def fetch_url(url: str, max_chars: int = DEFAULT_MAX_CHARS, *, timeout_s: float = 15.0) -> FetchUrlOutput:
    inp = FetchUrlInput(url=url, max_chars=max_chars)
    target = str(inp.url)

    async def _do() -> httpx.Response:
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,text/plain;q=0.9"},
            follow_redirects=False,
            timeout=timeout_s,
        ) as client:
            return await _get_following_safe_redirects(client, target)

    try:
        resp = await call_with_resilience(_do, timeout_s=timeout_s + 2, breaker=_fetch_breaker)
    except httpx.HTTPStatusError as exc:
        raise ToolError(f"HTTP {exc.response.status_code} fetching {target}") from exc
    except (httpx.HTTPError, asyncio.TimeoutError) as exc:
        raise ToolError(f"network error fetching {target}: {type(exc).__name__}") from exc

    ctype = resp.headers.get("content-type", "")
    if not any(t in ctype for t in ("text/html", "text/plain", "application/xhtml")):
        raise ToolError(f"unsupported content type {ctype!r}")
    raw = resp.content[:MAX_BYTES].decode(resp.encoding or "utf-8", errors="replace")
    title, text = html_to_text(raw) if "html" in ctype else ("", raw)
    truncated = len(text) > inp.max_chars
    return FetchUrlOutput(url=str(resp.url), title=title or target, text=text[: inp.max_chars], truncated=truncated)


async def wikipedia_search(query: str, limit: int = 5, *, timeout_s: float = 10.0) -> WikiSearchOutput:
    inp = WikiSearchInput(query=query, limit=limit)
    params = {
        "action": "query",
        "list": "search",
        "srsearch": inp.query,
        "srlimit": inp.limit,
        "format": "json",
        "utf8": 1,
    }

    async def _do() -> dict:
        async with httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, timeout=timeout_s) as client:
            resp = await client.get("https://en.wikipedia.org/w/api.php", params=params)
            resp.raise_for_status()
            return resp.json()

    try:
        data = await call_with_resilience(_do, timeout_s=timeout_s + 2, breaker=_wiki_breaker)
    except (httpx.HTTPError, asyncio.TimeoutError) as exc:
        raise ToolError(f"wikipedia search failed: {type(exc).__name__}") from exc

    results = []
    for item in data.get("query", {}).get("search", []):
        title = item["title"]
        snippet = re.sub(r"<[^>]+>", "", item.get("snippet", ""))
        results.append(
            WikiResult(
                title=title,
                url="https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                snippet=snippet,
            )
        )
    return WikiSearchOutput(query=inp.query, results=results)
