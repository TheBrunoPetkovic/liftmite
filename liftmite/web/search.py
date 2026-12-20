"""Web search without an API key.

First choice is the ddgs library, a metasearch client that asks several engines (Bing, Brave,
DuckDuckGo, Google, Mojeek, Wikipedia, ...) and moves on when one blocks automated requests.
DuckDuckGo's plain HTML page is the fallback. Kept behind one function so the search can be
replaced (for example by a local SearXNG) without touching the tools."""

from __future__ import annotations

import html
import re
import urllib.error
import urllib.parse
import urllib.request

ENDPOINT = "https://html.duckduckgo.com/html/"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
MAX_RESULTS = 8


class SearchError(Exception):
    pass


def _clean(fragment: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", "", fragment)).split())


def _real_url(href: str) -> str:
    href = html.unescape(href)
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = urllib.parse.parse_qs(parsed.query).get("uddg", [""])[0]
        return target or href
    return href


def parse_results(page: str) -> list[dict]:
    results = []
    blocks = re.split(r'<div[^>]+class="[^"]*\bresult\b[^"]*"', page)[1:]
    for block in blocks:
        link = re.search(r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not link:
            link = re.search(r'<a[^>]+href="([^"]+)"[^>]+class="[^"]*result__a[^"]*"[^>]*>(.*?)</a>', block, re.S)
        if not link:
            continue
        url = _real_url(link.group(1))
        if "duckduckgo.com/y.js" in url or not url.startswith("http"):
            continue  # ads
        snippet = re.search(r'class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</(?:a|div|td)>', block, re.S)
        results.append({"title": _clean(link.group(2)), "url": url,
                        "snippet": _clean(snippet.group(1)) if snippet else ""})
        if len(results) >= MAX_RESULTS:
            break
    return results


BOT_CHECK_WORDS = ("bots use duckduckgo", "anomaly", "captcha", "select all squares", "unusual traffic")


# Engines tried in order. "auto" can return redirect links without a host ("/go/v1/..."),
# which are useless to the model, so the engines that give real addresses come first.
BACKENDS = ("bing", "yandex", "auto")


def _ddgs(query: str) -> list[dict]:
    from ddgs import DDGS  # optional dependency

    errors = []
    for backend in BACKENDS:
        try:
            raw = DDGS(timeout=10).text(query, max_results=MAX_RESULTS, backend=backend)
        except Exception as error:  # this engine blocked us or found nothing; try the next
            errors.append(f"{backend}: {str(error).splitlines()[0][:60]}")
            continue
        results = []
        for r in raw or []:
            url = r.get("href") or r.get("url") or ""
            if url.startswith("http"):
                results.append({"title": " ".join((r.get("title") or "").split()), "url": url,
                                "snippet": " ".join((r.get("body") or "").split())})
        if results:
            return results[:MAX_RESULTS]
        errors.append(f"{backend}: no usable links")
    raise RuntimeError("; ".join(errors))


def web_search(query: str, timeout: float = 12) -> list[dict]:
    """Top results for query as dicts with title, url and snippet. Raises SearchError."""
    problems = []
    try:
        results = _ddgs(query)
        if results:
            return results
        problems.append("the metasearch returned nothing")
    except ImportError:
        pass
    except Exception as error:  # every engine failed or blocked us
        problems.append(f"metasearch failed ({str(error).splitlines()[0][:120]})")
    try:
        results = _duckduckgo_html(query, timeout)
        if results:
            return results
        problems.append("DuckDuckGo returned no results")
    except SearchError as error:
        problems.append(str(error))
    raise SearchError("; ".join(problems) or "no results")


def _duckduckgo_html(query: str, timeout: float = 12) -> list[dict]:
    data = urllib.parse.urlencode({"q": query, "kl": "wt-wt"}).encode()
    request = urllib.request.Request(ENDPOINT, data=data, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            page = response.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError) as error:
        raise SearchError(f"the search engine could not be reached ({getattr(error, 'reason', error)})") from error
    results = parse_results(page)
    if not results and any(word in page.lower() for word in BOT_CHECK_WORDS):
        raise SearchError("DuckDuckGo asked for a human check (it blocks automated searches)")
    return results
