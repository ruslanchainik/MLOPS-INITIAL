"""Free search adapter and SSRF-safe, bounded public-page reader."""

import asyncio
import ipaddress
import json
import re
import socket
from html.parser import HTMLParser
from typing import Protocol
from urllib.parse import quote, unquote, urlencode, urljoin, urlsplit

import aiohttp
from aiohttp.abc import AbstractResolver

WIKI_HOSTS = {"en.wikipedia.org", "ru.wikipedia.org"}
USER_AGENT = "MLOPS-Factcheck/1.0 (https://github.com/ruslanchainik/MLOPS-INITIAL)"


class SearchProvider(Protocol):
    async def search(self, query: str) -> list[dict]: ...


def public_address(address):
    if (
        not address.is_global
        or address.is_multicast
        or getattr(address, "ipv4_mapped", None) is not None
    ):
        return False
    if address.version == 6:
        if address.sixtofour or address.teredo:
            return False
        if any(
            address in ipaddress.ip_network(prefix) for prefix in ("64:ff9b::/96", "64:ff9b:1::/48")
        ):
            return False
    return True


def public_url(url):
    parts = urlsplit(url)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username
        or parts.password
    ):
        raise ValueError("Only public HTTP(S) URLs without credentials are allowed")
    if parts.port not in {None, 80 if parts.scheme == "http" else 443}:
        raise ValueError("Nonstandard ports are blocked")
    host = parts.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")) or "%" in host:
        raise ValueError("Private destinations are blocked")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not public_address(address):
            raise ValueError("Non-public IP address")
    return url


class PublicResolver(AbstractResolver):
    async def resolve(self, host, port=0, family=socket.AF_INET):
        results = await asyncio.get_running_loop().getaddrinfo(
            host, port, family=family, type=socket.SOCK_STREAM
        )
        addresses = []
        for af, _, proto, _, addr in results:
            address = ipaddress.ip_address(addr[0])
            if not public_address(address):
                raise ValueError("DNS resolved to a non-public address")
            addresses.append(
                {
                    "hostname": host,
                    "host": str(address),
                    "port": port,
                    "family": af,
                    "proto": proto,
                    "flags": socket.AI_NUMERICHOST,
                }
            )
        if not addresses:
            raise ValueError("No public addresses")
        # aiohttp connects directly to these validated addresses; no second DNS lookup.
        return addresses

    async def close(self):
        pass


async def fetch_public(url, max_bytes=500000):
    connector = aiohttp.TCPConnector(resolver=PublicResolver(), use_dns_cache=False)
    async with aiohttp.ClientSession(
        connector=connector,
        timeout=aiohttp.ClientTimeout(total=12),
        trust_env=False,
        cookie_jar=aiohttp.DummyCookieJar(),
        auto_decompress=False,
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
    ) as client:
        # aiohttp also retries idempotent requests internally by default. Keep
        # one permission equal to one attempted operation, even on disconnect.
        client._retry_connection = False
        for _ in range(4):
            public_url(url)
            async with client.get(url, allow_redirects=False) as response:
                if response.status in {301, 302, 303, 307, 308}:
                    location = response.headers.get("Location")
                    if not location:
                        raise ValueError("Redirect without location")
                    url = urljoin(url, location)
                    continue
                response.raise_for_status()
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("Compressed responses are disabled")
                mime = response.content_type
                if mime not in {"text/html", "text/plain", "application/json"}:
                    raise ValueError("Unsupported source content type")
                chunks = bytearray()
                async for chunk in response.content.iter_chunked(16384):
                    if len(chunks) + len(chunk) > max_bytes:
                        raise ValueError("Source exceeds size limit")
                    chunks.extend(chunk)
                return {
                    "url": url,
                    "content_type": mime,
                    "body": bytes(chunks).decode("utf-8", errors="replace"),
                }
    raise ValueError("Too many redirects")


class PageText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.ignored = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript", "svg"}:
            self.ignored += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "svg"}:
            self.ignored = max(0, self.ignored - 1)

    def handle_data(self, data):
        if not self.ignored:
            self.parts.append(data)


def extract_text(html):
    parser = PageText()
    parser.feed(html)
    return re.sub(r"\s+", " ", " ".join(parser.parts)).strip()[:12000]


def action_data(result):
    data = json.loads(result["body"])
    if not isinstance(data, dict) or "error" in data or "query" not in data:
        raise ValueError("Invalid MediaWiki response")
    return data["query"]


class WikipediaSearch:
    """MediaWiki public API: no paid provider or external API key."""

    def __init__(self, settings, fetch=fetch_public):
        self.settings = settings
        self.fetch = fetch

    async def search(self, query):
        language = "ru" if re.search("[а-яА-Я]", query) else "en"
        base = f"https://{language}.wikipedia.org"
        result = await self.fetch(
            f"{base}/w/api.php?"
            + urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "format": "json",
                    "srnamespace": 0,
                    "srlimit": self.settings.search_max_results,
                    "srsearch": query,
                }
            ),
            self.settings.webpage_max_bytes,
        )
        items = action_data(result).get("search", [])
        return [
            {
                "url": f"{base}/wiki/{quote(item['title'].replace(' ', '_'))}",
                "title": item["title"],
                "snippet": extract_text(item.get("snippet", ""))[:700],
            }
            for item in items[: self.settings.search_max_results]
        ]


class MockSearch:
    async def search(self, query):
        return [
            {
                "url": "https://example.org/mock-evidence",
                "title": "Mock source (not evidence)",
                "snippet": "Local fixture only. No claim has been verified.",
            }
        ]


class WebReader:
    def __init__(self, settings, fetch=fetch_public):
        self.settings = settings
        self.fetch = fetch

    async def read(self, url):
        public_url(url)
        parts = urlsplit(url)
        if parts.hostname in WIKI_HOSTS and parts.path.startswith("/wiki/") and not parts.query:
            # TextExtracts limits exchars to 1200. Request the article text and
            # apply the configured limit after normalizing the extract.
            title = unquote(parts.path.removeprefix("/wiki/"))
            if not title or "|" in title:
                raise ValueError("Expected a single article title")
            params = urlencode(
                {
                    "action": "query",
                    "prop": "extracts",
                    "titles": title,
                    "redirects": 1,
                    "explaintext": 1,
                    "exsectionformat": "plain",
                    "format": "json",
                    "formatversion": 2,
                }
            )
            result = await self.fetch(
                f"https://{parts.hostname}/w/api.php?{params}", self.settings.webpage_max_bytes
            )
            pages = action_data(result).get("pages", [])
            if len(pages) != 1 or not pages[0].get("extract", "").strip():
                raise ValueError("Article extract unavailable")
            excerpt = " ".join(pages[0]["extract"].split())[
                : self.settings.wikipedia_max_chars
            ].rstrip()
            return {"url": url, "text": excerpt, "untrusted": True}
        result = await self.fetch(url, self.settings.webpage_max_bytes)
        body = result["body"]
        return {
            "url": result["url"],
            "text": extract_text(body) if result["content_type"] == "text/html" else body[:12000],
            "untrusted": True,
        }


class MockReader:
    async def read(self, url):
        return {
            "url": url,
            "text": "Local fixture only. No claim has been verified.",
            "untrusted": True,
            "mock": True,
        }
