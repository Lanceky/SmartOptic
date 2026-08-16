"""Firecrawl adapter: open-access full text and guideline pages.

PubMed returns abstracts. The methodology this project actually depends on —
lapse-rate conventions, criterion thresholds, slope priors, staircase parameters
— lives in Methods sections, and rescreening-interval guidance lives on guideline
pages that are not indexed papers at all. This module closes both gaps.

**It is enrichment, and it never raises.** A missing key, exhausted credits
(402), a rate limit (429), a timeout, or a malformed reply all return ``None``.
A literature cycle must complete without it; the Literature Agent then runs in
abstract-only mode and says so in the trace. Anything else would make a nice-to-
have into a single point of failure.

**It is never the origin of a citation.** PubMed remains the source of record,
because it carries the PMIDs and DOIs the validator depends on. Firecrawl only
attaches body text to a record that already exists — except for guideline pages,
which have no PubMed record and are tagged ``source_type="guideline"`` so the
dossier can tell them apart from peer-reviewed work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import httpx

from smartoptic.config import Settings, get_settings
from smartoptic.retrieval.cache import DiskCache
from smartoptic.schemas import ScrapedDoc

FIRECRAWL_SCRAPE_PATH = "/scrape"

CACHE_MAX_AGE_MS = 604_800_000
"""Seven days. Serves Firecrawl's own cached copy — faster, and costs no credit."""

DEFAULT_SECTION_BUDGET = 12_000
"""Characters of body text passed to the model. Whole papers dilute the signal."""

SECTION_PATTERN = re.compile(
    r"^(?P<hashes>#{1,4})\s*(?:\d+[.)]?\s*)?(?P<name>methods?|materials? and methods?|results?|"
    r"discussion|conclusions?|recommendations?)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)

ANY_HEADING = re.compile(r"^(?P<hashes>#{1,6})\s+\S.*$", re.MULTILINE)
"""Every heading is a potential boundary, not just the ones we want to keep.

Without this, the last wanted section runs to end-of-document and swallows the
reference list — which is the worst possible thing to paste into a prompt that
asks a model to cite PMIDs.
"""

WANTED_SECTIONS = ("method", "result", "recommendation", "conclusion")


@dataclass
class FirecrawlClient:
    """Scrapes URLs to clean markdown, or degrades to nothing at all."""

    settings: Settings = field(default_factory=get_settings)
    client: httpx.Client | None = None
    failures: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.cache = DiskCache(self.settings.cache_dir / "firecrawl")

    @property
    def enabled(self) -> bool:
        return self.settings.firecrawl_enabled

    def _http(self) -> httpx.Client:
        if self.client is None:
            self.client = httpx.Client(timeout=self.settings.request_timeout)
        return self.client

    def scrape_markdown(self, url: str) -> ScrapedDoc | None:
        """Clean markdown for ``url``, or ``None`` if enrichment is unavailable.

        Never raises. Every failure path is a reason to continue without full
        text, not a reason to abandon the cycle.
        """
        if (cached := self.cache.get("scrape", url)) is not None:
            return ScrapedDoc.model_validate(cached)

        if not self.enabled:
            self.failures.append(f"{url}: FIRECRAWL_API_KEY not set")
            return None

        try:
            response = self._http().post(
                f"{self.settings.firecrawl_base_url.rstrip('/')}{FIRECRAWL_SCRAPE_PATH}",
                headers={
                    "Authorization": f"Bearer {self.settings.firecrawl_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "url": url,
                    "formats": ["markdown"],
                    "onlyMainContent": True,
                    "maxAge": CACHE_MAX_AGE_MS,
                },
            )
        except httpx.RequestError as exc:
            self.failures.append(f"{url}: {exc}")
            return None

        if response.status_code == 402:
            self.failures.append(f"{url}: Firecrawl credits exhausted (402)")
            return None
        if response.status_code == 429:
            self.failures.append(f"{url}: Firecrawl rate limit (429)")
            return None
        if response.status_code != 200:
            self.failures.append(f"{url}: Firecrawl HTTP {response.status_code}")
            return None

        try:
            data = response.json().get("data") or {}
        except ValueError:
            self.failures.append(f"{url}: Firecrawl returned non-JSON")
            return None

        markdown = (data.get("markdown") or "").strip()
        if not markdown:
            self.failures.append(f"{url}: Firecrawl returned no markdown")
            return None

        doc = ScrapedDoc(
            url=url,
            markdown=markdown,
            title=(data.get("metadata") or {}).get("title"),
        )
        self.cache.set("scrape", url, doc.model_dump(mode="json"))
        return doc

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def __enter__(self) -> FirecrawlClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def extract_sections(markdown: str, budget: int = DEFAULT_SECTION_BUDGET) -> str:
    """Keep the Methods/Results/Recommendations parts, drop the rest.

    A full paper blows the context window of a 16K-context free-tier model and
    buries the methodological detail under introduction and references. Slicing
    by heading is crude but predictable, and predictability matters more than
    cleverness when the output is going into a prompt.

    Falls back to the head of the document when no headings are recognisable,
    since some scrapes return unstructured text.

    A wanted section ends at the next heading of the same or higher level, so
    its own subsections are kept but the following peer section (typically
    References) is not.
    """
    if not markdown:
        return ""

    matches = list(SECTION_PATTERN.finditer(markdown))
    if not matches:
        return markdown[:budget].strip()

    boundaries = [(m.start(), len(m.group("hashes"))) for m in ANY_HEADING.finditer(markdown)]

    chunks: list[str] = []
    for match in matches:
        heading = match.group("name").lower()
        if not any(heading.startswith(w) for w in WANTED_SECTIONS):
            continue
        level = len(match.group("hashes"))
        end = len(markdown)
        for pos, depth in boundaries:
            if pos > match.start() and depth <= level:
                end = pos
                break
        chunks.append(markdown[match.start() : end].strip())

    if not chunks:
        return markdown[:budget].strip()

    out = "\n\n".join(chunks)
    return out[:budget].strip()


def main(argv: list[str] | None = None) -> int:
    """CLI: scrape one URL and show what the model would actually receive."""
    import argparse

    parser = argparse.ArgumentParser(description="Scrape a URL to markdown via Firecrawl")
    parser.add_argument("url")
    parser.add_argument("--full", action="store_true", help="print everything, not just sections")
    args = parser.parse_args(argv)

    with FirecrawlClient() as client:
        if not client.enabled:
            print("FIRECRAWL_API_KEY is not set — enrichment unavailable (this is survivable).")
        doc = client.scrape_markdown(args.url)
        if doc is None:
            for failure in client.failures:
                print(f"skipped: {failure}")
            return 1
        body = doc.markdown if args.full else extract_sections(doc.markdown)
        print(f"title: {doc.title}")
        print(f"chars: {len(doc.markdown)} scraped, {len(body)} kept")
        print("-" * 60)
        print(body[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CACHE_MAX_AGE_MS",
    "DEFAULT_SECTION_BUDGET",
    "FirecrawlClient",
    "extract_sections",
]
