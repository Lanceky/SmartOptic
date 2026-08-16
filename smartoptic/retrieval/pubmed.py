"""PubMed E-utilities: the source of record for every citation in the dossier.

Citations originate here and nowhere else. The Literature Agent may summarise
what these papers say, but it may not add to this list — a reference the model
produced on its own is a fabrication, and the validator in
:mod:`smartoptic.agents.literature` drops anything that did not come out of this
module.

Three details that are easy to get wrong and expensive to get wrong:

**Article IDs must be scoped.** A PubMed record embeds its full reference list,
each reference carrying its own ``ArticleId``. Searching with ``.//ArticleId``
harvests all of them — one paper here yields 54 references' worth — so a citation
would end up wearing some cited work's DOI. IDs are therefore read from
``PubmedData/ArticleIdList`` directly, never by descendant search.

**Open access is checked, not assumed.** Full text is only ever scraped when the
PMC OA service confirms the article is in the open-access subset. It also reports
the licence and, usefully, whether the paper has been **retracted** — which is
worth knowing before citing it.

**Rate limits are respected.** NCBI allows 3 requests/second without an API key
and 10 with one, and asks that ``tool`` and ``email`` identify the caller. Both
are sent, requests are spaced, and everything is cached to disk.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from smartoptic.config import Settings, get_settings
from smartoptic.retrieval.cache import DiskCache
from smartoptic.schemas import Citation, SourceType

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
IDCONV = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
OA_SERVICE = "https://www.ncbi.nlm.nih.gov/pmc/utils/oa/oa.fcgi"
PMC_ARTICLE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"

TOOL_NAME = "smartoptic"
FALLBACK_EMAIL = "smartoptic@example.org"

RATE_LIMIT_NO_KEY = 3.0
RATE_LIMIT_WITH_KEY = 10.0

OPEN_ACCESS_FILTER = '"pubmed pmc open access"[filter]'


class PubMedError(RuntimeError):
    """PubMed could not be reached or returned something unparseable."""


@dataclass
class OpenAccessInfo:
    """What the PMC open-access service says about one article."""

    pmcid: str
    is_open_access: bool
    licence: str | None = None
    retracted: bool = False

    @property
    def url(self) -> str:
        return PMC_ARTICLE_URL.format(pmcid=self.pmcid)


@dataclass
class PubMedClient:
    """A rate-limited, disk-cached E-utilities client."""

    settings: Settings = field(default_factory=get_settings)
    client: httpx.Client | None = None
    _last_request: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.cache = DiskCache(self.settings.cache_dir / "pubmed")

    # -- plumbing ----------------------------------------------------------

    @property
    def _min_interval(self) -> float:
        rate = RATE_LIMIT_WITH_KEY if self.settings.ncbi_api_key else RATE_LIMIT_NO_KEY
        return 1.0 / rate

    def _http(self) -> httpx.Client:
        if self.client is None:
            self.client = httpx.Client(timeout=self.settings.request_timeout, follow_redirects=True)
        return self.client

    def _common_params(self) -> dict[str, str]:
        params = {"tool": TOOL_NAME, "email": self.settings.ncbi_email or FALLBACK_EMAIL}
        if self.settings.ncbi_api_key:
            params["api_key"] = self.settings.ncbi_api_key
        return params

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request = time.monotonic()

    def _get(self, url: str, params: dict[str, Any]) -> httpx.Response:
        self._throttle()
        try:
            response = self._http().get(url, params={**self._common_params(), **params})
        except httpx.RequestError as exc:
            raise PubMedError(f"could not reach {url}: {exc}") from exc
        if response.status_code != 200:
            raise PubMedError(f"{url} returned HTTP {response.status_code}")
        return response

    # -- search ------------------------------------------------------------

    def search(self, query: str, *, retmax: int = 20, open_access_only: bool = False) -> list[str]:
        """Return PMIDs for a query, most relevant first."""
        term = f"{query} AND {OPEN_ACCESS_FILTER}" if open_access_only else query
        identity = f"{term}|{retmax}"

        if (cached := self.cache.get("esearch", identity)) is not None:
            return list(cached)

        response = self._get(
            f"{EUTILS}/esearch.fcgi",
            {"db": "pubmed", "term": term, "retmax": retmax, "retmode": "json", "sort": "relevance"},
        )
        try:
            ids = response.json()["esearchresult"]["idlist"]
        except (ValueError, KeyError) as exc:
            raise PubMedError(f"unexpected esearch payload: {response.text[:200]}") from exc

        self.cache.set("esearch", identity, ids)
        return list(ids)

    # -- fetch -------------------------------------------------------------

    def fetch(self, pmids: list[str]) -> list[Citation]:
        """Fetch full records for PMIDs and parse them into citations."""
        if not pmids:
            return []
        identity = ",".join(sorted(pmids))

        xml_text = self.cache.get("efetch", identity)
        if xml_text is None:
            response = self._get(
                f"{EUTILS}/efetch.fcgi",
                {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"},
            )
            xml_text = response.text
            self.cache.set("efetch", identity, xml_text)

        return parse_efetch(xml_text)

    # -- open access -------------------------------------------------------

    def to_pmcid(self, pmid: str) -> str | None:
        """Resolve a PMID to a PMCID, or None when the article is not in PMC."""
        if (cached := self.cache.get("idconv", pmid)) is not None:
            return cached or None

        response = self._get(IDCONV, {"ids": pmid, "format": "json"})
        try:
            records = response.json().get("records", [])
        except ValueError as exc:
            raise PubMedError("unexpected id-converter payload") from exc

        pmcid = ""
        for record in records:
            if str(record.get("requested-id")) == str(pmid) and record.get("pmcid"):
                pmcid = record["pmcid"]
                break

        self.cache.set("idconv", pmid, pmcid)
        return pmcid or None

    def open_access(self, pmcid: str) -> OpenAccessInfo:
        """Ask the PMC OA service whether this article may be scraped.

        A non-OA article returns ``idIsNotOpenAccess`` and is refused. Scraping
        paywalled full text would breach publisher terms and would not be
        defensible in the writeup, so this check gates every scrape.
        """
        cached = self.cache.get("oa", pmcid)
        if cached is not None:
            return OpenAccessInfo(**cached)

        response = self._get(OA_SERVICE, {"id": pmcid})
        info = parse_oa_response(response.text, pmcid)
        self.cache.set("oa", pmcid, info.__dict__)
        return info

    def open_access_for(self, citation: Citation) -> OpenAccessInfo | None:
        """The OA record for a citation, or None if it is not in PMC at all."""
        pmcid = citation.pmcid_hint or (self.to_pmcid(citation.pmid) if citation.pmid else None)
        if not pmcid:
            return None
        return self.open_access(pmcid)

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def __enter__(self) -> PubMedClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def _article_ids(article: ET.Element) -> dict[str, str]:
    """IDs belonging to *this* article.

    Scoped deliberately: ``.//ArticleId`` would also collect every ID in the
    embedded reference list, silently mislabelling the citation.
    """
    ids: dict[str, str] = {}
    for element in article.findall("PubmedData/ArticleIdList/ArticleId"):
        id_type = element.get("IdType")
        if id_type and element.text and id_type not in ids:
            ids[id_type] = element.text.strip()
    return ids


def _authors(article: ET.Element) -> list[str]:
    names: list[str] = []
    for author in article.findall("MedlineCitation/Article/AuthorList/Author"):
        last = author.findtext("LastName")
        initials = author.findtext("Initials")
        collective = author.findtext("CollectiveName")
        if last:
            names.append(f"{last} {initials}".strip())
        elif collective:
            names.append(collective.strip())
    return names


def _abstract(article: ET.Element) -> str | None:
    """Reassemble a structured abstract, keeping its section labels."""
    parts: list[str] = []
    for node in article.findall("MedlineCitation/Article/Abstract/AbstractText"):
        text = "".join(node.itertext()).strip()
        if not text:
            continue
        label = node.get("Label")
        parts.append(f"{label}: {text}" if label else text)
    return "\n\n".join(parts) if parts else None


def _year(article: ET.Element) -> int | None:
    year = article.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/Year")
    if year and year.isdigit():
        return int(year)
    medline = article.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate")
    if medline:
        head = medline.strip()[:4]
        if head.isdigit():
            return int(head)
    return None


def _source_type(article: ET.Element) -> SourceType:
    types = {t.text for t in article.findall("MedlineCitation/Article/PublicationTypeList/PublicationType")}
    if "Preprint" in types:
        return SourceType.PREPRINT
    if types & {"Guideline", "Practice Guideline", "Consensus Development Conference"}:
        return SourceType.GUIDELINE
    return SourceType.PEER_REVIEWED


def parse_efetch(xml_text: str) -> list[Citation]:
    """Turn an efetch XML payload into citations, skipping unusable records."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise PubMedError(f"efetch returned unparseable XML: {exc}") from exc

    citations: list[Citation] = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext("MedlineCitation/PMID")
        title_node = article.find("MedlineCitation/Article/ArticleTitle")
        title = "".join(title_node.itertext()).strip() if title_node is not None else None
        if not pmid or not title:
            continue

        ids = _article_ids(article)
        citations.append(
            Citation(
                title=title,
                year=_year(article),
                authors=_authors(article),
                journal=article.findtext("MedlineCitation/Article/Journal/Title"),
                pmid=pmid.strip(),
                doi=ids.get("doi"),
                url=PUBMED_URL.format(pmid=pmid.strip()),
                abstract=_abstract(article),
                source_type=_source_type(article),
                pmcid_hint=ids.get("pmc"),
            )
        )
    return citations


def parse_oa_response(xml_text: str, pmcid: str) -> OpenAccessInfo:
    """Read the OA service reply. Anything unexpected means 'do not scrape'."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return OpenAccessInfo(pmcid=pmcid, is_open_access=False)

    if root.find("error") is not None:
        return OpenAccessInfo(pmcid=pmcid, is_open_access=False)

    record = root.find(".//record")
    if record is None:
        return OpenAccessInfo(pmcid=pmcid, is_open_access=False)

    return OpenAccessInfo(
        pmcid=record.get("id", pmcid),
        is_open_access=True,
        licence=record.get("license"),
        retracted=(record.get("retracted", "no").lower() == "yes"),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI: prove citations resolve, without involving a model."""
    import argparse

    parser = argparse.ArgumentParser(description="Search PubMed and print resolvable citations")
    parser.add_argument("query", nargs="+", help="search terms")
    parser.add_argument("-n", "--retmax", type=int, default=8)
    parser.add_argument("--open-access", action="store_true", help="restrict to the PMC OA subset")
    args = parser.parse_args(argv)

    query = " ".join(args.query)
    with PubMedClient() as client:
        pmids = client.search(query, retmax=args.retmax, open_access_only=args.open_access)
        citations = client.fetch(pmids)
        print(f"{len(citations)} citations for: {query}\n")
        for citation in citations:
            oa = client.open_access_for(citation)
            flag = "OA" if oa and oa.is_open_access else "  "
            warn = "  [RETRACTED]" if oa and oa.retracted else ""
            print(f"[{flag}] {citation.pmid}  {citation.title[:78]}{warn}")
            print(f"      {citation.journal or 'unknown journal'} ({citation.year or 'n.d.'})  {citation.url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "OPEN_ACCESS_FILTER",
    "OpenAccessInfo",
    "PubMedClient",
    "PubMedError",
    "parse_efetch",
    "parse_oa_response",
]
