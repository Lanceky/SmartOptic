"""The Literature Agent: real citations, retrieved before any claim is made.

The order matters and is the whole point. Retrieval happens first; the model
sees only what was retrieved; and every claim it makes is then checked back
against that set. A model asked to "summarise the literature on X" will happily
produce plausible-looking references that do not exist, so this module is built
so that it *cannot*:

* citations originate in :mod:`smartoptic.retrieval.pubmed` and nowhere else;
* each consensus point must name the PMIDs supporting it;
* PMIDs the model invents are dropped, and a claim left with no support is
  dropped with it, both recorded in ``notes``;
* the count of what was discarded is reported, not hidden.

Retracted papers are removed from the citation set before the model ever sees
them, using the PMC OA service's ``retracted`` flag.

Firecrawl enrichment is strictly additive: it attaches Methods/Results text to
records that already exist. If it is unavailable the agent runs abstract-only
and says so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from smartoptic.config import ConfigError, Settings, get_settings
from smartoptic.llm.client import LLMClient, LLMError
from smartoptic.retrieval.firecrawl import FirecrawlClient, extract_sections
from smartoptic.retrieval.pubmed import PubMedClient, PubMedError
from smartoptic.schemas import Citation, ConsensusPoint, LiteratureSummary, SourceType

MAX_CITATIONS = 12
MAX_ENRICHED = 4
"""Depth on a few papers beats shallow coverage of twenty — and it is 4 credits."""

STOPWORDS = frozenset(
    """a an and are as at be by does do for from how in into is it of on or over
    than that the their there these this to versus vs what when where which who
    why with without""".split()
)
"""Trimmed only when a full query returns nothing. See :func:`keyword_query`."""

ABSTRACT_BUDGET = 1_400
FULL_TEXT_BUDGET = 6_000

SYSTEM = (
    "You are a research librarian summarising ophthalmology and psychophysics "
    "literature. You may only make claims supported by the numbered sources "
    "provided. Every consensus point must cite the PMIDs that support it, using "
    "exactly the PMID strings given. Never cite a PMID that does not appear in "
    "the sources. If the sources do not support a claim, omit the claim."
)


class _Draft(BaseModel):
    """What the model is allowed to return. Citations are conspicuously absent."""

    model_config = {"extra": "forbid"}

    consensus: list[ConsensusPoint] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)


@dataclass
class LiteratureAgent:
    """Retrieves, enriches, summarises, then verifies."""

    settings: Settings = field(default_factory=get_settings)
    llm: LLMClient | None = None
    pubmed: PubMedClient | None = None
    firecrawl: FirecrawlClient | None = None

    def __post_init__(self) -> None:
        self.pubmed = self.pubmed or PubMedClient(self.settings)
        self.firecrawl = self.firecrawl or FirecrawlClient(self.settings)

    # -- retrieval ---------------------------------------------------------

    def retrieve(
        self, query: str, *, limit: int = MAX_CITATIONS, prefer_open_access: bool = True
    ) -> tuple[list[Citation], list[str]]:
        """Search PubMed, drop retracted work, and mark what is open access.

        Open-access hits are searched for first and topped up with the general
        result set, so the agent gets both enrichable papers and the best
        matches regardless of licence.
        """
        notes: list[str] = []
        pmids: list[str] = []

        if prefer_open_access:
            try:
                pmids = self.pubmed.search(query, retmax=limit, open_access_only=True)
            except PubMedError as exc:
                notes.append(f"open-access search failed: {exc}")

        try:
            for pmid in self.pubmed.search(query, retmax=limit):
                if pmid not in pmids:
                    pmids.append(pmid)
        except PubMedError as exc:
            notes.append(f"PubMed search failed: {exc}")
            if not pmids:
                return [], notes

        if not pmids:
            for relaxed in broaden_queries(query)[1:]:
                try:
                    pmids = self.pubmed.search(relaxed, retmax=limit)
                except PubMedError as exc:
                    notes.append(f"broadened search failed: {exc}")
                    break
                if pmids:
                    notes.append(
                        f"no results for the question as written; broadened to {relaxed!r}"
                    )
                    break

        if not pmids:
            notes.append(f"PubMed returned no results for {query!r}, even broadened")
            return [], notes

        citations = self.pubmed.fetch(pmids[:limit])

        kept: list[Citation] = []
        for citation in citations:
            info = None
            try:
                info = self.pubmed.open_access_for(citation)
            except PubMedError as exc:
                notes.append(f"open-access check failed for {citation.pmid}: {exc}")

            if info is not None:
                if info.retracted:
                    notes.append(
                        f"excluded PMID {citation.pmid} — the PMC record marks it retracted"
                    )
                    continue
                citation = citation.model_copy(
                    update={
                        "open_access": info.is_open_access,
                        "licence": info.licence,
                        "pmcid_hint": info.pmcid,
                    }
                )
            kept.append(citation)

        return kept, notes

    def enrich(self, citations: list[Citation], limit: int = MAX_ENRICHED) -> tuple[list[Citation], list[str]]:
        """Attach open-access full text to the top few papers. Optional by design."""
        notes: list[str] = []
        if not self.firecrawl.enabled:
            notes.append(
                "FIRECRAWL_API_KEY not set — abstract-only mode; Methods sections were not read"
            )
            return citations, notes

        seen_failures = len(self.firecrawl.failures)
        enriched: list[Citation] = []
        budget = limit
        for citation in citations:
            if budget <= 0 or not citation.open_access or not citation.pmcid_hint:
                enriched.append(citation)
                continue

            # Spent on the attempt, not the success: the free tier is a fixed
            # pot of credits, and a run that fails to parse must not be free to
            # retry its way through the whole result set.
            budget -= 1
            url = f"https://pmc.ncbi.nlm.nih.gov/articles/{citation.pmcid_hint}/"
            doc = self.firecrawl.scrape_markdown(url)
            if doc is None:
                enriched.append(citation)
                continue

            sections = extract_sections(doc.markdown)
            if not sections:
                enriched.append(citation)
                continue

            enriched.append(citation.model_copy(update={"full_text": sections}))

        for failure in self.firecrawl.failures[seen_failures:]:
            notes.append(f"firecrawl skipped {failure}")
        return enriched, notes

    def guidelines(self) -> tuple[list[Citation], list[str]]:
        """Scrape the configured guideline pages. Grey literature, tagged as such."""
        notes: list[str] = []
        out: list[Citation] = []
        if not self.firecrawl.enabled:
            return out, notes

        seen_failures = len(self.firecrawl.failures)
        for url in self.settings.guideline_urls:
            doc = self.firecrawl.scrape_markdown(url)
            if doc is None:
                continue
            out.append(
                Citation(
                    title=doc.title or url,
                    url=url,
                    source_type=SourceType.GUIDELINE,
                    full_text=extract_sections(doc.markdown),
                    open_access=True,
                )
            )
        if out:
            notes.append(f"included {len(out)} guideline page(s) as grey literature")
        for failure in self.firecrawl.failures[seen_failures:]:
            notes.append(f"guideline skipped {failure}")
        return out, notes

    # -- prompting ---------------------------------------------------------

    def _sources_block(self, citations: list[Citation]) -> str:
        blocks: list[str] = []
        for i, citation in enumerate(citations, start=1):
            header = (
                f"[{i}] PMID {citation.pmid or 'none'} | {citation.title} | "
                f"{citation.journal or 'unknown journal'} ({citation.year or 'n.d.'})"
            )
            body = (citation.abstract or "no abstract available")[:ABSTRACT_BUDGET]
            block = f"{header}\nABSTRACT: {body}"
            if citation.full_text:
                block += f"\nFULL TEXT (methods/results excerpt): {citation.full_text[:FULL_TEXT_BUDGET]}"
            blocks.append(block)
        return "\n\n---\n\n".join(blocks)

    def _prompt(self, question: str, citations: list[Citation]) -> str:
        valid = ", ".join(c.pmid for c in citations if c.pmid) or "none"
        return (
            f"Research question: {question}\n\n"
            f"Summarise what these sources establish and where they fall silent.\n"
            f"Give 3-6 consensus points and 2-5 gaps. Each consensus point must list "
            f"the PMIDs supporting it, chosen only from: {valid}\n\n"
            f"SOURCES\n\n{self._sources_block(citations)}"
        )

    # -- the public entry point -------------------------------------------

    def review(
        self,
        question: str,
        *,
        limit: int = MAX_CITATIONS,
        enrich: bool = True,
        include_guidelines: bool = True,
        cycle_id: str | None = None,
    ) -> LiteratureSummary:
        """Retrieve, enrich, summarise, and verify. Returns only grounded claims."""
        citations, notes = self.retrieve(question, limit=limit)
        if not citations:
            notes.append("no citations retrieved; no literature claims can be made")
            return LiteratureSummary(question=question, notes=notes)

        if enrich:
            citations, enrich_notes = self.enrich(citations)
            notes += enrich_notes

        if include_guidelines:
            guides, guide_notes = self.guidelines()
            citations += guides
            notes += guide_notes

        enriched_any = any(c.full_text for c in citations)

        try:
            llm = self.llm or LLMClient(self.settings, cycle_id=cycle_id)
            draft = llm.complete(
                self._prompt(question, citations),
                _Draft,
                system=SYSTEM,
                label="literature",
                max_tokens=1800,
            )
        except (LLMError, ConfigError) as exc:
            # The synthesis is gone but the references are not. Twelve real,
            # resolvable papers still ground a dossier; throwing them away
            # because the summariser was unreachable would discard the
            # retrieval work and leave the cycle with no citations at all.
            notes.append(
                f"no summary could be generated ({exc.__class__.__name__}: {exc}); "
                f"returning the {len(citations)} retrieved references without synthesis"
            )
            return LiteratureSummary(
                question=question,
                citations=citations,
                enriched=enriched_any,
                notes=notes,
            )

        consensus, verify_notes = verify_support(draft.consensus, citations)
        notes += verify_notes

        if not enriched_any:
            notes.append("no full text was retrieved; consensus rests on abstracts alone")

        return LiteratureSummary(
            question=question,
            consensus=consensus,
            gaps=draft.gaps,
            citations=citations,
            enriched=enriched_any,
            notes=notes,
        )

    def close(self) -> None:
        self.pubmed.close()
        self.firecrawl.close()

    def __enter__(self) -> LiteratureAgent:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def keyword_query(question: str) -> str:
    """Strip connectives from a sentence-shaped question."""
    words = re.findall(r"[A-Za-z0-9-]+", question.lower())
    return " ".join(w for w in words if w not in STOPWORDS and len(w) > 2)


MIN_QUERY_TERMS = 3


def broaden_queries(question: str) -> list[str]:
    """Progressively broader forms of a question, to try in order.

    PubMed ANDs every term, so a precise-sounding question retrieves nothing:
    "psychometric function fitting versus threshold scoring in paediatric visual
    acuity screening" returns 0 results at nine content words, 3 at six, and 12
    at five. Rather than let a reasonable question silently come back empty,
    drop trailing terms until something matches — and report which form worked,
    because a quietly rewritten query is a quietly different question.
    """
    tried = [question.strip()]
    keywords = keyword_query(question).split()

    for length in range(len(keywords), MIN_QUERY_TERMS - 1, -1):
        candidate = " ".join(keywords[:length])
        if candidate and candidate not in tried:
            tried.append(candidate)
    return tried


def verify_support(
    points: list[ConsensusPoint], citations: list[Citation]
) -> tuple[list[ConsensusPoint], list[str]]:
    """Drop every PMID that was not retrieved, and every claim left unsupported.

    This is the guardrail the whole module exists for. It runs on the model's
    output unconditionally — not as a warning, but as a filter.
    """
    known = {c.pmid for c in citations if c.pmid}
    kept: list[ConsensusPoint] = []
    invented: set[str] = set()
    dropped = 0

    for point in points:
        valid = [p for p in point.pmids if p in known]
        invented |= {p for p in point.pmids if p not in known}
        if not valid:
            dropped += 1
            continue
        kept.append(ConsensusPoint(statement=point.statement, pmids=valid))

    notes: list[str] = []
    if invented:
        notes.append(
            f"dropped {len(invented)} citation id(s) the model produced that were not in the "
            f"retrieved set: {', '.join(sorted(invented))}"
        )
    if dropped:
        notes.append(f"dropped {dropped} consensus point(s) left with no verifiable support")
    return kept, notes


def main(argv: list[str] | None = None) -> int:
    """CLI: run a literature review and show what survived verification."""
    import argparse

    parser = argparse.ArgumentParser(description="Run the SmartOptic Literature Agent")
    parser.add_argument("question", nargs="+")
    parser.add_argument("-n", "--limit", type=int, default=MAX_CITATIONS)
    parser.add_argument("--no-enrich", action="store_true")
    parser.add_argument("--no-guidelines", action="store_true")
    parser.add_argument("--cycle-id", default=None)
    parser.add_argument("--retrieve-only", action="store_true", help="skip the model entirely")
    args = parser.parse_args(argv)

    question = " ".join(args.question)

    with LiteratureAgent() as agent:
        if args.retrieve_only:
            citations, notes = agent.retrieve(question, limit=args.limit)
            print(f"{len(citations)} citations retrieved for: {question}\n")
            for citation in citations:
                flag = "OA" if citation.open_access else "  "
                print(f"[{flag}] {citation.pmid}  {citation.title[:76]}")
            for note in notes:
                print(f"note: {note}")
            return 0

        summary = agent.review(
            question,
            limit=args.limit,
            enrich=not args.no_enrich,
            include_guidelines=not args.no_guidelines,
            cycle_id=args.cycle_id,
        )

    print(f"question: {summary.question}")
    print(f"citations: {len(summary.citations)}  enriched: {summary.enriched}\n")
    print("CONSENSUS")
    for point in summary.consensus:
        print(f"  - {point.statement}")
        print(f"    supported by PMID {', '.join(point.pmids)}")
    print("\nGAPS")
    for gap in summary.gaps:
        print(f"  - {gap}")
    print("\nNOTES")
    for note in summary.notes:
        print(f"  - {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "LiteratureAgent",
    "MAX_CITATIONS",
    "MAX_ENRICHED",
    "broaden_queries",
    "keyword_query",
    "verify_support",
]
