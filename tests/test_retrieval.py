"""Tests for retrieval and the Literature Agent.

The property under test throughout is that references cannot be invented. Three
separate mechanisms have to hold for that to be true:

* PubMed XML parsing must attach the *article's* identifiers to a citation and
  never an identifier harvested from its reference list;
* full-text slicing must not paste a reference list into the prompt;
* the model's output must be filtered against the retrieved set.

Everything runs against mock transports, so no key and no network are required.
"""

from __future__ import annotations

import httpx
import pytest

from smartoptic.agents.literature import (
    LiteratureAgent,
    broaden_queries,
    keyword_query,
    verify_support,
)
from smartoptic.config import Settings
from smartoptic.retrieval.cache import DiskCache
from smartoptic.retrieval.firecrawl import FirecrawlClient, extract_sections
from smartoptic.retrieval.pubmed import (
    PubMedClient,
    parse_efetch,
    parse_oa_response,
)
from smartoptic.schemas import Citation, ConsensusPoint, SourceType


def settings_for(tmp_path, **overrides) -> Settings:
    base = dict(
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        runs_dir=tmp_path / "runs",
        ncbi_email="test@example.com",
    )
    base.update(overrides)
    return Settings(**base)


# --------------------------------------------------------------------------
# The reference-list trap
# --------------------------------------------------------------------------

# The article is PMID 40000001 / DOI 10.1/real. Its reference list contains a
# different paper with PMID 12345678 / DOI 10.9/cited. A naive `.//ArticleId`
# harvest attaches the cited work's identifiers to the citation.
EFETCH_WITH_REFERENCES = """<?xml version="1.0"?>
<PubmedArticleSet>
 <PubmedArticle>
  <MedlineCitation>
   <PMID Version="1">40000001</PMID>
   <Article>
    <Journal>
     <JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue>
     <Title>Journal of Real Results</Title>
    </Journal>
    <ArticleTitle>Screening accuracy in schoolchildren</ArticleTitle>
    <Abstract>
     <AbstractText Label="PURPOSE">To measure referral accuracy.</AbstractText>
     <AbstractText Label="RESULTS">Accuracy was <i>poor</i>.</AbstractText>
    </Abstract>
    <AuthorList>
     <Author><LastName>Okoth</LastName><ForeName>Grace</ForeName></Author>
     <Author><LastName>Mwangi</LastName><ForeName>Peter</ForeName></Author>
    </AuthorList>
   </Article>
  </MedlineCitation>
  <PubmedData>
   <ArticleIdList>
    <ArticleId IdType="pubmed">40000001</ArticleId>
    <ArticleId IdType="doi">10.1/real</ArticleId>
    <ArticleId IdType="pmc">PMC7000001</ArticleId>
   </ArticleIdList>
   <ReferenceList>
    <Reference>
     <Citation>A completely different paper.</Citation>
     <ArticleIdList>
      <ArticleId IdType="pubmed">12345678</ArticleId>
      <ArticleId IdType="doi">10.9/cited</ArticleId>
     </ArticleIdList>
    </Reference>
   </ReferenceList>
  </PubmedData>
 </PubmedArticle>
</PubmedArticleSet>
"""


def test_parse_efetch_ignores_reference_list_identifiers():
    (citation,) = parse_efetch(EFETCH_WITH_REFERENCES)
    assert citation.pmid == "40000001"
    assert citation.doi == "10.1/real"
    assert citation.pmcid_hint == "PMC7000001"


def test_parse_efetch_never_adopts_a_cited_works_doi():
    (citation,) = parse_efetch(EFETCH_WITH_REFERENCES)
    assert citation.doi != "10.9/cited"
    assert citation.pmid != "12345678"


def test_parse_efetch_reads_structured_abstract_with_inline_markup():
    (citation,) = parse_efetch(EFETCH_WITH_REFERENCES)
    assert "To measure referral accuracy." in citation.abstract
    assert "Accuracy was poor." in citation.abstract


def test_parse_efetch_reads_metadata():
    (citation,) = parse_efetch(EFETCH_WITH_REFERENCES)
    assert citation.year == 2024
    assert citation.journal == "Journal of Real Results"
    assert "Okoth" in citation.authors[0]


def test_parse_efetch_tolerates_empty_input():
    assert parse_efetch("<PubmedArticleSet></PubmedArticleSet>") == []


# --------------------------------------------------------------------------
# Open access and retraction
# --------------------------------------------------------------------------

OA_YES = """<OA><records returned-count="1">
 <record id="PMC7000001" citation="J Real 2024" license="CC BY" retracted="no">
  <link format="pdf" href="ftp://x/y.pdf"/>
 </record></records></OA>"""

OA_NO = """<OA><error code="idIsNotOpenAccess">identifier is not Open Access</error></OA>"""

OA_RETRACTED = """<OA><records returned-count="1">
 <record id="PMC7000009" license="CC BY-NC" retracted="yes"/></records></OA>"""


def test_parse_oa_grants_access_with_licence():
    info = parse_oa_response(OA_YES, "PMC7000001")
    assert info.is_open_access is True
    assert info.licence == "CC BY"
    assert info.retracted is False


def test_parse_oa_refuses_non_open_access():
    info = parse_oa_response(OA_NO, "PMC7000001")
    assert info.is_open_access is False
    assert info.licence is None


def test_parse_oa_surfaces_retraction():
    info = parse_oa_response(OA_RETRACTED, "PMC7000009")
    assert info.retracted is True


# --------------------------------------------------------------------------
# Disk cache
# --------------------------------------------------------------------------


def test_disk_cache_round_trips(tmp_path):
    cache = DiskCache(tmp_path / "c")
    cache.set("ns", "key", {"a": 1})
    assert cache.get("ns", "key") == {"a": 1}


def test_disk_cache_misses_on_unknown_key(tmp_path):
    assert DiskCache(tmp_path / "c").get("ns", "nope") is None


def test_disk_cache_expires(tmp_path):
    cache = DiskCache(tmp_path / "c", ttl_seconds=0)
    cache.set("ns", "key", {"a": 1})
    assert cache.get("ns", "key") is None


def test_disk_cache_namespaces_are_separate(tmp_path):
    cache = DiskCache(tmp_path / "c")
    cache.set("one", "key", {"v": 1})
    assert cache.get("two", "key") is None


def test_pubmed_second_search_is_served_from_cache(tmp_path):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={"esearchresult": {"idlist": ["40000001"]}})

    transport = httpx.MockTransport(handler)
    client = PubMedClient(settings_for(tmp_path), client=httpx.Client(transport=transport))
    assert client.search("acuity") == ["40000001"]
    assert client.search("acuity") == ["40000001"]
    assert calls["n"] == 1


# --------------------------------------------------------------------------
# Firecrawl degradation
# --------------------------------------------------------------------------


def _firecrawl(tmp_path, handler, **overrides):
    settings = settings_for(tmp_path, firecrawl_api_key="fc-test", **overrides)
    return FirecrawlClient(settings, client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_firecrawl_without_a_key_returns_none_and_records_why(tmp_path):
    client = FirecrawlClient(settings_for(tmp_path))
    assert client.enabled is False
    assert client.scrape_markdown("https://example.com") is None
    assert "FIRECRAWL_API_KEY not set" in client.failures[0]


@pytest.mark.parametrize("status", [402, 429, 500, 401])
def test_firecrawl_http_errors_degrade_to_none(tmp_path, status):
    client = _firecrawl(tmp_path, lambda r: httpx.Response(status, json={"error": "no"}))
    assert client.scrape_markdown("https://example.com") is None
    assert client.failures


def test_firecrawl_timeout_degrades_to_none(tmp_path):
    def handler(request):
        raise httpx.ConnectTimeout("timed out")

    client = _firecrawl(tmp_path, handler)
    assert client.scrape_markdown("https://example.com") is None
    assert client.failures


def test_firecrawl_missing_markdown_degrades_to_none(tmp_path):
    client = _firecrawl(tmp_path, lambda r: httpx.Response(200, json={"data": {}}))
    assert client.scrape_markdown("https://example.com") is None


def test_firecrawl_returns_markdown_on_success(tmp_path):
    payload = {"data": {"markdown": "## Methods\nWe did things.", "metadata": {"title": "T"}}}
    client = _firecrawl(tmp_path, lambda r: httpx.Response(200, json=payload))
    doc = client.scrape_markdown("https://example.com")
    assert doc is not None
    assert doc.title == "T"
    assert "We did things." in doc.markdown


# --------------------------------------------------------------------------
# Section slicing
# --------------------------------------------------------------------------

PAPER = """# Screening accuracy

Introduction text that should be dropped.

## Methods
We enrolled 400 children.

### Participants
Aged six to twelve.

## Results
Accuracy improved by 29.8 percentage points.

## References

1. Ghost A. A paper that does not exist. PMID 99999999.
2. Ghost B. Another one. PMID 88888888.
"""


def test_extract_sections_keeps_methods_and_results():
    out = extract_sections(PAPER)
    assert "We enrolled 400 children." in out
    assert "29.8 percentage points" in out


def test_extract_sections_keeps_subsections():
    assert "Aged six to twelve." in extract_sections(PAPER)


def test_extract_sections_drops_the_reference_list():
    """A reference list in the prompt is a menu of fake PMIDs to cite."""
    out = extract_sections(PAPER)
    assert "99999999" not in out
    assert "88888888" not in out


def test_extract_sections_drops_the_introduction():
    assert "should be dropped" not in extract_sections(PAPER)


def test_extract_sections_falls_back_when_unstructured():
    assert extract_sections("just prose, no headings") == "just prose, no headings"


def test_extract_sections_respects_budget():
    assert len(extract_sections("## Methods\n" + "x" * 50_000, budget=500)) <= 500


def test_extract_sections_handles_empty():
    assert extract_sections("") == ""


# --------------------------------------------------------------------------
# The central guardrail: fabricated citations are removed
# --------------------------------------------------------------------------


def _citations(*pmids) -> list[Citation]:
    return [Citation(pmid=p, title=f"Paper {p}", source_type=SourceType.PEER_REVIEWED) for p in pmids]


def test_verify_support_keeps_grounded_points():
    points = [ConsensusPoint(statement="Screening over-refers", pmids=["111"])]
    kept, notes = verify_support(points, _citations("111", "222"))
    assert [p.statement for p in kept] == ["Screening over-refers"]
    assert notes == []


def test_verify_support_drops_a_fabricated_pmid():
    points = [ConsensusPoint(statement="X", pmids=["111", "99999999"])]
    kept, notes = verify_support(points, _citations("111"))
    assert kept[0].pmids == ["111"]
    assert any("99999999" in n for n in notes)


def test_verify_support_drops_a_point_with_no_real_support():
    points = [ConsensusPoint(statement="Invented finding", pmids=["99999999"])]
    kept, notes = verify_support(points, _citations("111"))
    assert kept == []
    assert any("no verifiable support" in n for n in notes)


def test_verify_support_drops_a_point_citing_nothing():
    kept, _ = verify_support([ConsensusPoint(statement="Vibes", pmids=[])], _citations("111"))
    assert kept == []


def test_verify_support_reports_how_many_were_dropped():
    points = [
        ConsensusPoint(statement="a", pmids=["999"]),
        ConsensusPoint(statement="b", pmids=["888"]),
    ]
    _, notes = verify_support(points, _citations("111"))
    assert any("2 consensus point" in n for n in notes)


def test_verify_support_with_no_citations_keeps_nothing():
    points = [ConsensusPoint(statement="a", pmids=["111"])]
    assert verify_support(points, [])[0] == []


# --------------------------------------------------------------------------
# The agent end to end, with every boundary mocked
# --------------------------------------------------------------------------


class FakeLLM:
    """Stands in for the model, and cites a paper that was never retrieved."""

    def __init__(self, draft):
        self.draft = draft
        self.prompts: list[str] = []

    def complete(self, prompt, response_model, **kwargs):
        self.prompts.append(prompt)
        return response_model(**self.draft)


def _pubmed_handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "esearch" in url:
        return httpx.Response(200, json={"esearchresult": {"idlist": ["40000001"]}})
    if "efetch" in url:
        return httpx.Response(200, text=EFETCH_WITH_REFERENCES)
    if "oa.fcgi" in url:
        return httpx.Response(200, text=OA_YES)
    return httpx.Response(404)


def _agent(tmp_path, draft, **overrides) -> tuple[LiteratureAgent, FakeLLM]:
    settings = settings_for(tmp_path, **overrides)
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(_pubmed_handler)))
    llm = FakeLLM(draft)
    agent = LiteratureAgent(settings=settings, llm=llm, pubmed=pubmed)
    return agent, llm


DRAFT = {
    "consensus": [
        {"statement": "Screening over-refers", "pmids": ["40000001"]},
        {"statement": "A finding from nowhere", "pmids": ["99999999"]},
    ],
    "gaps": ["No data from Kenya"],
}


def test_review_returns_only_verified_claims(tmp_path):
    agent, _ = _agent(tmp_path, DRAFT)
    summary = agent.review("acuity screening", include_guidelines=False)
    assert [p.statement for p in summary.consensus] == ["Screening over-refers"]


def test_review_records_the_fabrication_it_dropped(tmp_path):
    agent, _ = _agent(tmp_path, DRAFT)
    summary = agent.review("acuity screening", include_guidelines=False)
    assert any("99999999" in n for n in summary.notes)


def test_review_citations_come_from_pubmed_not_the_model(tmp_path):
    agent, _ = _agent(tmp_path, DRAFT)
    summary = agent.review("acuity screening", include_guidelines=False)
    assert summary.cited_pmids == {"40000001"}


def test_review_marks_open_access_and_licence(tmp_path):
    agent, _ = _agent(tmp_path, DRAFT)
    summary = agent.review("acuity screening", include_guidelines=False)
    assert summary.citations[0].open_access is True
    assert summary.citations[0].licence == "CC BY"


def test_review_says_when_it_ran_abstract_only(tmp_path):
    agent, _ = _agent(tmp_path, DRAFT)
    summary = agent.review("acuity screening", include_guidelines=False)
    assert summary.enriched is False
    assert any("FIRECRAWL_API_KEY not set" in n for n in summary.notes)
    assert any("abstracts alone" in n for n in summary.notes)


def test_review_prompt_lists_only_retrieved_pmids(tmp_path):
    agent, llm = _agent(tmp_path, DRAFT)
    agent.review("acuity screening", include_guidelines=False)
    assert "40000001" in llm.prompts[0]
    assert "99999999" not in llm.prompts[0]


def test_review_excludes_retracted_papers(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if "oa.fcgi" in str(request.url):
            return httpx.Response(200, text=OA_RETRACTED)
        return _pubmed_handler(request)

    settings = settings_for(tmp_path)
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(handler)))
    agent = LiteratureAgent(settings=settings, llm=FakeLLM(DRAFT), pubmed=pubmed)
    summary = agent.review("acuity screening", include_guidelines=False)

    assert summary.citations == []
    assert any("retracted" in n for n in summary.notes)


def test_review_makes_no_claims_when_nothing_was_retrieved(tmp_path):
    """No literature means no literature findings — not a plausible guess."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"esearchresult": {"idlist": []}})

    settings = settings_for(tmp_path)
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(handler)))
    llm = FakeLLM(DRAFT)
    agent = LiteratureAgent(settings=settings, llm=llm, pubmed=pubmed)
    summary = agent.review("nonsense query", include_guidelines=False)

    assert summary.consensus == []
    assert llm.prompts == []


def test_review_enriches_open_access_papers(tmp_path):
    payload = {"data": {"markdown": PAPER, "metadata": {"title": "T"}}}
    settings = settings_for(tmp_path, firecrawl_api_key="fc-test")
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(_pubmed_handler)))
    firecrawl = FirecrawlClient(
        settings,
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))),
    )
    agent = LiteratureAgent(settings=settings, llm=FakeLLM(DRAFT), pubmed=pubmed, firecrawl=firecrawl)
    summary = agent.review("acuity screening", include_guidelines=False)

    assert summary.enriched is True
    assert "We enrolled 400 children." in summary.citations[0].full_text


def test_enrichment_never_puts_a_reference_list_in_the_prompt(tmp_path):
    payload = {"data": {"markdown": PAPER, "metadata": {"title": "T"}}}
    settings = settings_for(tmp_path, firecrawl_api_key="fc-test")
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(_pubmed_handler)))
    firecrawl = FirecrawlClient(
        settings,
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))),
    )
    llm = FakeLLM(DRAFT)
    agent = LiteratureAgent(settings=settings, llm=llm, pubmed=pubmed, firecrawl=firecrawl)
    agent.review("acuity screening", include_guidelines=False)

    assert "99999999" not in llm.prompts[0]


def test_enrichment_skips_papers_that_are_not_open_access(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if "oa.fcgi" in str(request.url):
            return httpx.Response(200, text=OA_NO)
        return _pubmed_handler(request)

    scraped: list[str] = []

    def firecrawl_handler(request: httpx.Request) -> httpx.Response:
        scraped.append(str(request.url))
        return httpx.Response(200, json={"data": {"markdown": PAPER}})

    settings = settings_for(tmp_path, firecrawl_api_key="fc-test")
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(handler)))
    firecrawl = FirecrawlClient(
        settings, client=httpx.Client(transport=httpx.MockTransport(firecrawl_handler))
    )
    agent = LiteratureAgent(settings=settings, llm=FakeLLM(DRAFT), pubmed=pubmed, firecrawl=firecrawl)
    summary = agent.review("acuity screening", include_guidelines=False)

    assert scraped == []
    assert summary.enriched is False


def test_enrichment_budget_counts_attempts_not_successes(tmp_path):
    """Free-tier credits are finite; a paper that fails to parse must not be
    free to retry its way through the entire result set."""
    attempts: list[str] = []

    def firecrawl_handler(request: httpx.Request) -> httpx.Response:
        attempts.append(str(request.url))
        return httpx.Response(200, json={"data": {"markdown": "no headings, no sections"}})

    settings = settings_for(tmp_path, firecrawl_api_key="fc-test")
    firecrawl = FirecrawlClient(
        settings, client=httpx.Client(transport=httpx.MockTransport(firecrawl_handler))
    )
    agent = LiteratureAgent(settings=settings, llm=FakeLLM(DRAFT), firecrawl=firecrawl)

    oa = [
        Citation(
            pmid=str(i),
            title=f"Paper {i}",
            source_type=SourceType.PEER_REVIEWED,
            open_access=True,
            pmcid_hint=f"PMC{i}",
        )
        for i in range(10)
    ]
    out, _ = agent.enrich(oa, limit=2)

    assert len(attempts) == 2
    assert len(out) == 10


def test_enrich_does_not_re_report_failures_on_a_second_call(tmp_path):
    settings = settings_for(tmp_path, firecrawl_api_key="fc-test")
    firecrawl = FirecrawlClient(
        settings,
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(402, json={}))),
    )
    agent = LiteratureAgent(settings=settings, llm=FakeLLM(DRAFT), firecrawl=firecrawl)
    oa = [
        Citation(
            pmid="1",
            title="P",
            source_type=SourceType.PEER_REVIEWED,
            open_access=True,
            pmcid_hint="PMC1",
        )
    ]
    _, first = agent.enrich(list(oa))
    _, second = agent.enrich(list(oa))
    assert len(first) == len(second) == 1


# --------------------------------------------------------------------------
# Query broadening — a question that retrieves nothing must not do so silently
# --------------------------------------------------------------------------


def test_keyword_query_strips_connectives():
    out = keyword_query("Does fitting beat thresholding in children with amblyopia?")
    assert "does" not in out.split()
    assert "with" not in out.split()
    assert "fitting" in out.split()


def test_broaden_queries_starts_with_the_question_as_asked():
    assert broaden_queries("visual acuity screening children")[0] == "visual acuity screening children"


def test_broaden_queries_gets_progressively_shorter():
    forms = broaden_queries("does psychometric function fitting beat threshold scoring in children")
    lengths = [len(f.split()) for f in forms[1:]]
    assert lengths == sorted(lengths, reverse=True)


def test_broaden_queries_stops_before_becoming_meaningless():
    forms = broaden_queries("a b c psychometric function fitting threshold scoring children")
    assert min(len(f.split()) for f in forms) >= 3


def test_broaden_queries_does_not_repeat_itself():
    forms = broaden_queries("psychometric function fitting")
    assert len(forms) == len(set(forms))


def test_retrieve_broadens_when_the_full_question_finds_nothing(tmp_path):
    """PubMed ANDs every term, so a precise question can match zero papers."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "esearch" in url:
            term = dict(request.url.params).get("term", "")
            seen.append(term)
            # Only the short form matches anything.
            hits = ["40000001"] if len(term.split()) <= 4 else []
            return httpx.Response(200, json={"esearchresult": {"idlist": hits}})
        if "efetch" in url:
            return httpx.Response(200, text=EFETCH_WITH_REFERENCES)
        return httpx.Response(200, text=OA_YES)

    settings = settings_for(tmp_path)
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(handler)))
    agent = LiteratureAgent(settings=settings, llm=FakeLLM(DRAFT), pubmed=pubmed)

    citations, notes = agent.retrieve("does psychometric fitting beat threshold scoring in children")

    assert len(citations) == 1
    assert any("broadened to" in n for n in notes)


def test_retrieve_says_so_when_even_broadening_finds_nothing(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"esearchresult": {"idlist": []}})

    settings = settings_for(tmp_path)
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(handler)))
    agent = LiteratureAgent(settings=settings, llm=FakeLLM(DRAFT), pubmed=pubmed)

    citations, notes = agent.retrieve("nonsense query about nothing at all")
    assert citations == []
    assert any("no results" in n for n in notes)


def test_review_keeps_its_citations_when_the_model_is_unavailable(tmp_path):
    """Real references survive a summariser outage — they were retrieved, not generated."""
    from smartoptic.llm.client import LLMTransportError

    class Unreachable:
        def complete(self, *a, **k):
            raise LLMTransportError("no route to host")

    settings = settings_for(tmp_path)
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(_pubmed_handler)))
    agent = LiteratureAgent(settings=settings, llm=Unreachable(), pubmed=pubmed)
    summary = agent.review("acuity screening", include_guidelines=False)

    assert summary.cited_pmids == {"40000001"}
    assert summary.consensus == []
    assert any("no summary could be generated" in n for n in summary.notes)


def test_review_makes_no_claims_when_the_model_is_unavailable(tmp_path):
    """Losing the summariser must never mean inventing the summary."""
    from smartoptic.llm.client import LLMTransportError

    class Unreachable:
        def complete(self, *a, **k):
            raise LLMTransportError("down")

    settings = settings_for(tmp_path)
    pubmed = PubMedClient(settings, client=httpx.Client(transport=httpx.MockTransport(_pubmed_handler)))
    summary = LiteratureAgent(settings=settings, llm=Unreachable(), pubmed=pubmed).review(
        "acuity screening", include_guidelines=False
    )
    assert summary.consensus == []
    assert summary.gaps == []
