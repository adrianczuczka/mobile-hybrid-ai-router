"""Offline tests for PII-safe query planning (``planner.py``) and code-safe citation verification (``citations.py``)."""

from __future__ import annotations

import asyncio
import time

import pytest
from conftest import StubLlmClient, validate_api_schema

from research_backend.citations import (
    SourceCandidate,
    build_citations,
    verify_and_sanitize_citations,
)
from research_backend.planner import (
    MAX_SUB_QUERY_CHARS,
    QueryPlanner,
    plan_sub_queries,
    strip_redacted_placeholders,
)

# ---------------------------------------------------------------------------
# Planner & PII Placeholder Stripping Tests
# ---------------------------------------------------------------------------


def test_strip_redacted_placeholders_all_variants_and_empty_residuals() -> None:
    cleaned, removed = strip_redacted_placeholders(
        "Compare Android LiteRT-LM latency for [REDACTED_EMAIL_1] and [redacted_phone_2] with REDACTED_SSN_1"
    )
    assert removed == 3
    assert "REDACTED" not in cleaned.upper()
    assert "Android LiteRT-LM latency" in cleaned

    # Redacted-only & stopword-only residuals collapse to empty string -> search skipped!
    for empty_case in [
        "[REDACTED_EMAIL_1]",
        "([REDACTED_SSN_1]), [REDACTED_CREDIT_CARD_1]!",
        "My email is [REDACTED_EMAIL_1] and phone is [REDACTED_PHONE_1]",
        "REDACTED_API_KEY_1",
    ]:
        out, count = strip_redacted_placeholders(empty_case)
        assert count >= 1
        assert out == ""


async def test_planner_redacted_only_skips_search_and_llm_post_plan_gate() -> None:
    planner = QueryPlanner()
    redacted_only = await planner.plan("Check [REDACTED_EMAIL_1] and [REDACTED_SSN_1]")
    assert redacted_only.sub_queries == ()
    assert redacted_only.skipped_reason == "redacted_only_query"
    assert redacted_only.placeholders_removed == 2

    # Post-plan hard gate drops/sanitizes any placeholder an LLM might echo back!
    leaky_llm = StubLlmClient(
        chunks=('{"sub_queries": ["[REDACTED_EMAIL_1]", "LiteRT-LM GPU benchmarks [REDACTED_PHONE_1]", "LiteRT-LM GPU benchmarks"]}',)
    )
    llm_planner = QueryPlanner(llm_client=leaky_llm)
    plan = await llm_planner.plan(
        "Benchmark LiteRT-LM GPU latency for [REDACTED_EMAIL_1]",
        max_sub_queries=3,
        use_llm=True,
    )
    assert plan.used_llm is True
    assert len(plan.sub_queries) == 1
    assert plan.sub_queries[0] == "LiteRT-LM GPU benchmarks"
    assert all("REDACTED" not in sq.upper() for sq in plan.sub_queries)

    # Malformed LLM JSON safely falls back to deterministic extraction
    broken_llm = StubLlmClient(chunks=("not valid json at all",))
    fallback_planner = QueryPlanner(llm_client=broken_llm)
    fallback_plan = await fallback_planner.plan(
        "Compare LiteRT-LM vs llama.cpp on Android smartphones with citations",
        max_sub_queries=3,
        use_llm=True,
    )
    assert fallback_plan.used_llm is False
    assert 1 <= len(fallback_plan.sub_queries) <= 3
    assert all(len(sq) <= MAX_SUB_QUERY_CHARS for sq in fallback_plan.sub_queries)

    # Timeout fallback works cleanly
    class HangingLlm(StubLlmClient):
        async def complete_chat(self, *args: object, **kwargs: object) -> object:  # type: ignore[override]
            await asyncio.sleep(5.0)
            raise AssertionError("should have timed out")

    timeout_planner = QueryPlanner(llm_client=HangingLlm(), timeout_s=0.05)
    t_plan = await timeout_planner.plan("Latest Android ADPF thermal API", use_llm=True)
    assert t_plan.used_llm is False
    assert len(t_plan.sub_queries) == 1


def test_planner_sync_helper_truncation_dedup_and_linear_redos_safety() -> None:
    long_query = "Compare " + ("quantization performance " * 30) + "[REDACTED_EMAIL_1]"
    sub_queries = plan_sub_queries(long_query, search_depth="advanced")
    assert 1 <= len(sub_queries) <= 3
    assert all(len(sq) <= MAX_SUB_QUERY_CHARS for sq in sub_queries)
    assert all("REDACTED" not in sq.upper() for sq in sub_queries)

    # Linear ReDoS test on 30 KB pathological bracket input
    payload = "[REDACTED_" + ("a" * 30_000)
    t0 = time.perf_counter()
    strip_redacted_placeholders(payload)
    assert (time.perf_counter() - t0) < 0.1


# ---------------------------------------------------------------------------
# Citation Construction & Verification Tests
# ---------------------------------------------------------------------------


def test_build_citations_filters_non_http_deduplicates_and_matches_schema() -> None:
    candidates = [
        SourceCandidate(
            title="Bad File URL",
            url="file:///etc/passwd",
            snippet="should be dropped",
            score=0.99,
            provider="evil",
        ),
        SourceCandidate(
            title="JavaScript URL",
            url="javascript:alert(1)",
            snippet="should be dropped",
            score=0.99,
            provider="evil",
        ),
        SourceCandidate(
            title="LiteRT-LM Docs",
            url="https://developer.android.com/ai/litert-lm#overview",
            snippet="Official guide.",
            score=0.90,
            provider="tavily",
            fetched=False,
        ),
        SourceCandidate(
            title="LiteRT-LM Docs (Fetched)",
            url="https://developer.android.com/ai/litert-lm/",
            snippet="Fetched official guide.",
            score=0.95,
            provider="wikipedia",
            fetched=True,
        ),
        SourceCandidate(
            title="Hybrid Routing Paper",
            url="https://arxiv.org/abs/2601.12345",
            snippet="Pareto optimal routing.",
            score=1.4,  # clamped to 1.0
            provider="arxiv",
            fetched=True,
        ),
    ]
    citations = build_citations(candidates, max_sources=5)
    assert len(citations) == 2
    assert [c.index for c in citations] == [1, 2]
    assert citations[0].fetched is True
    assert citations[1].score == 1.0

    for cit in citations:
        dumped = cit.model_dump(mode="json")
        assert "provider" not in dumped
        validate_api_schema(dumped, "Citation")


def test_verify_citations_preserves_code_and_markdown_links_while_stripping_invalid() -> None:
    citations = build_citations(
        [
            SourceCandidate(
                title="Source One",
                url="https://example.com/1",
                snippet="First source.",
                score=0.9,
                provider="wikipedia",
                fetched=True,
            ),
            SourceCandidate(
                title="Source Two",
                url="https://example.com/2",
                snippet="Second source.",
                score=0.8,
                provider="arxiv",
                fetched=False,
            ),
        ]
    )

    answer = (
        "LiteRT-LM runs fast on GPU [1]. "
        "It also handles fallback cleanly [1, 99] and skips bogus [0] and [-1] refs [99].\n"
        "See inline array access `items[0]` and `matrix[99]` plus [1](https://example.com/1).\n"
        "```python\n"
        "x = values[0] + values[99]\n"
        "```\n"
        "[99]: https://example.com/ref-definition\n"
        "Trailing period citation works too. [2]"
    )
    res = verify_and_sanitize_citations(answer, citations)

    # Valid citations kept; grouped [1, 99] sanitized to [1]; [0]/[-1]/[99] stripped cleanly
    assert "LiteRT-LM runs fast on GPU [1]." in res.sanitized_answer
    assert "cleanly [1] and skips bogus and refs." in res.sanitized_answer
    assert " ." not in res.sanitized_answer
    assert "  " not in res.sanitized_answer.splitlines()[0]

    # Code blocks, inline code, Markdown links, and link reference definitions preserved byte-for-byte!
    assert "`items[0]`" in res.sanitized_answer
    assert "`matrix[99]`" in res.sanitized_answer
    assert "[1](https://example.com/1)" in res.sanitized_answer
    assert "x = values[0] + values[99]" in res.sanitized_answer
    assert "[99]: https://example.com/ref-definition" in res.sanitized_answer

    assert res.cited_indices == (1, 2)
    assert res.stripped_indices == (-1, 0, 99)
    assert 0.5 <= res.citation_coverage_ratio <= 1.0


def test_verify_citations_zero_sources_strips_all_and_linear_backticks_perf() -> None:
    res = verify_and_sanitize_citations("Unverified claim [1] and another [2, 3].", [])
    assert res.sanitized_answer == "Unverified claim and another."
    assert res.cited_indices == ()
    assert res.stripped_indices == (1, 2, 3)
    assert res.citation_coverage_ratio == 0.0

    # Coverage handles both "Claim [1]." and "Claim. [1]"
    cits = build_citations(
        [
            SourceCandidate(
                title="S1",
                url="https://example.com/s1",
                snippet="s1",
                score=0.9,
                provider="wikipedia",
            )
        ]
    )
    both = verify_and_sanitize_citations(
        "First sentence uses version 0.18.0 on Android [1]. Second sentence puts tag after period. [1]",
        cits,
    )
    assert both.citation_coverage_ratio == pytest.approx(1.0)

    # Linear-time ReDoS safety on 30 KB unmatched inline backticks inside prose
    evil_run = "prefix " + ("`" * 30_000) + " claim [99]."
    t0 = time.perf_counter()
    evil_res = verify_and_sanitize_citations(evil_run, [])
    assert (time.perf_counter() - t0) < 0.25
    assert "[99]" not in evil_res.sanitized_answer

    evil_alt = "prefix " + ("`a " * 10_000) + "claim [99]."
    t1 = time.perf_counter()
    evil_alt_res = verify_and_sanitize_citations(evil_alt, [])
    assert (time.perf_counter() - t1) < 0.25
    assert "[99]" not in evil_alt_res.sanitized_answer


async def test_planner_blocks_hyphenated_and_overlong_redaction_tokens_and_tracks_estimated_usage() -> None:
    from research_backend.llm.base import LlmUsage

    # Bare hyphenated redaction token stripped cleanly
    cleaned, removed = strip_redacted_placeholders(
        "EMV chip standard for REDACTED-CREDIT-CARD-1 payments"
    )
    assert removed == 1
    assert "REDACTED" not in cleaned.upper()
    assert plan_sub_queries("EMV chip standard for REDACTED-CREDIT-CARD-1 payments") == [
        "EMV chip standard for payments"
    ]

    # Spaced & overlong (>64 char) bracketed redaction token blocked by hard leak gate
    overlong = "[ REDACTED-" + ("A" * 80) + " ]"
    assert plan_sub_queries(f"Check {overlong} Android ADPF guide") == []

    # Ordinary English prose containing "redacted" is NOT dropped
    normal_queries = plan_sub_queries("Why were government documents redacted in 2025?")
    assert len(normal_queries) == 1
    assert "redacted" in normal_queries[0].lower()

    # Hostile LLM emitting spaced overlong redaction token cannot leak it; usage_estimated propagates!
    hostile_llm = StubLlmClient(
        chunks=(
            f'{{"sub_queries": ["LiteRT {overlong} GPU", "Android ADPF thermal API"]}}',
        ),
        usage=LlmUsage(
            prompt_tokens=30,
            completion_tokens=15,
            total_tokens=45,
            reported_cost_usd=None,
            estimated=True,
        ),
    )
    planner = QueryPlanner(llm_client=hostile_llm)
    plan = await planner.plan("Android ADPF thermal API", use_llm=True)
    assert plan.used_llm is True
    assert plan.usage_estimated is True
    assert plan.sub_queries == ("Android ADPF thermal API",)


async def test_planner_round3_colon_tokens_unseparated_brackets_and_redos_60kb() -> None:
    from research_backend.planner import _LEAK_GUARD_RE

    # 1. Colon-delimited bare tokens stripped cleanly (including stopword-only collapse)
    cleaned, removed = strip_redacted_placeholders("Check REDACTED:EMAIL:1 Android ADPF guide")
    assert removed == 1
    assert "REDACTED" not in cleaned.upper()
    assert plan_sub_queries("Check REDACTED:EMAIL:1 Android ADPF guide") == [
        "Check Android ADPF guide"
    ]
    assert strip_redacted_placeholders("My email is REDACTED:EMAIL:1") == ("", 1)

    # 2. Defense-in-depth: _LEAK_GUARD_RE matches all redaction token formats
    for token in (
        "[REDACTED" + ("Z" * 80) + "]",
        "[REDACTED123]",
        "[ REDACTED ]",
        "REDACTED:EMAIL:1",
        "REDACTED-SSN-1",
        "REDACTED_KEY_1",
    ):
        assert _LEAK_GUARD_RE.search(token) is not None, f"expected leak guard match for {token!r}"

    # 3. Unseparated bracketed markers and overlong boundary-split bare tokens are hard-blocked
    for blocked_query in (
        "Check [REDACTED" + ("Z" * 80) + "] Android ADPF guide",
        "Check [REDACTED123] Android ADPF guide",
        "Check REDACTED:" + ("Z" * 80) + " Android ADPF guide",
        "Check REDACTED:" + ("A" * 64) + ":LEAKED_TAIL Android ADPF guide",
        "Check REDACTED-" + ("A" * 64) + "-LEAKED_TAIL Android ADPF guide",
    ):
        assert plan_sub_queries(blocked_query) == []

    # 4. Normal English prose has zero false positives (including interior colon)
    for normal_prose in (
        "redacted document",
        "the report was redacted.",
        "unredacted",
        "Redacted: how FOIA exemptions work",
    ):
        sqs = plan_sub_queries(normal_prose)
        assert len(sqs) == 1
        assert "redacted" in sqs[0].lower()

    # 5. Hostile LLM emitting colon tokens & unseparated overlong bracket markers cannot leak
    hostile_llm = StubLlmClient(
        chunks=(
            '{"sub_queries": ['
            '"Check REDACTED:EMAIL:1 benchmarks", '
            f'"Android [REDACTED{"Y" * 75}] benchmarks", '
            '"Android [REDACTED123] guide", '
            '"Android ADPF benchmarks"'
            "]}",
        )
    )
    planner = QueryPlanner(llm_client=hostile_llm)
    plan = await planner.plan("Android ADPF benchmarks", max_sub_queries=3, use_llm=True)
    assert plan.used_llm is True
    assert plan.sub_queries == ("Check benchmarks", "Android ADPF benchmarks")
    assert all("REDACTED" not in sq.upper() for sq in plan.sub_queries)

    # 6. Strict linear O(N) ReDoS safety on 60 KB pathological inputs
    for payload in (
        "[REDACTED" + (" " * 60_000),
        "REDACTED:" * 6_666,
        ("REDACTED:" + ("A" * 65) + " ") * 800,
    ):
        t0 = time.perf_counter()
        assert plan_sub_queries(payload) == []
        assert (time.perf_counter() - t0) < 0.5


def test_verify_citations_round2_hardening_all_five_edge_cases() -> None:
    from research_backend.schemas import Citation

    cits = build_citations(
        [
            SourceCandidate(
                title="Source One",
                url="https://example.com/1",
                snippet="First.",
                score=0.9,
                provider="wikipedia",
            ),
            SourceCandidate(
                title="Source Two",
                url="https://example.com/2",
                snippet="Second.",
                score=0.8,
                provider="arxiv",
            ),
        ]
    )

    # 1. Parenthetical after space: [99] (announced 2026) stripped; [1] (announced 2026) counted;
    #    real Markdown link [1](https://...) and reference def [99]: https://... preserved!
    bad_paren = verify_and_sanitize_citations(
        "Quantum model uses INT4 [99] (announced 2026).", cits
    )
    assert bad_paren.sanitized_answer == "Quantum model uses INT4 (announced 2026)."
    assert bad_paren.stripped_indices == (99,)

    good_paren = verify_and_sanitize_citations(
        "Quantum model uses INT4 [1] (announced 2026).", cits
    )
    assert good_paren.cited_indices == (1,)
    assert good_paren.citation_coverage_ratio == pytest.approx(1.0)

    link_preserved = verify_and_sanitize_citations(
        "See [1](https://example.com/1) and ref.\n[99]: https://example.com/99", cits
    )
    assert "[1](https://example.com/1)" in link_preserved.sanitized_answer
    assert "[99]: https://example.com/99" in link_preserved.sanitized_answer

    # 2. Inline code `arr[1]` MUST NOT inflate citation_coverage_ratio
    code_cov = verify_and_sanitize_citations(
        "First claim is verified [1]. Access element using `arr[1]` in Python code.",
        cits,
    )
    assert "`arr[1]`" in code_cov.sanitized_answer
    assert code_cov.citation_coverage_ratio == pytest.approx(0.5)

    # 3. CRLF (\r\n\r\n) and whitespace-only blank lines terminate unmatched backticks
    crlf_res = verify_and_sanitize_citations(
        "Paragraph one has unmatched ` backtick.\r\n\r\nParagraph two has bogus [99] and `code`.",
        cits,
    )
    assert "[99]" not in crlf_res.sanitized_answer
    assert "`code`" in crlf_res.sanitized_answer

    ws_blank_res = verify_and_sanitize_citations(
        "Paragraph one has unmatched ` backtick.\r\n   \r\nParagraph two has bogus [99] and `code`.",
        cits,
    )
    assert "[99]" not in ws_blank_res.sanitized_answer

    # 4. Consecutive invalid citations leave zero dangling " ." or double spaces
    adj_period = verify_and_sanitize_citations("Claim [99][100].", cits)
    assert adj_period.sanitized_answer == "Claim."
    adj_triple = verify_and_sanitize_citations("Claim [99][100][101].", cits)
    assert adj_triple.sanitized_answer == "Claim."
    adj_mid = verify_and_sanitize_citations("Claim [99][100] continues smoothly.", cits)
    assert adj_mid.sanitized_answer == "Claim continues smoothly."

    # 5. Non-contiguous citation indices validated by exact set membership
    non_contig = [
        Citation(
            index=2,
            title="Only Two",
            url="https://example.com/two",
            snippet="Two.",
            domain="example.com",
            score=0.9,
            fetched=False,
        )
    ]
    nc_res = verify_and_sanitize_citations("First [1] and second [2].", non_contig)
    assert "[1]" not in nc_res.sanitized_answer
    assert "[2]" in nc_res.sanitized_answer
    assert nc_res.cited_indices == (2,)
    assert nc_res.stripped_indices == (1,)
