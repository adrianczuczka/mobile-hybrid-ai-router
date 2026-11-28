"""Unified async web-research agent orchestrating planning, search, fetch, synthesis & verification.

Both ``POST /v1/research`` and ``POST /v1/research/stream`` execute the exact same
``ResearchAgent.run_stream`` pipeline, guaranteeing identical citation numbering,
placeholder hygiene, cost accounting, and monotonic timing metrics.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from research_backend.accounting import LlmUsageInput, StageTimer, UsageAccountant
from research_backend.citations import (
    SourceCandidate,
    build_citations_with_excerpts,
    verify_and_sanitize_citations,
)
from research_backend.config import Settings
from research_backend.fetcher import (
    FetchedPage,
    SafePageFetcher,
    SsrfBlockedError,
    validate_url_syntax,
)
from research_backend.llm.base import (
    FinishReasonLiteral,
    LlmClient,
    LlmMessage,
    LlmNotConfiguredError,
    LlmUsage,
)
from research_backend.planner import QueryPlan, QueryPlanner, strip_redacted_placeholders
from research_backend.schemas import (
    Citation,
    FinishReason,
    ProviderInfo,
    ResearchRequest,
    ResearchResponse,
    SearchDepth,
    SearchStatus,
    SseDeltaEvent,
    SseDoneEvent,
    SseSourcesEvent,
    SseStage,
    SseStatusEvent,
)
from research_backend.search.base import SearchExecutionStats, SearchHit
from research_backend.search.composite import CompositeSearchProvider
from router_core import HybridRouterEngine, PrivacyMode

SseEventName = Literal["status", "sources", "delta", "done", "error"]

_DEGRADED_DISCLOSURE_NOTE = (
    "Note: Live web search was unavailable (degraded mode); "
    "this answer was generated without external web citations."
)
_MAX_EXCERPT_CHARS_PER_SOURCE = 1_500


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """Single typed event emitted by ``ResearchAgent.run_stream``."""

    event: SseEventName
    payload: dict[str, Any]


def _has_degraded_disclosure(text: str) -> bool:
    lower = text.lower()
    has_search_term = "web search" in lower or "live search" in lower or "external search" in lower
    has_unavail_term = any(
        marker in lower for marker in ("unavailable", "degraded", "failed", "offline", "without web")
    )
    return has_search_term and has_unavail_term


def _build_synthesis_messages(
    *,
    query: str,
    citations: list[Citation],
    fetched_excerpts: dict[int, str],
    search_status: SearchStatus,
) -> list[LlmMessage]:
    if citations:
        source_blocks: list[str] = []
        for cit in citations:
            excerpt = fetched_excerpts.get(cit.index, "").strip()
            body = excerpt[:_MAX_EXCERPT_CHARS_PER_SOURCE] if excerpt else cit.snippet
            source_blocks.append(
                f"[{cit.index}] {cit.title}\n"
                f"URL: {cit.url}\n"
                f"Content: {body}"
            )
        sources_text = "\n\n".join(source_blocks)
        system_prompt = (
            "You are a precise, platform-agnostic AI research assistant. "
            "Synthesize a clear, well-structured, factual answer grounded ONLY in the numbered "
            "sources provided below. Cite factual claims inline using [1], [2], etc. matching "
            "the exact source numbers. NEVER invent citation indices outside the provided range "
            "and NEVER fabricate URLs. If the sources do not cover part of the question, state "
            "that clearly."
        )
        user_prompt = (
            f"Question:\n{query}\n\n"
            f"Verified Web Sources (1..{len(citations)}):\n{sources_text}\n\n"
            "Write a concise, cited research answer."
        )
    elif search_status == SearchStatus.DEGRADED:
        system_prompt = (
            "You are a precise AI research assistant. Live web search is currently unavailable "
            "(degraded mode), so NO external web sources were retrieved. Begin or conclude with "
            "an explicit note that live web search was unavailable, answer conservatively from "
            "general knowledge where safe, and DO NOT output any bracketed numeric citations "
            "like [1] or fabricate URLs."
        )
        user_prompt = f"Question:\n{query}"
    elif search_status == SearchStatus.OK:
        system_prompt = (
            "You are a precise AI research assistant. Web search completed with no matching "
            "results for this request. Answer clearly and conservatively without using "
            "bracketed numeric citations like [1] or fabricating URLs."
        )
        user_prompt = f"Question:\n{query}"
    else:
        system_prompt = (
            "You are a precise AI research assistant. Web search was skipped for this request. "
            "Answer clearly and concisely without using bracketed numeric citations like [1] "
            "or fabricating URLs."
        )
        user_prompt = f"Question:\n{query}"

    return [
        LlmMessage(role="system", content=system_prompt),
        LlmMessage(role="user", content=user_prompt),
    ]


class ResearchAgent:
    """Async research agent executing planning -> search -> SSRF-safe fetch -> LLM synthesis."""

    def __init__(
        self,
        *,
        llm_client: LlmClient,
        search_provider: CompositeSearchProvider,
        page_fetcher: SafePageFetcher,
        accountant: UsageAccountant,
        settings: Settings,
        router_engine: HybridRouterEngine | None = None,
        planner: QueryPlanner | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._search_provider = search_provider
        self._page_fetcher = page_fetcher
        self._accountant = accountant
        self._settings = settings
        self._router_engine = router_engine
        self._planner = planner or QueryPlanner(
            llm_client=llm_client,
            timeout_s=settings.planner_timeout_seconds,
        )

    async def run_stream(
        self,
        request: ResearchRequest,
        *,
        request_id: str,
    ) -> AsyncIterator[AgentEvent]:
        """Run the full research workflow, yielding schema-validated SSE ``AgentEvent`` items."""
        if not self._llm_client.is_configured:
            raise LlmNotConfiguredError()

        timer = StageTimer()

        # Defense-in-depth PII hygiene: idempotently redact any raw PII when caller
        # did not explicitly opt into ALLOW_CLOUD.
        effective_query = request.query
        if self._router_engine is not None and request.privacy_mode != PrivacyMode.ALLOW_CLOUD:
            pii_scan = self._router_engine.scan_pii(request.query)
            if pii_scan.has_pii:
                effective_query = pii_scan.redacted_prompt

        # --- Stage 1: Planning ---
        yield AgentEvent(
            event="status",
            payload=SseStatusEvent(
                stage=SseStage.PLANNING,
                detail="Sanitizing query and planning research sub-queries.",
                elapsed_ms=timer.elapsed_ms(),
            ).model_dump(mode="json"),
        )
        plan_t0 = time.perf_counter()
        plan: QueryPlan | None = None
        sub_queries: list[str] = []
        if request.enable_web_search:
            depth_limit = 3 if request.search_depth == SearchDepth.ADVANCED else 2
            max_sq = min(self._settings.search_max_subqueries, depth_limit)
            plan = await self._planner.plan(
                effective_query,
                max_sub_queries=max_sq,
                use_llm=self._settings.planner_use_llm,
                request_id=request_id,
            )
            sub_queries = list(plan.sub_queries)
            # Defense-in-depth: prevent a hostile/hallucinating planner LLM from injecting raw PII
            if (
                plan.used_llm
                and self._router_engine is not None
                and request.privacy_mode != PrivacyMode.ALLOW_CLOUD
            ):
                scrubbed_sub_queries: list[str] = []
                seen_sq: set[str] = set()
                for sq in sub_queries:
                    sq_scan = self._router_engine.scan_pii(sq)
                    candidate_sq = sq_scan.redacted_prompt if sq_scan.has_pii else sq
                    cleaned_sq, _ = strip_redacted_placeholders(candidate_sq)
                    if cleaned_sq:
                        dedup_key = " ".join(cleaned_sq.lower().split())
                        if dedup_key not in seen_sq:
                            seen_sq.add(dedup_key)
                            scrubbed_sub_queries.append(cleaned_sq)
                sub_queries = scrubbed_sub_queries
        timer.plan_ms = (time.perf_counter() - plan_t0) * 1000.0

        # --- Stage 2: Concurrent Web Search ---
        hits: tuple[SearchHit, ...] = ()
        provider_stats: tuple[SearchExecutionStats, ...] = ()
        providers_used: list[str] = []
        search_status: SearchStatus = SearchStatus.SKIPPED

        if request.enable_web_search and sub_queries:
            yield AgentEvent(
                event="status",
                payload=SseStatusEvent(
                    stage=SseStage.SEARCHING,
                    detail=f"Searching web across {len(sub_queries)} sub-quer{'y' if len(sub_queries) == 1 else 'ies'}.",
                    elapsed_ms=timer.elapsed_ms(),
                ).model_dump(mode="json"),
            )
            search_result = await self._search_provider.search(
                sub_queries,
                original_query=plan.sanitized_query if plan is not None else effective_query,
                max_results=request.max_sources,
                search_depth=request.search_depth.value,
            )
            hits = search_result.hits
            provider_stats = search_result.provider_stats
            providers_used = list(search_result.providers_used)
            search_status = SearchStatus(search_result.search_status)
            timer.search_ms = search_result.search_ms
        else:
            search_status = SearchStatus.SKIPPED
            timer.search_ms = 0.0

        # Pre-filter syntactically unsafe / SSRF-blocked URLs before selecting fetch slots
        # so SSRF traps cannot starve lower-ranked legitimate hits of fetch slots.
        safe_hits: list[SearchHit] = []
        for hit in hits:
            try:
                validate_url_syntax(hit.url)
            except SsrfBlockedError:
                continue
            safe_hits.append(hit)

        # --- Stage 3: SSRF-Safe Page Fetching ---
        fetched_by_url: dict[str, FetchedPage] = {}
        if safe_hits:
            max_fetch = min(len(safe_hits), self._settings.fetch_max_pages, request.max_sources)
            urls_to_fetch = [hit.url for hit in safe_hits[:max_fetch]]
            yield AgentEvent(
                event="status",
                payload=SseStatusEvent(
                    stage=SseStage.FETCHING,
                    detail=f"Fetching and extracting up to {len(urls_to_fetch)} candidate source pages.",
                    elapsed_ms=timer.elapsed_ms(),
                ).model_dump(mode="json"),
            )
            fetch_t0 = time.perf_counter()
            pages = await self._page_fetcher.fetch_many(urls_to_fetch)
            timer.fetch_ms = (time.perf_counter() - fetch_t0) * 1000.0
            for page in pages:
                fetched_by_url[page.url] = page

        # Build verified 1..K citations BEFORE synthesis so SSE sources, deltas, and done align.
        # Exclude any runtime SSRF-blocked URLs (e.g. DNS -> private IP or SSRF redirect).
        # Transient DNS/network failures (ssrf_blocked=False) remain cited with fetched=False + snippet.
        candidates: list[SourceCandidate] = []
        for hit in safe_hits:
            fetched_page = fetched_by_url.get(hit.url)
            if fetched_page is not None and fetched_page.ssrf_blocked:
                continue
            is_fetched = bool(fetched_page is not None and fetched_page.ok and fetched_page.text)
            title = (
                fetched_page.title
                if (is_fetched and fetched_page is not None and fetched_page.title and not hit.title)
                else hit.title
            )
            snippet = hit.snippet or (
                fetched_page.text[:300] if (is_fetched and fetched_page is not None) else ""
            )
            candidates.append(
                SourceCandidate(
                    title=title,
                    url=hit.url,
                    snippet=snippet,
                    score=hit.score,
                    provider=hit.provider,
                    fetched=is_fetched,
                    content=fetched_page.text if (is_fetched and fetched_page is not None) else "",
                )
            )

        citations, fetched_excerpts = build_citations_with_excerpts(
            candidates,
            max_sources=request.max_sources,
        )

        # Always emit sources event before synthesis begins.
        yield AgentEvent(
            event="sources",
            payload=SseSourcesEvent(
                sub_queries=sub_queries,
                citations=citations,
                search_status=search_status,
                search_ms=round(max(0.0, timer.search_ms), 3),
            ).model_dump(mode="json"),
        )

        # --- Stage 4: Grounded Streaming Synthesis ---
        resolved_model = (request.model_override or "").strip() or self._llm_client.model_name
        yield AgentEvent(
            event="status",
            payload=SseStatusEvent(
                stage=SseStage.SYNTHESIZING,
                detail=f"Synthesizing grounded answer with {resolved_model}.",
                elapsed_ms=timer.elapsed_ms(),
            ).model_dump(mode="json"),
        )

        messages = _build_synthesis_messages(
            query=effective_query,
            citations=citations,
            fetched_excerpts=fetched_excerpts,
            search_status=search_status,
        )
        prompt_text_for_est = "\n".join(msg.content for msg in messages)

        raw_parts: list[str] = []
        token_index = 0
        final_usage: LlmUsage | None = None
        finish_reason: FinishReasonLiteral = "stop"

        async for delta in self._llm_client.stream_chat(
            messages,
            model=resolved_model,
            temperature=self._settings.llm_temperature,
            max_tokens=self._settings.llm_max_tokens,
            request_id=request_id,
        ):
            if delta.text:
                timer.mark_first_token(delta.llm_ttft_ms)
                raw_parts.append(delta.text)
                yield AgentEvent(
                    event="delta",
                    payload=SseDeltaEvent(
                        text=delta.text,
                        token_index=token_index,
                    ).model_dump(mode="json"),
                )
                token_index += 1
            if delta.is_final:
                timer.set_llm_ttft(delta.llm_ttft_ms)
                if delta.usage is not None:
                    final_usage = delta.usage
                if delta.finish_reason is not None:
                    finish_reason = delta.finish_reason

        raw_answer = "".join(raw_parts)
        verification = verify_and_sanitize_citations(raw_answer, citations)
        final_answer = verification.sanitized_answer
        coverage_ratio = verification.citation_coverage_ratio

        if search_status == SearchStatus.DEGRADED and not citations:
            coverage_ratio = 0.0
            if not _has_degraded_disclosure(final_answer):
                if final_answer.strip():
                    final_answer = f"{final_answer.rstrip()}\n\n*{_DEGRADED_DISCLOSURE_NOTE}*"
                else:
                    final_answer = _DEGRADED_DISCLOSURE_NOTE

        # --- Usage & Cost Accounting ---
        llm_calls: list[LlmUsageInput] = []
        if plan is not None and plan.used_llm:
            llm_calls.append(
                LlmUsageInput(
                    model_id=self._llm_client.model_name,
                    provider=self._llm_client.provider_name,
                    prompt_tokens=plan.prompt_tokens,
                    completion_tokens=plan.completion_tokens,
                    total_tokens=plan.prompt_tokens + plan.completion_tokens,
                    upstream_cost_usd=plan.llm_cost_usd,
                    prompt_text=plan.sanitized_query,
                    completion_text=" ".join(plan.sub_queries),
                    upstream_estimated=plan.usage_estimated,
                )
            )

        llm_calls.append(
            LlmUsageInput(
                model_id=resolved_model,
                provider=self._llm_client.provider_name,
                prompt_tokens=final_usage.prompt_tokens if final_usage is not None else None,
                completion_tokens=final_usage.completion_tokens if final_usage is not None else None,
                total_tokens=final_usage.total_tokens if final_usage is not None else None,
                upstream_cost_usd=(
                    final_usage.reported_cost_usd if final_usage is not None else None
                ),
                prompt_text=prompt_text_for_est,
                completion_text=raw_answer,
                upstream_estimated=final_usage.estimated if final_usage is not None else True,
            )
        )

        search_counts: dict[str, int] = {}
        for stat in provider_stats:
            if stat.succeeded_queries > 0:
                search_counts[stat.pricing_key] = (
                    search_counts.get(stat.pricing_key, 0) + stat.succeeded_queries
                )

        usage_metrics = self._accountant.compute_usage(
            llm_calls=llm_calls,
            search_provider_counts=search_counts,
        )
        timing_metrics = timer.finish()
        provider_info = ProviderInfo(
            llm_provider=self._llm_client.provider_name,
            llm_model=resolved_model,
            search_providers=providers_used,
        )

        done_event = SseDoneEvent(
            request_id=request_id,
            answer=final_answer,
            citations=citations,
            sub_queries=sub_queries,
            search_status=search_status,
            provider=provider_info,
            usage=usage_metrics,
            timing=timing_metrics,
            citation_coverage_ratio=coverage_ratio,
            finish_reason=FinishReason(finish_reason),
        )
        yield AgentEvent(event="done", payload=done_event.model_dump(mode="json"))

    async def run(
        self,
        request: ResearchRequest,
        *,
        request_id: str,
    ) -> ResearchResponse:
        """Non-streaming execution reusing ``run_stream`` for 100% logic parity."""
        done_payload: dict[str, Any] | None = None
        async for event in self.run_stream(request, request_id=request_id):
            if event.event == "done":
                done_payload = event.payload
        assert done_payload is not None
        return ResearchResponse.model_validate(done_payload)
