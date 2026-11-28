# Platform-Agnostic Cloud Research Agent API Contract (`/v1`)

> **Authority**: Bound strictly to Draft 2020-12 JSON Schemas in [`shared/schemas/research_api.schema.json`](../shared/schemas/research_api.schema.json), [`shared/schemas/device_context.schema.json`](../shared/schemas/device_context.schema.json), and [`shared/schemas/routing_decision.schema.json`](../shared/schemas/routing_decision.schema.json). Every request and response object enforces `additionalProperties: false` and finite IEEE-754 JSON numbers.

---

## 1. Overview, Base URLs & Platform Agnosticism

The FastAPI backend (`backend/src/research_backend/`) exposes a versioned `/v1` JSON + Server-Sent Events (SSE over `POST`) wire protocol designed for any mobile, desktop, or web client (Android reference client in `android/app/`, future iOS Swift client, CLI/eval runners).

| Client Environment | Recommended Base URL | Notes |
|---|---|---|
| Local workstation / `curl` | `http://127.0.0.1:8000` | Default `uvicorn research_backend.main:app --port 8000` |
| Android Emulator | `http://10.0.2.2:8000` | Host loopback alias inside AVD |
| Physical Android device (`adb`) | `http://127.0.0.1:8000` | Run `adb reverse tcp:8000 tcp:8000` |
| iOS Simulator | `http://127.0.0.1:8000` | Shares macOS host loopback |

### Common Request & Response Headers

| Header | Direction | Behavior |
|---|---|---|
| `X-Request-ID` | Request / Response | Optional client trace ID matching `^[A-Za-z0-9._:-]{1,128}$`. Echoed on EVERY response (2xx, 4xx, 5xx, SSE). Generated server-side (`req_<16-hex>`) if omitted or invalid. On `/v1/research*`, a **valid** JSON body `request_id` matching `^[A-Za-z0-9._:-]{1,128}$` takes precedence and is mirrored into `X-Request-ID`; an invalid body `request_id` falls back to the validated `X-Request-ID` header without clobbering it. |
| `Authorization` | Request (Optional) | Required ONLY when the server sets `API_AUTH_TOKEN`. Format: `Bearer <token>` (case-insensitive `Bearer` scheme per RFC 6750; verified via constant-time UTF-8 `hmac.compare_digest` on `POST /v1/*`; `GET /v1/health` and `GET /v1/models` stay open for probes). |
| `Content-Type` | Request / Response | `application/json` for all REST requests/responses and pre-stream errors; `text/event-stream; charset=utf-8` for `POST /v1/research/stream` 200 responses. |
| `Cache-Control` / `X-Accel-Buffering` | SSE Response | Always `Cache-Control: no-cache` and `X-Accel-Buffering: no` so reverse proxies flush tokens immediately. |

---

## 2. Structured Error Contract (Pre-Stream vs. Mid-Stream)

### 2.1 Pre-Stream HTTP 4xx / 5xx — Wrapped `ErrorEnvelope`

Every non-2xx HTTP response (including FastAPI validation failures, unconfigured LLM 503s, and 404/500 errors) returns `Content-Type: application/json`, header `X-Request-ID`, and a **wrapped** `ErrorEnvelope`:

```json
{
  "error": {
    "code": "LLM_PROVIDER_UNCONFIGURED",
    "message": "Cloud LLM provider is not configured. Set LLM_API_KEY (or explicit local LLM_BASE_URL for Ollama/LiteRT-LM) before calling /v1/research.",
    "retryable": false,
    "request_id": "req_4a9f0c1b2e3d4f5a"
  }
}
```

### 2.2 Mid-Stream SSE Failure — Flat `event: error`

If an upstream failure occurs **after** HTTP 200 SSE streaming has started on `POST /v1/research/stream`, the server emits a single terminal **flat** `SseErrorEvent` (`ErrorDetail`, NOT wrapped in `{"error": ...}`) and closes the stream without emitting `done`:

```text
event: error
data: {"code":"UPSTREAM_RATE_LIMIT","message":"Upstream LLM provider rate-limited this request.","retryable":true,"request_id":"req_4a9f0c1b2e3d4f5a"}

```

### 2.3 Canonical Error Codes (`ErrorCode` Closed Enum)

| HTTP Status | `code` | `retryable` | Meaning |
|---|---|---|---|
| `422` | `VALIDATION_ERROR` | `false` | Missing/invalid fields, blank `ResearchRequest.query`, unknown extra keys, `NaN`/bool coercion violations. |
| `503` | `LLM_PROVIDER_UNCONFIGURED` | `false` | **Zero-Faking Gate**: No LLM provider configured (`LLM_API_KEY` / explicit local `LLM_BASE_URL` unset). Returned pre-stream as JSON on **both** `/v1/research` and `/v1/research/stream` — never canned answers. |
| `401` / `403` / `502` | `AUTH_ERROR` | `false` | Invalid client `API_AUTH_TOKEN` or upstream LLM authentication failure (API keys are never echoed). |
| `429` | `RATE_LIMITED` | `true` | Client rate limit exceeded. |
| `429` | `UPSTREAM_RATE_LIMIT` | `true` | Upstream cloud LLM rate-limited the request. |
| `504` | `UPSTREAM_TIMEOUT` | `true` | Upstream cloud LLM exceeded timeout budget. |
| `502` | `UPSTREAM_ERROR` | `true` / `false` | Upstream LLM 4xx/5xx, HTTP 200 JSON error, or transport failure (configured `LLM_API_KEY`, `Bearer` credentials, and `sk-*` tokens are scrubbed from all pre-stream and mid-stream error messages). |
| `503` | `SERVICE_UNAVAILABLE` | `true` | Temporary backend unavailability. |
| `500` | `INTERNAL_ERROR` | `false` | Unexpected server error (stack traces and secrets are never exposed). |

---

## 3. REST Endpoints

### 3.1 `GET /v1/health`

Always returns HTTP `200`. Reports `"ok"` when an LLM provider is configured and `"degraded"` when unconfigured (while `/v1/models` and `/v1/route/explain` remain fully functional).

**Response (`HealthResponse`)**:
```json
{
  "status": "ok",
  "version": "1.0.0",
  "llm_provider": "openrouter",
  "llm_configured": true,
  "llm_model": "google/gemini-2.5-flash",
  "search_providers": ["wikipedia", "arxiv", "hn_algolia"],
  "router_model_id": "hybrid-router-multinomial-v1"
}
```
When `llm_configured` is `false`: `status` is `"degraded"` and `llm_model` is `null`.

---

### 3.2 `GET /v1/models`

Returns the canonical pricing and model catalog loaded directly from [`shared/router_model/pricing_v1.json`](../shared/router_model/pricing_v1.json). Both `llm_models` and `search_providers` are serialized as JSON arrays.

**Response (`ModelsResponse`)**:
```json
{
  "pricing_version": "2026-11-v1",
  "currency": "USD",
  "default_cloud_model": "google/gemini-2.5-flash",
  "llm_models": [
    {
      "model_id": "local/on-device",
      "provider": "local",
      "deployment": "local",
      "input_per_1m_usd": 0.0,
      "output_per_1m_usd": 0.0,
      "context_window_tokens": 4096,
      "notes": "On-device LiteRT-LM execution ($0.00 cloud API cost)"
    },
    {
      "model_id": "google/gemini-2.5-flash",
      "provider": "openrouter",
      "deployment": "cloud",
      "input_per_1m_usd": 0.15,
      "output_per_1m_usd": 0.60,
      "context_window_tokens": 1000000,
      "notes": "Default fast cloud research synthesis model"
    }
  ],
  "search_providers": [
    {
      "provider_id": "tavily_basic",
      "cost_per_query_usd": 0.008,
      "requires_api_key": true,
      "notes": "Tavily Search API basic depth (1 credit = $0.008)"
    },
    {
      "provider_id": "wikipedia",
      "cost_per_query_usd": 0.0,
      "requires_api_key": false,
      "notes": "MediaWiki Action API (free, keyless)"
    }
  ]
}
```

---

### 3.3 `POST /v1/route/explain`

Executes the shared `router_core.HybridRouterEngine` (identical artifacts and `< 5 ms` calibrated Multinomial LogReg + 7-level policy + checksum PII scanner as Kotlin `:router-core`) and returns the full routing explanation.

**Request (`RouteExplainRequest`)**:
- `query` (`string`, required, `maxLength: 32000`): Empty or blank strings are intentionally accepted and routed through Policy L1, returning HTTP `200` with `target: "REJECTED_INVALID_INPUT"`, `primary_reason: "INVALID_EMPTY_PROMPT"`, `ml_prediction: null`.
- `privacy_mode` (`"strict_local" | "redact_then_cloud" | "allow_cloud"`, default `"strict_local"`).
- `device_context` (`DeviceContext | null`, optional — defaults to a healthy Android device profile when omitted. When supplied, **all** Draft 2020-12 keys in `shared/schemas/device_context.schema.json` are required: `thermal.effective_status` is required and non-nullable, while `os_api_level`, `battery.temperature_c`, `thermal.headroom`, `memory.process_pss_mb`, `network.downstream_kbps`, and `local_engine.model_id` are required keys accepting explicit `null`).
- `enable_cascade` (`boolean`, default `true`).

**Privacy Non-Leak Guarantee**: Under `strict_local` and `redact_then_cloud`, `RouteExplainResponse` NEVER emits raw PII secrets or in-memory `redaction_map` values (`outbound_query` is `null` on non-cloud targets and `sanitized_query` when cloud-bound with redacted PII).

**Example Response (`RouteExplainResponse`)**:
```json
{
  "request_id": "req_8c1d2e3f4a5b6c7d",
  "target": "CLOUD",
  "primary_reason": "CLOUD_COMPLEX_RESEARCH",
  "reason_codes": ["CLOUD_COMPLEX_RESEARCH"],
  "warnings": [],
  "explanation": "Calibrated cloud probability 0.91 exceeds tau_high 0.62.",
  "policy_level_triggered": "L6_ML_DECISION",
  "privacy_mode": "strict_local",
  "cloud_allowed": true,
  "outbound_query": "Compare LiteRT-LM and llama.cpp latency on Android GPUs",
  "sanitized_query": "Compare LiteRT-LM and llama.cpp latency on Android GPUs",
  "estimated_input_tokens": 15,
  "effective_tau_low": 0.38,
  "effective_tau_high": 0.62,
  "effective_binary_tau": 0.50,
  "ml_prediction": { "...": "..." },
  "top_features": [ { "name": "d:comparative_research_cue_count", "feature_type": "dense", "value": 1.0, "cloud_contribution": 0.84, "direction": "CLOUD" } ],
  "pii_scan": { "has_pii": false, "has_high_risk": false, "has_medium_risk": false, "categories_detected": [], "spans": [], "redacted_prompt": "..." },
  "cost_estimate": { "local_estimated_cost_usd": 0.0, "cloud_estimated_cost_usd": 0.01635, "expected_cost_usd": 0.01635, "pricing_model_id": "google/gemini-2.5-flash" },
  "router_latency_ms": 0.82,
  "cascade_result": null
}
```

---

### 3.4 `POST /v1/research`

Runs the full async web-research agent (`planning` → concurrent `searching` → SSRF-safe `fetching` → grounded LLM `synthesizing` → code-safe citation verification & cost accounting) and returns the complete `ResearchResponse` JSON.

**Request (`ResearchRequest`)**:
| Field | Type | Default | Constraints |
|---|---|---|---|
| `query` | `string` | *(required)* | `1..32000` chars; whitespace-only rejected with HTTP `422` |
| `request_id` | `string \| null` | `null` | `maxLength: 128`, no control chars |
| `privacy_mode` | `PrivacyMode` | `"redact_then_cloud"` | `"strict_local" \| "redact_then_cloud" \| "allow_cloud"` |
| `pii_redacted` | `boolean` | `false` | Indicates client already ran on-device PII redaction |
| `redacted_categories` | `PiiCategory[]` | `[]` | Informational list of redacted PII categories |
| `max_sources` | `integer` | `5` | `1..10` |
| `search_depth` | `"basic" \| "advanced"` | `"basic"` | Maps Tavily to `tavily_basic` (\$0.008) vs `tavily_advanced` (\$0.016) |
| `enable_web_search` | `boolean` | `true` | Set `false` to skip search (`search_status: "skipped"`) |
| `device_context` | `DeviceContext \| null` | `null` | Optional telemetry context |
| `route_context` | `RouteContext \| null` | `null` | `{ route_source, p_cloud?, cascade_reason? }` |
| `model_override` | `string \| null` | `null` | Optional cloud model override (`maxLength: 128`) |

**Response (`ResearchResponse`)**:
```json
{
  "request_id": "android-req-42",
  "answer": "LiteRT-LM executes quantized models on Android GPUs [1], while hybrid routers escalate multi-step queries to the cloud [2].",
  "citations": [
    {
      "index": 1,
      "title": "Google AI Edge LiteRT-LM Guide",
      "url": "https://developer.android.com/ai/litert-lm",
      "snippet": "LiteRT-LM runs quantized LLMs directly on Android GPU and CPU backends.",
      "domain": "developer.android.com",
      "score": 0.92,
      "fetched": true
    }
  ],
  "sub_queries": ["LiteRT-LM vs cloud routing benchmarks"],
  "search_status": "ok",
  "provider": {
    "llm_provider": "openrouter",
    "llm_model": "google/gemini-2.5-flash",
    "search_providers": ["wikipedia", "arxiv"]
  },
  "usage": {
    "prompt_tokens": 620,
    "completion_tokens": 118,
    "total_tokens": 738,
    "search_queries_count": 2,
    "llm_cost_usd": 0.0001638,
    "search_cost_usd": 0.0,
    "total_cost_usd": 0.0001638,
    "usage_estimated": false
  },
  "timing": {
    "plan_ms": 0.41,
    "search_ms": 214.2,
    "fetch_ms": 388.7,
    "llm_ttft_ms": 295.1,
    "e2e_ttft_ms": 902.4,
    "total_ms": 1410.8
  },
  "citation_coverage_ratio": 1.0,
  "finish_reason": "stop"
}
```

**Degradation & Skip Semantics**:
- `search_status == "ok"`: At least one search provider succeeded.
- `search_status == "degraded"`: All configured search providers failed or circuit-opened. Returns HTTP `200` (never HTTP `500`), `citations: []`, `citation_coverage_ratio: 0.0`, and an explicit degraded-search note in `answer`.
- `search_status == "skipped"`: `enable_web_search` was `false`, OR stripping `[REDACTED_*]` placeholders left zero non-stopword search terms.

---

## 4. SSE Streaming Protocol (`POST /v1/research/stream`)

Accepts the exact same `ResearchRequest` JSON body as `POST /v1/research`.

### 4.1 Pre-Stream Gate
Validation (`422 VALIDATION_ERROR`), bearer auth (`401 AUTH_ERROR`), and LLM provider readiness (`503 LLM_PROVIDER_UNCONFIGURED`) are evaluated **before** opening the SSE response stream, returning standard `application/json` `ErrorEnvelope`.

### 4.2 Wire Frame Syntax & Event Lifecycle

Each frame uses single-line JSON terminated by `\n\n`:

```text
event: status
data: {"stage":"planning","detail":"Sanitizing query and planning research sub-queries.","elapsed_ms":0.21}

event: status
data: {"stage":"searching","detail":"Searching web across 1 sub-query.","elapsed_ms":1.04}

event: status
data: {"stage":"fetching","detail":"Fetching and extracting up to 5 candidate source pages.","elapsed_ms":212.5}

event: sources
data: {"sub_queries":["LiteRT-LM Android GPU"],"citations":[{"index":1,"title":"...","url":"https://...","snippet":"...","domain":"developer.android.com","score":0.92,"fetched":true}],"search_status":"ok","search_ms":210.8}

event: status
data: {"stage":"synthesizing","detail":"Synthesizing grounded answer with google/gemini-2.5-flash.","elapsed_ms":540.3}

event: delta
data: {"text":"LiteRT-LM ","token_index":0}

event: delta
data: {"text":"runs quantized models on Android GPUs [1].","token_index":1}

event: done
data: {"request_id":"req_...","answer":"LiteRT-LM runs quantized models on Android GPUs [1].","citations":[...],"sub_queries":[...],"search_status":"ok","provider":{...},"usage":{...},"timing":{...},"citation_coverage_ratio":1.0,"finish_reason":"stop"}

```

**State Machine**: `status(planning)` → `[status(searching) → [status(fetching)]]` → `sources` → `status(synthesizing)` → `delta*` → (`done` | `error`).

### 4.3 Mobile Client Integration Notes (Android & iOS)

1. **Client TTFT Measurement**: Record monotonic start (`SystemClock.elapsedRealtimeNanos()` on Android; `ContinuousClock` on Swift) before sending the request; mark **E2E TTFT** on the **first `event: delta` frame** (the server never emits empty-string `delta` frames).
2. **Progressive Rendering**: Render `event: status` stage chips and `event: sources` citation cards immediately while waiting for synthesis tokens.
3. **Final Reconciliation**: When `event: done` arrives, replace the streamed draft text buffer with `done.answer` (which has undergone code-safe citation verification stripping any hallucinated out-of-range `[n]` tags) and store `done.usage`, `done.timing`, and `done.citation_coverage_ratio`.
4. **Cancellation**: Closing the HTTP stream / cancelling the Coroutine or Swift `Task` cleanly cancels upstream streaming via ASGI `CancelledError`.
5. **Android OkHttp Tip**: Use `OkHttpClient` with `readTimeout(0, TimeUnit.SECONDS)` or `60s` + `okhttp-sse` / buffered `BufferedSource.readUtf8Line()` loop inside `callbackFlow` / `flow { ... }.flowOn(Dispatchers.IO)` so SSE frames flush line-by-line.

---

## 5. Security & Privacy Invariants

1. **PII Placeholder Hygiene (`planner.py` + `agent.py`)**:
   - Unless `privacy_mode == "allow_cloud"`, `ResearchAgent` runs idempotent `router_core.scan_pii()` as defense-in-depth on both incoming queries and any LLM-planned sub-queries.
   - `QueryPlanner` strips `[REDACTED_*]`, bare `REDACTED_*` / `REDACTED-*`, and arbitrary-length redaction markers **both before and after** planning via a linear compiled leak gate. Queries that collapse to placeholders/stopwords skip web search (`search_status: "skipped"`).
2. **SSRF-Hardened Fetcher & XML Bomb Defense (`fetcher.py` + `search/arxiv.py`)**:
   - Dual URL validation (`httpx.URL` + `urlsplit`) allowing explicit default ports (`:80` / `:443`) while rejecting non-`http(s)` schemes, out-of-range/differential ports, userinfo (`@`), backslashes, IPv6 zone IDs (`%`), reserved hostnames (`localhost`, `*.local`, `*.internal`, `metadata.google.internal`), and obfuscated IPv4 literals (`2130706433`, `0x7f000001`, `0177.0.0.1`, `127.1`).
   - Blocks RFC1918, loopback, CGNAT/Alibaba (`100.64.0.0/10`), link-local/cloud metadata (`169.254.0.0/16`, `fe80::/10`, `fd00:ec2::254`), multicast (`224.0.0.0/4`, `ff00::/8`), site-local (`fec0::/10`), and IPv4-in-IPv6 tunnels (`::/96`, `::ffff:0:0/96`, `::ffff:0:0:0/96`, `64:ff9b::/96`, `2002::/16`, `2001::/32`).
   - Zero-TOCTOU DNS-rebinding defense via canonical ASCII punycode IP-pinning in `SsrfSafeNetworkBackend` (for both ASCII and Unicode IDN hosts, `trust_env=False`, `max_keepalive_connections=0`), manual per-hop redirect re-validation (explicit `follow_redirects=False`, max 5 hops, canonical cycle check), `Content-Type` allowlist before body read, `Accept-Encoding: identity` + bounded `aiter_raw` / incremental `zlib.decompressobj` capped at `1_500_000` wire & decoded bytes (defeating gzip decompression bombs), and cumulative `6.0s` deadline. SSRF-blocked search hits are excluded from `citations[]`.
   - `ArxivSearchProvider` validates raw bytes with `xml.parsers.expat.ParserCreate()` forbidding all DTD, ENTITY, NOTATION, and external-entity declarations across UTF-8 and UTF-16LE/BE (BOM and BOM-less) before ElementTree parsing.
3. **Citation Grounding & Error Scrubbing (`citations.py` + `llm/openai_compat.py`)**:
   - Sequential 1-based `Citation.index` values are assigned before synthesis so `sources`, `delta`, and `done` never drift, and fetched page excerpts stay bound to each winning citation across IDN URL normalization.
   - Out-of-range `[n]` indices are stripped from prose (including before parentheticals like `[99] (note)` and consecutive `[99][100].`) while preserving fenced code blocks, inline code spans (without letting `` `arr[1]` `` inflate coverage), Markdown links `[1](url)`, and link reference definitions `[1]: url` byte-for-byte.
   - All pre-stream and mid-stream LLM errors scrub configured `LLM_API_KEY`, `Bearer` tokens, and `sk-*` keys before returning to clients.

---

## 6. Provider Configuration & `curl` Quickstart

### 6.1 Environment Variables (see `backend/.env.example`)

| Provider | `LLM_PROVIDER` | `LLM_BASE_URL` | `LLM_API_KEY` | Example `LLM_MODEL` |
|---|---|---|---|---|
| OpenRouter (default) | `openrouter` | *(default)* | Required | `google/gemini-2.5-flash` |
| OpenAI | `openai` | *(default)* | Required | `gpt-4o-mini` |
| Google Gemini | `gemini` | *(default)* | Required | `gemini-2.5-flash` |
| Local Ollama / `litert-lm serve` | `ollama` | `http://127.0.0.1:11434/v1` | Optional | `gemma3:4b` |

Search providers default to `SEARCH_PROVIDERS=auto` (enables Tavily & Brave when `TAVILY_API_KEY` / `BRAVE_API_KEY` are set, plus keyless `wikipedia`, `arxiv`, `hn_algolia`; opt-in `SEARCH_ENABLE_DUCKDUCKGO=true` for DuckDuckGo Lite).

### 6.2 Running Locally & via Docker

```bash
# Run locally from repository root
.venv/bin/uvicorn research_backend.main:app --host 0.0.0.0 --port 8000

# Build and run container from repository root
docker build -f backend/Dockerfile -t mobile-hybrid-ai-router-backend .
docker run --rm -p 8000:8000 --env-file backend/.env mobile-hybrid-ai-router-backend
```

### 6.3 `curl` Examples

```bash
# 1. Health check
curl -s http://127.0.0.1:8000/v1/health | jq .

# 2. Pricing & model catalog
curl -s http://127.0.0.1:8000/v1/models | jq .

# 3. Explain routing decision
curl -s -X POST http://127.0.0.1:8000/v1/route/explain \
  -H "Content-Type: application/json" \
  -d '{"query":"Compare LiteRT-LM vs llama.cpp latency on Android","privacy_mode":"strict_local"}' | jq .

# 4. Streaming cited web research (SSE over POST; -N disables curl buffering)
curl -N -X POST http://127.0.0.1:8000/v1/research/stream \
  -H "Content-Type: application/json" \
  -H "X-Request-ID: demo-stream-001" \
  -d '{"query":"What are the latest Android ADPF thermal throttling best practices?","max_sources":5}'
```
