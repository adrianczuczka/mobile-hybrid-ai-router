# Architecture — Mobile Hybrid On-Device & Cloud AI Router

> **Design Goal**: Architect a platform-agnostic hybrid AI routing protocol, calibrated lightweight ML classifier, async cited web-research backend, and zero-leakage evaluation suite — paired with a deep, production-grade Android reference client powered by **Google AI Edge LiteRT-LM (`0.18.0`)**.
>
> **New to ML terms or want the Apple/Google/OpenAI routing comparison?** Start with the plain-English **[Android-to-AI Systems Learning Guide](./LEARNING_GUIDE.md)** and the **[Hybrid Routing Deep-Think Guide](./ROUTING_DEEP_THINK.md)**.

---

## 1. End-to-End System Topology

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                     Android Reference Client (android/)                     │
│  ┌─────────────────────┐  ┌──────────────────────┐  ┌───────────────────┐  │
│  │ :app (Compose UI)   │  │ :telemetry (Android) │  │ :ondevice-llm     │  │
│  │ - Minimal Chat UI   │  │ - BatteryManager     │  │ - LocalLlmEngine  │  │
│  │ - Routing Badge+Why │  │ - PowerManager ADPF  │  │ - LiteRtLmEngine  │  │
│  │ - Telemetry HUD     │  │ - ConnectivityMgr    │  │   (0.18.0 GPU/CPU)│  │
│  │ - Deepen in Cloud   │  │ - ActivityMgr/PSS    │  │ - LiteRtEmbedding │  │
│  │ - Citations & Sheet │  │ - Monotonic Nanos    │  │   Provider (v2)   │  │
│  └──────────┬──────────┘  └──────────┬───────────┘  └─────────┬─────────┘  │
│             └────────────────────────┼────────────────────────┘            │
│                                      ▼                                     │
│             ┌─────────────────────────────────────────────────┐            │
│             │ :router-core (Pure Kotlin JVM — KMP-Ready,      │            │
│             │  ZERO android.* imports, <= 1e-6 Py parity)     │            │
│             │  PiiDetector/Redactor → RouterClassifier        │            │
│             │  → RoutingPolicyEngine (v1) /                   │            │
│             │    ExpectedUtilityRouter + CloudExecMode (v2)   │            │
│             │  → CascadeEvaluator / StreamingCascadeMonitor   │            │
│             │  (Post-decision telemetry: CostLatencyEstimator)│            │
│             └──────────┬─────────────────────────┬────────────┘            │
└────────────────────────┼─────────────────────────┼─────────────────────────┘
                         │ LOCAL / CASCADED        │ CLOUD (HTTPS JSON / SSE)
                         ▼                         ▼
             On-Device LiteRT-LM       ┌────────────────────────────────────┐
             (.litertlm in filesDir)   │ FastAPI Research Backend (backend/)│
                                       │ POST /v1/research & /research/stream│
                                       │ POST /v1/route/explain             │
                                       │ GET  /v1/health & /v1/models       │
                                       │  Planner → Async Search (optional) │
                                       │  → SSRF/DNS-Pinned Fetcher → SSE   │
                                       │  → Citation Verifier & Accounting  │
                                       └────────────────────────────────────┘
                                                   ▲
                         ┌─────────────────────────┴────────────────────────┐
                         │ Single Source of Truth (shared/) + Evals (evals/)│
                         │ - shared/router_model/router_model_v1.json       │
                         │ - shared/router_model/{pii_rules,policy,pricing} │
                         │ - shared/conformance/golden_{routing,v2}.json    │
                         │ - router_core/ (Python mirror, 0 runtime deps)   │
                         │ - evals/ (680 train/val, 150 held-out, 60 OOD)   │
                         └──────────────────────────────────────────────────┘
```

---

## 2. Core Architectural Decisions & Trade-Offs

### 2.1 Single-Source-of-Truth Portable ML Router (`shared/router_model/router_model_v1.json`)
- **Model choice**: Temperature-calibrated 4-class Multinomial Logistic Regression (`LOCAL_TRANSFORM`, `LOCAL_SIMPLE_QA`, `CLOUD_FRESHNESS`, `CLOUD_COMPLEX_RESEARCH`) over 3,500 explicit word (1–2g) + char (3–4g) TF-IDF features plus 18 standardized structural/linguistic features.
- **Why not a neural network or LLM router?**: An ablation (`evals/results/training_report.json`) showed a 1-hidden-layer `MLP(32)` used **8.01× more parameters** (`112,740` vs `14,076`) and scored *lower* on validation (`0.8961` vs `0.9412` Macro-F1). A linear model compiles down to sparse `float64` dot products, requires zero ML runtime dependencies for routing, executes in **< 1 ms on Kotlin JVM** and **< 2.5 ms in pure Python**, and exposes exact per-feature additive contributions for the Android "Why?" rationale card. (For an honest OOD stress ablation diagnosing where TF-IDF + unclipped dense features break and how v2 addresses them, see [`./ROUTING_DEEP_THINK.md`](./ROUTING_DEEP_THINK.md).)
- **Cross-language IEEE-754 parity**: Both `router_core/` (Python) and `android/router-core/` (pure Kotlin JVM, KMP-ready) load the identical SHA-256-verified JSON model and accumulate sparse dot products in ascending feature-index order. Verified across **90 v1 golden vectors** (`max |Δp| = 6.78e-21`), **150 held-out benchmark prompts** (`max |Δp| = 1.39e-17`), and **51 v2 golden vectors** (`0.0` float delta).

### 2.2 Strict 7-Level Deterministic Policy Precedence
In production mobile AI systems, ML predictions operate inside deterministic safety, privacy, and hardware guardrails evaluated top-to-bottom:

1. **L1 Input Validation**: Reject blank/empty prompts (`INVALID_EMPTY_PROMPT`).
2. **L2 Privacy Guard (`PiiDetector` + `PrivacyMode`)**:
   - Checksum-validated on-device scanning across 10 categories (Email, Phone, SSA-validated SSN, Luhn Credit Cards, 79-country ISO 7064 Mod-97-10 IBAN, Mod-10 ABA Routing, API Keys/JWT/PEM, IPv4/IPv6, labeled DOB/Address) using linear `O(K log K)` overlap resolution and JVM `-Xss256k` stack-safe regexes.
   - `strict_local` (default): Hard-pins high-risk PII to `LOCAL` (or `BLOCKED_PRIVACY_NO_LOCAL` when no local model is loaded) — zero cloud leaks.
   - `redact_then_cloud`: Replaces raw spans with deterministic `[REDACTED_<TYPE>_<N>]` placeholders before cloud dispatch (redaction map stays strictly in-memory on device; cloud query planner strips placeholders before web search).
   - `allow_cloud`: Opt-in with explicit UI warning.
3. **L3 Connectivity Guard**: Checks **both** `NET_CAPABILITY_INTERNET` and `NET_CAPABILITY_VALIDATED` to catch hotel/airport captive portals; offline forces `LOCAL` (or `UNAVAILABLE_OFFLINE_NO_LOCAL`); poor cellular (`<= 250 kbps`) biases borderline queries local (`+0.15` threshold shift).
4. **L4 Device Health / Resource Offload**: Offloads to cloud when local engine is unloaded, RAM is low (`< 512 MB` or `lowMemory`), thermal headroom hits `SEVERE` (or `MODERATE` with `p_cloud >= 0.25`), or battery is critically low / power-save active on non-trivial prompts.
5. **L5 Context Window Guard**: Offloads prompts exceeding `max_local_input_tokens` (`768`).
6. **L6 Calibrated ML Decision & Tri-Zone Cascade Band**: `p_cloud <= 0.38` → `LOCAL`, `p_cloud >= 0.62` → `CLOUD`, `0.38 < p_cloud < 0.62` → `LOCAL_THEN_CASCADE`.
7. **L7 Post-Local Cascade Gate (`CascadeEvaluator`)**: Inspects completed local output for refusal/knowledge-cutoff cues, 4-gram repetition loops, or degenerate shortness to auto-escalate once (max 1 hop) when cloud is permitted by L2 & L3. *(Note: in v1, the optional `low_mean_logprob` weight is `0.45 < 0.50` so it contributes only alongside another signal, and `litertlm-android:0.18.0` does not emit token logprobs; v2 `StreamingCascadeMonitor` upgrades this to real-time mid-stream early abort plus a non-inert `+0.55` logprob hook fused with ex-ante `p_cloud`.)*
- **Post-Decision Cost Telemetry (`CostLatencyEstimator`)**: Runs *after* v1 L1–L6 policy routing purely to attach transparent estimated USD cost telemetry to `RouteDecision`; pre-decision cost/latency/device trade-off optimization lives in v2's opt-in `ExpectedUtilityRouter`.

### 2.3 Android Runtime & Telemetry Engineering (`android/`)
- **Google AI Edge LiteRT-LM (`0.18.0`) behind `LocalLlmEngine`**: Replaces deprecated MediaPipe `tasks-genai`. Uses `MessageCallback` on a dedicated single-thread native executor with lock-ordered state transitions (`cancelProcess() → settle → conversation.close() → engine.close()`), automatic `Backend.GPU() → Backend.CPU()` fallback, and external `filesDir/models/` `.litertlm` lifecycle management (zero weights in APK `assets/`).
- **Manual `AppContainer` DI**: Zero Hilt/KAPT/KSP overhead while preserving clean interface seams for testing and future `llama.cpp` JNI or ML Kit Gemini Nano plugins.
- **Verified Android Telemetry Gotchas**:
  - `PowerManager.getThermalHeadroom(10)` throttled/cached `>= 10s` monotonic interval, guarding `NaN`/`0f` and IEEE-754 `0.95f` Float widening.
  - `ActivityManager.MemoryInfo` + `Debug.MemoryInfo.totalPss` instead of deprecated `TRIM_MEMORY_RUNNING_*`.
  - Monotonic `SystemClock.elapsedRealtimeNanos()` for router latency, TTFT, total latency, and decode tok/s.
- **Unidirectional Compose State Machine (`RouterViewModel`)**: Single `queryStateLock` + self-pruning `pendingCleanupJobs` set guarantees rapid user Send → Cancel → Send sequences wait for every pending native `cancelActiveGeneration()` call before starting the next local inference session.

### 2.4 Platform-Agnostic FastAPI Web-Research Agent (`backend/`)
- **SSE over `POST /v1/research/stream`**: Typed frames (`status → sources → delta* → done | error`) preserve clean pre-stream HTTP error codes (`503 LLM_PROVIDER_UNCONFIGURED` when keys are unset — zero canned demo fakes) while allowing exact mobile TTFT measurement on the first `delta`.
- **Defense-in-Depth Web Agent Security**:
  - **SSRF + DNS Rebinding Protection (`fetcher.py`)**: Resolves DNS up front, blocks private RFC 1918, loopback, link-local/cloud metadata (`169.254.169.254`, `fe80::/10`), non-HTTP(S) schemes, re-validates every redirect hop, and pins the resolved IP at the socket layer.
  - **Bounded Incremental Decompression (`http_bounds.py`)**: Prevents `gzip, gzip` decompression bombs and unbounded responses across the page fetcher, all 6 search adapters, and the LLM client.
  - **CommonMark-Safe Citation Verification (`citations.py`)**: Strips hallucinated out-of-range `[n]` citations without corrupting code blocks (`arr[1]`) or Markdown links (`[1](url)`).
  - **Transparent Total Cost Accounting (`accounting.py`)**: Tracks both LLM token USD and web-search API USD (`shared/router_model/pricing_v1.json`) on every request.

### 2.5 Additive v2 Routing Optimizations (`F23`–`F26`, Zero Breaking Changes)
All v2 capabilities are strictly additive/opt-in — preserving v1 `RouteDecision` (exact 21 wire keys), closed v1 JSON schemas, `router_model_v1.json`, and all 90 v1 golden vectors:
- **Expected-Utility Bayes Router (`F23`, `utility.py` ↔ `ExpectedUtilityRouter.kt`)**: Replaces rigid L4 step-cliffs and binary `0.50` cutoffs with Law-of-Total-Expectation 3-action utility (`LOCAL`, `LOCAL_THEN_CASCADE`, `CLOUD`) incorporating smooth continuous ADPF thermal headroom, battery/temperature/charging/power-save, metered cellular kbps, and GPU/NPU vs. CPU penalties (`+36.2 µs` mean Python overhead; presets `BUDGET_SAVER`, `BALANCED`, `QUALITY_FIRST`).
- **3-Tier Cloud Execution Mode (`F24`, `recommend_cloud_execution_mode` + `HybridQueryOrchestrator.kt`)**: Routes local-intent prompts offloaded due to device/context constraints to **`CLOUD_DIRECT_LLM`** (`enable_web_search = false` → backend `SearchStatus.SKIPPED`), saving up to **`99.4%`** on offloaded query cost and **`888 ms`** avg TTFT while retaining **`CLOUD_WEB_RESEARCH`** for freshness, complex research, cascades, and explicit *"Deepen in Cloud"*.
- **Streaming Early-Abort Prefix Cascade (`F25`, `streaming_cascade.py` ↔ `StreamingCascadeMonitor.kt`)**: Inspects streamed local chunks (`9.96 µs/chunk` P50) and invokes `LiteRtLmEngine.cancelActiveGeneration()` mid-stream on early refusals, 4-gram loops, degenerate prefixes, stalls, or optional logprob + ex-ante `p_cloud` fusion — saving **`80.6%–86.9%`** wasted local latency with strict user-cancel precedence.
- **Pluggable Semantic Encoder Seam (`F26`, `semantic_interfaces.py` ↔ `SemanticRouterInterfaces.kt` + `LiteRtEmbeddingProvider.kt`)**: Defines `RouterClassifier`, `SemanticEmbeddingProvider`, and `EmbeddingLinearRouterClassifier` (MediaPipe-style `.head` + canary cosine `>= 0.95` check) alongside a zero-bloat Android `LiteRtEmbeddingProvider` wrapping `com.google.ai.edge.litertlm.EmbeddingEngine` already bundled in `litertlm-android:0.18.0`.
- **v3 Payload-Aware Norm-Balanced Router Brain (`payload_splitter.py`/`v3_classifier.py` ↔ `PayloadSplitter.kt`/`PayloadAwareRouterClassifier.kt`)**: Separates user instructions from pasted code/quotes/multi-line payloads in linear time and clips/norm-balances 15 instruction-aware dense clues (`shared/router_model/router_model_v2_balanced.json`), lifting zero-keyword OOD accuracy from `63.3% → 86.7%` and running `~35%` faster (`0.749 ms` Python P50), paired with `train_embedding_head.py` for offline `.head` calibration over real `EmbeddingGemma`/`Model2Vec` exports (42 cross-language parity vectors).
- **v3 Multi-Turn KV-Cache-Aware & Speculative Session Router (`session_router.py` ↔ `SessionCacheRouter.kt`)**: Composes over `ExpectedUtilityRouter` to model 300s prompt-cache TTLs, cache read/write economics, mode/model invalidation, contextual follow-up continuity (`100%` follow-up continuity, `0` bad Cloud→Local bounces, `54.6%–71.0%` input cost savings on cached turns), and Apple-style `PrewarmHint` recommendations while never overriding `strict_local` PII or offline gates (54 cross-language parity vectors).
- **9-Strategy Research Arena & Live Android 8-Strategy Switcher (`strategy_arena.py` + `RoutingStrategy.kt`)**: Evaluates 9 distinct hybrid-inference paradigms head-to-head across Held-Out (150), Zero-Keyword OOD (60), Multi-Turn (75 turns), and 5 degraded mobile profiles, and exposes 8 live strategies inside the Android Compose UI (`SyncV3BalancedModelAssetsTask` syncs `assets/router_model_v3/router_model_v2_balanced.json` independently of v1's 4-file `SyncRouterModelAssetsTask`, while `TelemetryExporter` tags `routing_strategy` for `by_strategy` analysis in `android_import.py`).
- **v4 Hardened Cross-Platform Sub-Query Co-Generation Firewall (`cogen_split.py` ↔ `SubQueryCoGenPlanner.kt` + Android `CO_GEN_SPLIT`)**: Breaks the whole-query Privacy+Freshness impossibility wall with a 5-stage fail-closed pipeline (Stage-1 structured PII + quasi-identifier detection across currency amounts, internal IDs, private names/possessives, HIPAA/NDA markers; Stage-2 prompt-injection firewall & quoted/fenced control guard; Stage-3 `0..2` dual-fact extraction; Stage-4 3-layer zero-leak outbound audit; Stage-5 deterministic local synthesis prompt builder & grounding verifier — `54/54` Python↔Kotlin golden vectors with `0.0` float delta and linear-time `-Xss256k` stack safety). Wired live as the 8th Android strategy (`RoutingStrategy.CO_GEN_SPLIT`, `"cogen_privacy_split"`): fetches only verified-clean public sub-queries over cloud SSE with stateless wire hygiene (independent random `ephemeral_<12 hex>` `request_id` / `X-Request-ID`, `device_context = null`, `route_context = null`, constant `privacy_mode = redact_then_cloud`), synthesizes the final response privately on-device via `LocalLlmEngine`, fails closed to `BLOCKED_PRIVACY_NO_LOCAL` when no local model is loaded, and displays an auditable Privacy Split Card in `TurnCard.kt`.
- **Android Parallel Speculative KV-Cache Prefill (`PrefilledLocalSession` + `LiteRtLmEngine` `prefillPrefaceOnInit = true`)**: Extends `LocalLlmEngine` with an additive single-use `PrefilledLocalSession` backed by `litertlm-android:0.18.0`'s native `ConversationConfig(initialMessages = ..., prefillPrefaceOnInit = true)`. During `Co-Gen Split`, `HybridQueryOrchestrator` concurrently prefills private context into the on-device KV-cache while cloud sub-query lookup(s) run over OkHttp — guarded by prompt length (`>= 32` tokens), thermal headroom (`< MODERATE`), battery (`>= 20%` or charging, no Power Save), and free RAM checks, with `NonCancellable` native teardown on cancellation or Cloud 503 fallback.

---

## 3. Related Documentation

- [Wave 6 Real `Qwen3-0.6B-Q4_K_M` Empirical Co-Gen Synthesis & Capability Routing Audit](../research_lab/results/real_slm_audit_report.md)
- [Official WildChat PUPA Stress Test & `< 1 ms` Open-Vocab Privacy Gate Report](../research_lab/results/pupa_external_report.md)
- [Dual-View Blinded Neuro-Symbolic Co-Generation Report](../research_lab/results/dual_view_cogen_report.md)
- [Adversarial Sub-Query Co-Generation Frontier Report](../research_lab/results/cogen_frontier_report.md)
- [Mobile System-One Research Lab & Discovery Report](../research_lab/results/discovery_report.md)
- [9-Strategy Hybrid AI Research Arena Report](../evals/results/strategy_arena_report.md)
- [Android-to-AI Systems Learning Guide](./LEARNING_GUIDE.md)
- [Hybrid Routing Deep-Think Guide (Apple, Google, OpenAI, Anthropic & v2)](./ROUTING_DEEP_THINK.md)
- [Platform-Agnostic `/v1` REST & SSE API Contract](./API_CONTRACT.md)
- [Physical Android On-Device Verification Guide](./ON_DEVICE_VERIFICATION.md)
- [150-Prompt v1 Comparative Benchmark Summary](../evals/results/router_eval_summary.md)
- [v2 Optimization & Zero-Keyword OOD Stress Evaluation Report](../evals/results/v2_optimization_report.md)
- [v3 OOD Router Brain Evaluation Report](../evals/results/v3_ood_brain_report.md)
- [v3 Multi-Turn KV-Cache Session Router Evaluation Report](../evals/results/v3_session_cache_report.md)
