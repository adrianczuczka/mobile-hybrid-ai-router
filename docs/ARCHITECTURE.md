# Architecture — Mobile Hybrid On-Device & Cloud AI Router

> **Design Goal**: Architect a platform-agnostic hybrid AI routing protocol, calibrated lightweight ML classifier, async cited web-research backend, and zero-leakage evaluation suite — paired with a deep, production-grade Android reference client powered by **Google AI Edge LiteRT-LM (`0.18.0`)**.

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
│  │ - Deepen in Cloud   │  │ - ActivityMgr/PSS    │  │ - ModelCatalog    │  │
│  │ - Citations & Sheet │  │ - Monotonic Nanos    │  │ - ModelManager    │  │
│  └──────────┬──────────┘  └──────────┬───────────┘  └─────────┬─────────┘  │
│             └────────────────────────┼────────────────────────┘            │
│                                      ▼                                     │
│             ┌─────────────────────────────────────────────────┐            │
│             │ :router-core (Pure Kotlin JVM — KMP-Ready,      │            │
│             │  ZERO android.* imports, <= 1e-6 Py parity)     │            │
│             │  PiiDetector/Redactor → MlRouterClassifier      │            │
│             │  → RoutingPolicyEngine → CascadeEvaluator       │            │
│             │  → CostLatencyEstimator                         │            │
│             └──────────┬─────────────────────────┬────────────┘            │
└────────────────────────┼─────────────────────────┼─────────────────────────┘
                         │ LOCAL / CASCADED        │ CLOUD (HTTPS JSON / SSE)
                         ▼                         ▼
             On-Device LiteRT-LM       ┌────────────────────────────────────┐
             (.litertlm in filesDir)   │ FastAPI Research Backend (backend/)│
                                       │ POST /v1/research & /research/stream│
                                       │ POST /v1/route/explain             │
                                       │ GET  /v1/health & /v1/models       │
                                       │  Planner → Composite Async Search  │
                                       │  → SSRF/DNS-Pinned Fetcher → SSE   │
                                       │  → Citation Verifier & Accounting  │
                                       └────────────────────────────────────┘
                                                   ▲
                         ┌─────────────────────────┴────────────────────────┐
                         │ Single Source of Truth (shared/) + Evals (evals/)│
                         │ - shared/router_model/router_model_v1.json       │
                         │ - shared/router_model/{pii_rules,policy,pricing} │
                         │ - shared/conformance/golden_routing_cases.json   │
                         │ - router_core/ (Python mirror, 0 runtime deps)   │
                         │ - evals/ (680 train/val, 150 held-out, Pareto)   │
                         └──────────────────────────────────────────────────┘
```

---

## 2. Core Architectural Decisions & Trade-Offs

### 2.1 Single-Source-of-Truth Portable ML Router (`shared/router_model/router_model_v1.json`)
- **Model choice**: Temperature-calibrated 4-class Multinomial Logistic Regression (`LOCAL_TRANSFORM`, `LOCAL_SIMPLE_QA`, `CLOUD_FRESHNESS`, `CLOUD_COMPLEX_RESEARCH`) over 3,500 explicit word (1–2g) + char (3–4g) TF-IDF features plus 18 standardized structural/linguistic features.
- **Why not a neural network or LLM router?**: An ablation (`evals/results/training_report.json`) showed a 1-hidden-layer `MLP(32)` used **8.01× more parameters** (`112,740` vs `14,076`) and scored *lower* on validation (`0.8961` vs `0.9412` Macro-F1). A linear model compiles down to sparse `float64` dot products, requires zero ML runtime dependencies for routing, executes in **< 1 ms on Kotlin JVM** and **< 2.5 ms in pure Python**, and exposes exact per-feature additive contributions for the Android "Why?" rationale card.
- **Cross-language IEEE-754 parity**: Both `router_core/` (Python) and `android/router-core/` (pure Kotlin JVM, KMP-ready) load the identical SHA-256-verified JSON model and accumulate sparse dot products in ascending feature-index order. Verified across **90 golden vectors** (`max |Δp| = 6.78e-21`) and all **150 held-out benchmark prompts** (`max |Δp| = 1.39e-17`).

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
7. **L7 Post-Local Cascade Gate (`CascadeEvaluator`)**: Inspects local output for refusal/knowledge-cutoff cues, 4-gram repetition loops, degenerate shortness, or low optional token logprob to auto-escalate once (max 1 hop) when cloud is permitted by L2 & L3.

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

---

## 3. Related Documentation

- [Android-to-AI Systems Learning Guide](./LEARNING_GUIDE.md)
- [Platform-Agnostic `/v1` REST & SSE API Contract](./API_CONTRACT.md)
- [Physical Android On-Device Verification Guide](./ON_DEVICE_VERIFICATION.md)
- [150-Prompt Comparative Benchmark Summary](../evals/results/router_eval_summary.md)
