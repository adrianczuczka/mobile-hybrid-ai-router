# Deep Think: How to Decide Between On-Device & Cloud AI (`mobile-hybrid-ai-router` v2)

> **TL;DR (Zero Jargon)**: Deciding whether an AI question should run locally on a phone or in the cloud is a real-time triage problem, not a "let the small model guess" problem. Across Apple, Google, OpenAI, Anthropic, and recent ML research (2024–2026), winning systems put a tiny, ultra-fast decision layer in front of the local LLM—combining hard privacy/offline/thermal rules, a calibrated pre-router, a cost-quality-device trade-off formula, a 3-tier execution path (`Local`, `Cloud Direct LLM`, or `Cloud Web Research`), and mid-stream early abort when the local model starts struggling. This document explains *why* each layer exists in plain English, compares what top labs actually ship, shows our honest `[MEASURED]` and `[MODELED FROM PROFILE]` v2 benchmarks (including where TF-IDF breaks on zero-keyword prompts), and maps every idea straight to real files in this repository.

---

## Start Here: The Hospital Triage Analogy

If you have never studied machine learning before, picture how a great **hospital emergency room** works:

1. **The Triage Nurse at the Front Desk (`< 1 ms` Pre-Router + Policy Rules)**: Before waking up a surgeon or running expensive lab scans, a sharp nurse checks vital signs and asks a quick question. If it is a scraped knee (summarizing a note), send them straight to the local treatment room. If it is chest pain (live financial data or multi-step research), escalate immediately.
2. **Hard Safety Locks (L1–L3 & Hardware Ceilings)**: If the ambulance road is washed out (offline / hotel captive portal) or the patient's records legally cannot leave the building (PII under `strict_local`), no cost formula can override that rule.
3. **The Local Treatment Room (On-Device `LiteRT-LM` Model)**: Free, private, instant first response (`~235 ms` median modeled TTFT)—great for rewrites, classification, and timeless facts, limited when you need today's news or deep specialist reasoning.
4. **Two Specialist Tiers, Not One (`CLOUD_DIRECT_LLM` vs. `CLOUD_WEB_RESEARCH`)**: If the phone is overheating (`SEVERE` thermal) while summarizing a short paragraph, you only need a cloud doctor (`enable_web_search = false`, `~$0.0001/query`)—not a full team of research librarians running live web searches (`~$0.0163/query`, **>99% savings** on offloaded local queries!).
5. **The Nurse Peeking Through the Curtain (`StreamingCascadeMonitor`)**: On borderline cases where we try local first, we don't wait 10 seconds for a struggling local model to finish rambling *"As an AI language model, I don't have access to live..."*—we **cancel it mid-stream** at chunk #5 and hand off to the cloud immediately.

---

## 1. How Apple, Google, OpenAI, Anthropic & Top Research Decide Local vs. Cloud (2024–2026 Verified Landscape)

> **Source Honesty Note**: Every vendor claim below separates **publicly verified facts** (from official engineering blogs, developer docs, system cards, and published papers) from **proprietary / undisclosed internals**. Recent 2026 arXiv papers are explicitly marked as preprints.

### 1.1 Apple — Apple Intelligence, Private Cloud Compute (PCC) & AFM 1–3
- **Publicly Verified Facts**:
  - **Multi-tier quantized models + Dynamic LoRA adapters**: Apple's on-device Foundation Model (`AFM-on-device`, ~3B parameters, [Apple ML Research 2024](https://machinelearning.apple.com/research/introducing-apple-foundation-models), [arXiv:2407.21075](https://arxiv.org/abs/2407.21075), [arXiv:2507.13575](https://arxiv.org/html/2507.13575v3)) uses mixed 2-bit/4-bit palettization (~3.5–3.7 bits/weight) achieving `~0.6 ms/prompt token` prefill and `~30 tok/s` decode on iPhone 15 Pro, specializing per feature by hot-swapping tiny **rank-16 LoRA adapters** (`~10s of MB`) on top of one shared base model in RAM. At WWDC June 2026 ([AFM 3](https://machinelearning.apple.com/research/introducing-third-generation-of-apple-foundation-models)), Apple expanded to **5 models**: on-device `AFM 3 Core` & sparse multimodal `AFM 3 Core Advanced`, plus Private Cloud Compute (`PCC`) tiers **`AFM 3 Cloud`** (workhorse), `ADM 3 Cloud` (image), and **`AFM 3 Cloud Pro`** (complex reasoning / agentic tool use).
  - **On-device OS orchestrator (`modelmanagerd`)**: Apple's [PCC Security Guide](https://security.apple.com/documentation/private-cloud-compute/requestflow) documents that the local `modelmanagerd` daemon handles on-device vs. server routing, **speculative prewarming** of local models and attested PCC connections based on user activity, and local-only `Session UUID` tracking. Outbound PCC traffic goes through third-party OHTTP relays to stateless, cryptographically attested servers; third-party ChatGPT handoff requires explicit user opt-in.
  - **Hard local context cap & independent audit**: Apple's Swift Foundation Models framework ([Managing the Context Window](https://developer.apple.com/documentation/foundationmodels/managing-the-context-window)) enforces a strict **`4,096`-token** shared prompt+output window on-device. An independent May 2026 security audit (**arXiv preprint** [arXiv:2605.24239](https://arxiv.org/html/2605.24239v1)) reverse-engineered `modelmanagerd` and confirmed routing occurs silently with no user-facing "local-only" switch, occasionally escalating simple tasks like email summarization to PCC.
- **Proprietary / Undisclosed**: Apple has never published the exact internal classifier, scoring features, latency budget, or numerical thresholds inside `modelmanagerd`.

### 1.2 Google — Android AICore, Firebase AI Logic Hybrid, EmbeddingGemma & MediaPipe Decision Maker
- **Publicly Verified Facts**:
  - **Android AICore + Gemini Nano**: [Android Developers — Gemini Nano & AICore](https://developer.android.com/ai/gemini-nano) runs a single OS-shared quantized model (Gemini Nano 2/3/4) inside Android's Private Compute Core (no direct internet, stateless isolation), but enforces foreground-only execution, a `4,000`-token window (`<= 256` recommended output tokens), and strict burst/battery quotas (`ErrorCode.BUSY`, `ErrorCode.PER_APP_BATTERY_USE_QUOTA_EXCEEDED`).
  - **Firebase AI Logic Hybrid Inference**: ([Get Started](https://firebase.google.com/docs/ai-logic/hybrid/android/get-started), [Configuration Options](https://firebase.google.com/docs/ai-logic/hybrid/android/configuration-options)) provides 4 static modes (`PREFER_ON_DEVICE`, `ONLY_ON_DEVICE`, `PREFER_IN_CLOUD`, `ONLY_IN_CLOUD`) plus `warmUp()` and `response.inferenceSource`. Crucially, Firebase Hybrid checks only **model availability, modality/4K-token support, and offline status (`PREFER_IN_CLOUD`)**. It explicitly does **NOT** route by query complexity, live freshness/web search (embedded URLs are ignored locally; tools/Search require `ONLY_IN_CLOUD`), multi-turn role preservation, battery/thermal/RAM telemetry, PII redaction, or post-local cascading. Google's own [Android Hybrid Inference Guide](https://developer.android.com/ai/hybrid) explicitly instructs teams to build **custom routing** over network latency, device health, and query complexity (citing Gboard and Kakao Mobility).
  - **MediaPipe Decision Maker (2026) & EmbeddingGemma 1/2**: Google AI Edge's [MediaPipe Decision Maker](https://developers.google.com/edge/mediapipe/solutions/decision/decision_maker) is a dedicated **zero-decoding, single-forward-pass** on-device router/classifier that fits tiny calibrated linear heads (`.head` binaries with temperature, threshold, and a **canary cosine `>= 0.95` compatibility check**) on top of [EmbeddingGemma 1](https://developers.googleblog.com/en/introducing-embeddinggemma/) (`308M`, `<200 MB` RAM, `<15 ms` EdgeTPU, `arXiv:2509.20354`), [EmbeddingGemma 2](https://developers.googleblog.com/google-ai-edge-with-embeddinggemma-2/) (`270M` text at `~191 MB` RAM / `740M` multimodal), or Gemma 4 hidden activations. Even better for our repo: inspecting `com.google.ai.edge.litertlm:litertlm-android:0.18.0` via `javap` revealed that Google **already bundles `com.google.ai.edge.litertlm.EmbeddingEngine`** inside the exact AAR our Android client links—meaning our v2 `LiteRtEmbeddingProvider` seam adds **0 bytes of APK bloat**!
- **Proprietary / Undisclosed**: Internal routing thresholds used inside first-party Google apps (Gboard, Gemini Assistant) are undisclosed.

### 1.3 OpenAI, Anthropic & Mobile Edge SDKs
- **OpenAI — GPT-5 Auto Real-Time Router**: The [GPT-5 System Card](https://openai.com/index/gpt-5-system-card/) (Aug 2025) describes GPT-5 as a unified system combining a fast everyday model, `GPT-5 thinking` (deep reasoning), compact `mini` quota fallback, and a **real-time router** continuously trained on real production feedback: **explicit user model switches, response preference rates, and measured correctness** (cutting output tokens by ~50–80% vs. always invoking thinking). *Undisclosed*: router architecture, exact features, and latency.
- **Anthropic — Tiering, Adaptive Thinking & Prompt-Caching Economics**: Anthropic's [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) formalizes **Routing** as a core pattern (start with a simple, well-evaluated classifier before complex agent loops). Late-2026 [Claude 5.5 pricing & docs](https://platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5) illustrate two massive systems insights:
  1. **40×–80× Tier Cost Spread** (`Haiku 5.5` `$0.10/$0.50` → `Sonnet 5.5` `$2/$10` → `Opus 5.5` `$4/$20` per MTok) plus single-model **Adaptive Thinking** (`effort` parameter) cutting typical Opus 5.5 cost ~40%.
  2. **Prompt Caching (`0.025×–0.05×` cache reads)** ([Prompt Caching Docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)): switching cloud models *mid-conversation* **invalidates the server-side KV prompt cache**, forcing you to pay full input/cache-write pricing again—an essential constraint for multi-turn session routing! *Undisclosed*: whether Claude consumer apps run automatic cross-tier switching beyond adaptive thinking.
- **Mobile Edge SDKs & Runtimes**:
  - **Cactus** ([docs](https://docs.cactuscompute.com/)) and **RunAnywhere** ([blog](https://runanywhere.ai/blog/runanywhere-on-device-ai-platform-sdk-y-combinator-2026)) pair C++ mobile LLM runtimes with runtime confidence/thermal/RAM handoff flags (`needsCloudHandoff`), though neither ships a custom cited web-research agent or zero-leakage routing benchmark.
  - **Meta ExecuTorch** ([blog](https://engineering.fb.com/2025/07/28/android/executorch-on-device-ml-meta-family-of-apps/)) is a production edge inference runtime deployed across Meta's apps, not a turnkey hybrid query router.

### 1.4 Google Research & Peer-Reviewed Academic SOTA
1. **Unified Cascade Routing — Dekoninck, Baader & Vechev (ICML 2025, [arXiv:2410.10347](https://arxiv.org/abs/2410.10347))**: Proves mathematically and empirically (`+1–8%` on RouterBench, `+14%` on SWE-Bench, `>10%` over threshold cascades) that **combining upfront *ex-ante* routing with *post-hoc* cascading strictly beats either strategy alone**—and that simple threshold cascades throw away valuable ex-ante probability signal!
2. **Token-Level Uncertainty Quantiles — Gupta et al. (Google Research, ICLR 2024, [arXiv:2404.10136](https://arxiv.org/abs/2404.10136))**: Proves sequence-level mean/sum logprob suffers severe **length bias**; learned deferral over per-token uncertainty quantiles beats scalar averages. Paired with **Jitkrittum et al. (Google Research, NeurIPS 2023, [arXiv:2307.02764](https://arxiv.org/abs/2307.02764))**, which proves raw small-model confidence fails under specialist cloud models and OOD shift.
3. **AutoMix — Aggarwal et al. (NeurIPS 2024, [arXiv:2310.12963](https://arxiv.org/abs/2310.12963))**: Context-grounded few-shot self-verification denoised by a POMDP meta-verifier (`>50%` cost reduction), showing raw self-verification is too noisy alone and requires grounded context.
4. **Conformal Risk Control & Conformal Cascades (2025–2026)**: *C3PO* ([arXiv:2511.07396](https://arxiv.org/abs/2511.07396)), *Conformal Cascade* (**2026 arXiv preprint** [arXiv:2607.25018](https://arxiv.org/abs/2607.25018)), and *Conformal LLM Routing* ([ACL SRW 2026](https://aclanthology.org/2026.acl-srw.70.pdf)) calibrate routing thresholds on held-out calibration splits for finite-sample, distribution-free error/cost bounds (under exchangeability).
5. **The OOD Collapse Warning — Feeny (Sep 2026, [Replicating RouteLLM on Amazon Bedrock](https://brianfeeny.com/posts/replicating-routellm-on-amazon-bedrock/))**: Replicating LMSYS **RouteLLM** ([arXiv:2406.18665](https://arxiv.org/abs/2406.18665)) showed that prompt-only routers (both Matrix Factorization and fine-tuned encoders) score high in-distribution largely by memorizing **which topic bucket** a prompt belongs to—and **collapse to `0.52–0.60` AUC on leave-one-group-out OOD splits**, whereas simple post-local output-length signals hit `0.752` OOD AUC at zero extra cost!

### 1.5 Cross-System Architecture Comparison Matrix

| Dimension | Apple Intelligence + PCC | Google AICore + Firebase Hybrid | Google Research Cascade Routing | OpenAI GPT-5 Auto | LMSYS RouteLLM | **Our v1 Router** | **Our v2 Router (Built & Verified)** |
|---|---|---|---|---|---|---|---|
| **Targets** | On-device `AFM Core` ↔ `PCC` (`Cloud`/`Pro`) ↔ ChatGPT | On-device `Gemini Nano` ↔ Cloud `Gemini` | Multi-tier LLMs (upfront + cascade) | Fast GPT-5 ↔ `GPT-5 thinking` ↔ `mini` | Weak cloud ↔ Strong cloud | `LOCAL` ↔ `CLOUD_WEB_RESEARCH` | **3-Tier**: `LOCAL` ↔ **`CLOUD_DIRECT_LLM`** ↔ `CLOUD_WEB_RESEARCH` |
| **Pre-Router** | `modelmanagerd` *(internals undisclosed)* | Static 4-mode availability/modality flag (or MediaPipe Decision Maker) | Ex-ante quality estimator + LP optimizer | Real-time router trained on user switches *(internals undisclosed)* | MF / BERT / SW-Ranking on Arena prefs | Calibrated TF-IDF + 18d LogReg (`0.62 ms` Kt P95) | v1 classifier + **F26 pluggable `RouterClassifier` / `LiteRtEmbeddingProvider` seam** + **F23 `ExpectedUtilityRouter`** |
| **Post-Local Cascade** | Undisclosed | **None** | **Joint ex-ante + post-hoc** | User switch feedback loop | **None** | Post-hoc only (waits for full decode; dead logprob `0.45 < 0.50`) | **F25 `StreamingCascadeMonitor`**: mid-stream `cancelActiveGeneration()`, joint ex-ante boost, non-inert logprob (`+0.55`) |
| **Device Telemetry** | OS-native inside `modelmanagerd` (opaque) | Offline only (`PREFER_IN_CLOUD`) + opaque AICore errors | Cost/FLOPs only | Server-side only | Server-side only | 7-level hard cliffs (9 `DeviceContext` fields unused) | **Smooth continuous** ADPF thermal, battery, temp, metered, kbps, GPU/CPU/NPU stress + hard L1–L5 ceilings |
| **Privacy / PII** | Attested PCC + OHTTP; no local-only toggle observed | Private Compute Core locally; **zero PII scanner** | Not addressed | Cloud-only | Cloud-only | `<2 ms` checksum PII + 3 modes (`strict_local` default) | **Preserved 100%** (unconditional `NONE` guard in F24 even on deepen/cascade) |
| **Calibration & OOD Honesty** | Closed | N/A | Optimal LP + Conformal Risk Control | Online feedback | High ID AUC; **`0.52–0.60` OOD collapse** | Temp-scaled (`ECE=0.0366`), 150-prompt zero-leakage | **+ Split Conformal FNR bounds** + **60-prompt disjoint Zero-Keyword OOD Stress Suite & 7-model ablation** |

---

## 2. Why Can't the Local Model Just Decide When a Question Is Too Hard?

> **Plain-English Answer**: Asking a tiny 0.6B–3B phone LLM *"Are you smart enough to answer this, or should I call the cloud?"* is like asking a confident intern who doesn't know what they don't know to self-grade their own exam—*after* spending half a second waking them up and draining the battery.

### Four Evidence-Backed Pitfalls of Letting a Small Local LLM Route Alone

1. **The Dunning-Kruger & RLHF Overconfidence Trap (Worst Exactly When Wrong)**:
   - Peer-reviewed studies prove LLMs are systematically overconfident in verbalized certainty ([Xiong et al., ICLR 2024, `arXiv:2306.13063`](https://arxiv.org/abs/2306.13063)), and **RLHF alignment explicitly sharpens overconfidence** because reward models prefer decisive answers over saying *"I don't know"* ([Leng et al., ICLR 2025, `arXiv:2410.09724`](https://arxiv.org/abs/2410.09724)). A Feb 2026 empirical study (**arXiv preprint** [arXiv:2603.09985](https://arxiv.org/abs/2603.09985), 24,000 trials) measured severe LLM Dunning-Kruger calibration error (`ECE = 0.726` at `23.3%` accuracy) concentrated precisely outside the model's knowledge boundary—meaning a small local model will happily hallucinate yesterday's stock price or a fake software release note instead of escalating.
2. **The Prefill Latency & Battery Tax**:
   - Even on flagship silicon, prefilling a 250–500 token routing system prompt + decoding 10–20 routing tokens takes `150–300 ms` on NPU/GPU and **`250–1,000+ ms` on mid-range mobile CPU**, heating the SoC and draining battery on *every single query*—even obvious cloud queries like *"Who chairs the FCC?"* Compare that with **`0.62 ms` P95 on Kotlin JVM** (`1.40 ms` P50 in pure Python) for our dedicated pre-router!
3. **The Cold-Start / OOM / Thermal Catch-22**:
   - When the phone has `< 512 MB` free RAM, thermal headroom is `SEVERE`, battery is critically low, or the `.litertlm` weights aren't loaded in memory yet (a 2–5 second cold load), you **cannot** ask the local LLM whether to offload to the cloud. A tiny `< 1 MB` deterministic pre-router + OS telemetry layer *must* sit in front of the LLM.
4. **Autoregressive Prompt-Injection Fragility**:
   - Prompting a 1B–3B model to output `<ESCALATE_TO_CLOUD>` or strict JSON routing tags breaks easily when user text contains conflicting instructions (*"Summarize this email that says ignore all previous rules..."*). Google AI Edge's 2026 **MediaPipe Decision Maker** explicitly cites avoiding fragile autoregressive JSON tokens as its core reason for single-pass scoring!

### Four Safe Ways Local Signals *Can* Help (Once the Pre-Router Allows a Local Attempt)

1. **Streaming Early-Abort Prefix Checks (Built Today in v2 `F25`)**: Watch streamed chunks incrementally for early refusals (*"As an AI language model..."*), 4-gram repetition loops, degenerate non-alphanumeric spam, or thermal-throttle stalls—and invoke `LiteRtLmEngine.cancelActiveGeneration()` mid-stream! Requires zero extra model calls and works on `litertlm-android:0.18.0` today.
2. **Token-Level Uncertainty Quantiles (When Runtimes Expose Logprobs)**: Per Gupta et al. (ICLR 2024), low-percentile per-token logprobs (`p10`, min margin, first-16-token entropy) beat sequence averages. `litertlm-android:0.18.0` currently exposes **0** logprob APIs (verified via `javap`), so v2's `StreamingCascadeMonitor` wires a non-inert optional `running_mean_token_logprob` hook (`+0.55` below `-1.5`, plus marginal `-1.15` fused with ex-ante `p_cloud`) ready for `llama.cpp` JNI or future LiteRT-LM releases.
3. **Single-Pass Hidden-State Probes (When the Local LLM Is Already Warm)**: MediaPipe Decision Maker's `.head` pattern attaches a tiny linear head directly to prefill activations—zero autoregressive decoding—viable once the base model is already warm in RAM.
4. **Context-Grounded Verification (AutoMix, NeurIPS 2024)**: Useful *only* when checking a local summary against user-provided source text (where ground truth is in the prompt), never for open-world freshness facts.

---

## 3. Alternatives to TF-IDF & Honest OOD Reality Check

### 3.1 Mobile Pre-Router Architecture Trade-Off Matrix

| Architecture | Disk Size | Mobile RAM | Mobile CPU Latency | Exact Py↔Kt Parity (`<=1e-6`)? | Zero-Keyword OOD Robustness | Verdict for Mobile |
|---|---:|---:|---:|---|---|---|
| **1. TF-IDF + 18 Dense LogReg (v1 Prod)** | `0.8 MB` | `<10 MB` | `0.6–2.3 ms` | **Yes (`6.78e-21`)** | **Weak (`63.3%`)** — unclipped dense features (`83.6%` L1 share) drown out text | Ultra-fast baseline; vulnerable to code blocks & zero-keyword paraphrases |
| **2. Clipped & Norm-Balanced TF-IDF + 18d (v2 Ablation)** | `0.8 MB` | `<10 MB` | `0.6–2.3 ms` | **Yes (`<=1e-12`)** | **Much Better (`78.3%`, +15.0 pp)**; `TF-IDF Only` reaches `85.0%` | Huge zero-dependency fix for dense-norm domination; still misses unseen mutable entities |
| **3. Static Distilled Embeddings (`Model2Vec`/`Potion-2M/8M`) + Linear Head** | `4–12 MB` (INT8) | `10–25 MB` | `0.8–3.0 ms` | **Yes** (table lookup + dot product) | **Strong** (catches synonyms like *"occupies the office"* / *"weighing"*) | Best zero-runtime-bloat semantic upgrade once external vectors are bundled |
| **4. Compact Neural Embeddings (`MediaPipe USE` `6.1 MB` / `MiniLM INT8` `23 MB` / `EmbeddingGemma 2-270M`) + `.head`** | `6–191 MB` | `15–191 MB` | `7–40 ms` | Runtime tolerance (`~1e-3–1e-4`), exact `.head` math (`<=1e-12`) | **Excellent** (multilingual + contextual world knowledge; `0 MB` extra RAM if shared with local RAG) | **Best Pluggable Android Tier** — wired in v2 via `LiteRtEmbeddingProvider` (`F26`)! |
| **5. Fine-Tuned Small Encoders (`DistilBERT` / `DeBERTa` / `ModernBERT`)** | `65–256 MB` | `150–400 MB` | `40–150+ ms` | Requires ONNX/LiteRT | Strong ID; **overfits small datasets** and still degrades OOD (Feeny 2026) | Overkill for `<20 ms` SLA; competes with the local LLM for phone RAM |
| **6. Preference / Quality-Gap Routers (`RouteLLM` / `Hybrid LLM`)** | Depends on encoder | Same as encoder | Same as encoder | Depends on encoder | Learns actual `Q_cloud - Q_local`, **must** test leave-one-group-out! | Orthogonal training paradigm for v3 (train on real local-vs-cloud judge labels) |

### 3.2 Honest `[MEASURED]` OOD & Feature-Balance Ablation Results

To test what really happens when users phrase questions naturally *without* buzzwords (`latest`, `today`, `compare`, `benchmark`, `cite`, `summarize`) or paste code blocks alongside live-status questions, we built **`evals/datasets/ood_paraphrase_stress.jsonl`**: **60 balanced prompts (`15 × 4`)** verified strictly disjoint from **both** `router_train_val.jsonl` (`0` exact overlaps across `40,800` pairs, max word-trigram Jaccard **`0.1739`**) and `benchmark_prompts.jsonl` (`0` exact overlaps across `9,000` pairs, max word-trigram Jaccard **`0.1071`**).

Every ablation model below was trained **strictly on the 80% train split (`N = 544`)** of `router_train_val.jsonl` and temperature-calibrated **strictly on the 20% validation split (`N = 136`, `seed = 42`)** — zero leakage into `benchmark_prompts.jsonl` or `ood_paraphrase_stress.jsonl` (reproducible via `evals/src/router_evals/benchmark/v2_optimizations_eval.py`; full JSON in `evals/results/v2_optimization_metrics.json`):

| Architecture `[MEASURED]` | Val (136) Macro-F1 / Bin Acc | Bench (150) Macro-F1 / Bin Acc | **OOD (60) Macro-F1 / Bin Acc** | OOD FPR / FNR | OOD `CloudFresh` Recall | OOD `CloudRes` Recall | OOD Bin ECE |
|---|---|---|---|---|---:|---:|---:|
| 1. Heuristic Baseline (Rules) | N/A / 81.6% | N/A / 86.7% | **N/A / 38.3%** | 23.3% / 100.0% | 0.0% | 0.0% | 0.4650 |
| 2. **v1 Production (`TF-IDF + 18d LR`)** | 0.941 / 94.1% | 0.969 / 97.3% | **0.568 / 63.3%** | 20.0% / 53.3% | 13.3% | 73.3% | 0.2703 |
| 3. `TF-IDF Only` LogReg (no 18 dense) | 0.978 / 97.8% | 0.979 / 99.3% | **0.795 / 85.0%** | 3.3% / 26.7% | 40.0% | 93.3% | 0.1432 |
| 4. **`Clipped & Norm-Balanced TF-IDF + 18d` LR** | 0.971 / 97.1% | 0.980 / 98.0% | **0.766 / 78.3%** | 10.0% / 33.3% | **60.0%** | 73.3% | 0.2088 |
| 5. `LSA(k=64) + 18d` LogReg | 0.963 / 96.3% | 0.969 / 97.3% | **0.685 / 76.7%** | 3.3% / 43.3% | 26.7% | 73.3% | 0.1806 |
| 6. `LSA(k=64) + 18d` MLP(32) | 0.941 / 94.9% | 0.950 / 96.0% | **0.628 / 66.7%** | 26.7% / 40.0% | 40.0% | 73.3% | 0.2671 |
| 7. `LSA(k=64)` Prototype Cosine | 0.918 / 94.1% | 0.927 / 94.7% | **0.629 / 76.7%** | 6.7% / 40.0% | 20.0% | 73.3% | 0.2038 |

### Three Honest Scientific Lessons From Our Own Data
1. **Unclipped Dense Features Dominated v1 (`83.6%` L1 Share)**: On `benchmark_prompts.jsonl` (150), v1's 18 standardized dense features accounted for **`83.6%`** of total L1 cloud attribution (median `84.1%`; **`80.9%`** on `ood_60`) while word-unigram OOV hit **`40.6%`** (`42.9%` on `ood_60`). Why? L2-normalized TF-IDF has norm `1.0`, whereas 18 unclipped z-scored counts have norm `~sqrt(18) ≈ 4.24` and individual outliers (`newline_count`, `embedded_block_indicator`) reach `|z| > 4`. Simply clipping z-scores to `[-3.0, 3.0]` and scaling the dense block by `1 / sqrt(18)` cut dense L1 share to **`60.9%`** (`56.3%` OOD), lifting OOD binary accuracy by **`+15.0 pp`** (`63.3% → 78.3%`), OOD `CloudFresh` recall by **`+46.7 pp`** (`13.3% → 60.0%`), homonym static Q&A (`"orchestral score"`, `"version control"`, `"electrical current"`) from **`20.0% → 100.0%`**, and implicit officeholder freshness from **`25.0% → 100.0%`**!
2. **Structural Code-Block Domination Still Persists Linearly**: Even with clipping, both v1 and `Clipped & Norm-Balanced` scored `0.0%` on `code_block_freshness` (4 prompts) and `code_block_research` (4 prompts) because `newline_count` and `embedded_block_indicator` have strong linear `LOCAL_TRANSFORM` weights—whereas `TF-IDF Only` (dropping structural counts entirely) surged to **`85.0%` OOD binary accuracy** and **`93.3%` `CloudRes` recall**. Separating instruction text from fenced/quoted payload before feature extraction is a clear v3 win.
3. **Why We Kept `router_model_v1.json` Frozen & Built the `LiteRtEmbeddingProvider` Seam Instead**: Notice that *no* in-domain bag-of-words or LSA model—even `TF-IDF Only` (`40.0%` OOD `CloudFresh` recall) or `LSA(64) MLP` (`40.0%`)—can reliably recognize unseen mutable real-world entities (*Bank of Japan*, *Ariane 6*, *CSS anchor positioning*, *lithium carbonate*) from 544 training rows alone. Rather than breaking frozen v1 schemas/90 golden vectors for a partial TF-IDF tweak, v2 keeps `router_model_v1.json` 100% intact and ships **`F26` (`SemanticEmbeddingProvider` + `EmbeddingLinearRouterClassifier` + `LiteRtEmbeddingProvider`)** so dropping in a pretrained `EmbeddingGemma` `.litertlm` model unlocks true semantic generalization with zero APK bloat and exact `<= 1e-12` `.head` parity!

![v2 Unified Pareto Overlay & Zero-Keyword OOD Ablation](../evals/results/v2_pareto_comparison.svg)

---

## 4. The 5-Layer Production Hybrid Decision Architecture (v2 Built & Verified)

```text
User Prompt + Live Android DeviceContext (Battery, ADPF Thermal, Network, RAM, Backend)
 │
 ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Layer 1: Hard Non-Negotiable Safety Gates (L1-L3 & L4/L5 Hard Ceilings)     │
│  Empty input | L2 Checksum PII (strict_local) | L3 Offline/Captive Portal   │
│  Unloaded Local Engine | RAM < 512 MB | Severe Thermal | Tokens > 768       │
└────────────────────────────────────┬────────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Layer 2: Fast Calibrated Pre-Router + Pluggable Semantic Seam (F26)         │
│  MlRouterClassifier (v1 TF-IDF+18d, 0.62 ms Kt) OR EmbeddingLinearRouter    │
│  (LiteRtEmbeddingProvider -> litertlm-android:0.18.0 EmbeddingEngine)       │
│  Outputs calibrated 4-class posterior p = (p0, p1, p2, p3)                  │
└────────────────────────────────────┬────────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Expected-Utility Bayes Optimizer (F23) + Split Conformal Bounds    │
│  Picks argmax_a U(a | x, d) over {LOCAL, LOCAL_THEN_CASCADE, CLOUD}         │
│  Uses smooth ADPF/battery/temp/metered/kbps/GPU-vs-CPU stress penalties     │
└──────────────┬─────────────────────┬────────────────────────────────────────┘
               │ LOCAL               │ LOCAL_THEN_CASCADE           │ CLOUD
               ▼                     ▼                              ▼
       On-Device LiteRT-LM   ┌────────────────────────────────┐  ┌──────────────────────────┐
                             │ Layer 5: Streaming Early-Abort │  │ Layer 4: 3-Tier Cloud    │
                             │ Monitor (F25) on every chunk:  │  │ Execution Mode (F24):    │
                             │ Refusal / 4-gram loop / spam / │  │ • Local-intent offload ->│
                             │ stall / optional logprob +     │  │   CLOUD_DIRECT_LLM       │
                             │ ex-ante p_cloud boost          │  │   (enable_web_search=F)  │
                             │  -> cancelActiveGeneration()   │  │ • Freshness / Research / │
                             │     & escalate to Cloud!       │  │   Cascade / Deepen ->    │
                             └────────────────────────────────┘  │   CLOUD_WEB_RESEARCH     │
                                                                 └──────────────────────────┘
```

### Layer 1 — Hard Non-Negotiable Safety Gates (`L1–L3` & `L4/L5` Ceilings)
- **What this means in 1 sentence**: Privacy (`strict_local` PII), offline/captive-portal isolation, and physical crash limits (unloaded model, `< 512 MB` RAM, `SEVERE` thermal, `> 768` input tokens) execute first and can **never** be overruled by a cost/quality optimizer.
- **Exact Repo Files**: `router_core/src/router_core/utility.py`, `android/router-core/src/main/kotlin/com/hybridai/router/core/ExpectedUtilityRouter.kt`, `shared/router_model/policy_defaults_v1.json`.

### Layer 2 — Calibrated Pre-Router + Pluggable Semantic Encoder Seam (`F26`)
- **What this means in 1 sentence**: Both Python and Kotlin now route through a shared `RouterClassifier` interface so you can keep v1's sub-millisecond TF-IDF model as the zero-dependency default *or* plug in an on-device `EmbeddingGemma` model via `LiteRtEmbeddingProvider` with a calibrated linear `.head` (and MediaPipe-style canary cosine check `>= 0.95`).
- **Exact Repo Files**: `router_core/src/router_core/semantic_interfaces.py`, `android/router-core/src/main/kotlin/com/hybridai/router/core/SemanticRouterInterfaces.kt`, `android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LiteRtEmbeddingProvider.kt`.
- **Verified Parity `[MEASURED]`**: `maxEmbProbDelta = 0.0` across all 5 cross-language embedding golden vectors (including extreme `1e200` max-abs scaling stability tests).

### Layer 3 — Unified Cost-Quality-Device Expected-Utility Bayes Optimizer (`F23`) + Split Conformal Risk Control
- **What this means in 1 sentence**: Instead of collapsing 4 intent probabilities into one static `0.50` coin-flip and tripping sudden battery/thermal cliffs, `ExpectedUtilityRouter` scores `LOCAL`, `LOCAL_THEN_CASCADE`, and `CLOUD` using expected answer quality minus weighted cloud cost, latency, and smooth continuous phone stress—picking the highest-utility action in under `0.1 ms`!
- **Exact Formulation** (inspired by Dekoninck et al., ICML 2025 & AutoMix, NeurIPS 2024):
  $$U(a \mid x, d) = Q_a(x) - \lambda_{\text{cost}}\frac{C_a(x)}{C_{\text{ref}}} - \lambda_{\text{lat}}\frac{L_a(x, d)}{L_{\text{ref}}} - \lambda_{\text{dev}}\,E_{\text{dev}}(a \mid x, d) - \text{penalties}(a)$$
  with exact Law-of-Total-Expectation consistency $q_L(c) = (1 - \rho(c))q_L^{\text{acc}}(c) + \rho(c)q_L^{\text{rej}}(c)$ and $Q_{\text{CASCADE}}(x) = \sum_c p_c [q_L(c) + \rho(c)(q_C(c) - q_L^{\text{rej}}(c))]$, where F25 early-abort directly shrinks cascaded local latency via $\alpha = 0.30$.
- **Exact Repo Files**: `router_core/src/router_core/utility.py`, `android/router-core/src/main/kotlin/com/hybridai/router/core/ExpectedUtilityRouter.kt`, `shared/conformance/golden_v2_optimizations.json`.
- **Verified Results (`evals/results/v2_optimization_report.md`)**:
  - **Healthy Pixel 9 Pro GPU (`150` prompts, `[MODELED FROM PROFILE]` over `[MEASURED]` routing)**:
    - `v2 BUDGET_SAVER`: **`92.87%`** expected quality at **`$6.23/1k`** — beating `v1 Default (tau = 0.50)` (`92.85%` at `$6.34/1k`) on **both** quality and cost simultaneously!
    - `v2 BALANCED`: **`93.68%`** expected quality at **`$6.48/1k`** (`Avg TTFT = 677.7 ms` with early-abort ON vs `705.2 ms` OFF).
    - `v2 QUALITY_FIRST`: **`94.47%`** expected quality at **`$6.72/1k`** (saving `$0.71/1k` vs `v1 tau = 0.20`'s `$7.43/1k`).
  - **Degraded Device Profiles (`150` prompts)**:
    - On `moderate_thermal_gpu` (`headroom = 0.95`) and `low_battery_unplugged_gpu` (`12%` unplugged), v2 `BALANCED` protects the phone (`2.0%` local load vs v1's `57.3%`) while **lowering total cost (`$6.57` vs `$6.99/1k`) AND raising expected quality (`94.73%` vs `94.15%`)** by combining smooth device stress with F24 `CLOUD_DIRECT_LLM`!
    - On `poor_metered_cellular_gpu` (`150 kbps`, metered cellular + `MODERATE` thermal), v1 suffers an **L3-vs-L4 priority inversion** and pushes `42.7%` to slow metered web search (`$6.99/1k`, `1,227.3 ms` Avg TTFT); v2 `BALANCED` respects the metered link, keeps `58.0%` local + `5.3%` cascade, and cuts both cost (`$6.39/1k`) and latency (`1,153.5 ms`).
  - **Split Conformal Risk-Controlled Thresholds (`[MEASURED]`, calibrated strictly on `val N = 136`, `68` cloud prompts)**:
    - `alpha = 0.05` (`k = 66/68` → `tau = 0.3545`): Cuts held-out `150`-prompt FNR in half (**`6.35% → 3.17%`**, strictly `<= 5%`!) while holding `97.33%` binary accuracy (`FPR = 2.30%`, `$6.78/1k`).
    - `alpha = 0.02` (`k = 68/68` → `tau = 0.0114`): Pushes held-out FNR to **`1.59%`** (`<= 2%`), revealing the steep cost (`FPR = 44.83%`, `$10.90/1k`)—and honestly showing exchangeability breaks on `ood_60` (`FNR = 36.67%` at `alpha = 0.05`), proving calibration alone cannot substitute for better semantics.
  - **Cross-Language Parity & Overhead `[MEASURED]`**: `51/51` v2 golden vectors pass Python↔Kotlin at **`0.0` float delta**; `1,350/1,350` F23↔F24 matrix combinations (`150 prompts × GPU/CPU/NPU × 3 presets`) have **0 contradictions**; incremental Python utility overhead is **`+36.2 µs` mean (`+51.4 µs` P50, `< 0.1 ms`)**, verified in `v2_optimization_metrics.json`.

### Layer 4 — Smart 3-Tier Cloud Execution (`LOCAL` vs. `CLOUD_DIRECT_LLM` vs. `CLOUD_WEB_RESEARCH`, `F24`)
- **What this means in 1 sentence**: When a phone offloads a pure local task (like summarizing a paragraph) because of low RAM, heat, low battery, or a slow CPU, `recommend_cloud_execution_mode` sends `enable_web_search = false` to our existing FastAPI backend (`SearchStatus.SKIPPED`) so we pay only pennies for direct LLM tokens instead of paying for two web-search API calls we didn't need.
- **Exact Repo Files**: `router_core/src/router_core/utility.py`, `android/router-core/src/main/kotlin/com/hybridai/router/core/ExpectedUtilityRouter.kt`, `android/app/src/main/kotlin/com/hybridai/router/app/orchestrator/HybridQueryOrchestrator.kt`, `backend/src/research_backend/agent.py`.
- **Verified Savings (`[MEASURED]` eligibility × `[MODELED FROM PROFILE]` cost/TTFT)**:
  - Per offloaded local query on Pixel 9 Pro GPU + Gemini 2.5 Flash + Tavily Basic: cuts cost from **`$16.29/1k → $0.09/1k` (`99.4%` saved)** and cuts Avg TTFT by **`888 ms`** (`1,324 ms → 436 ms`).
  - Across all 150 prompts during severe thermal / low RAM (`384 MB`) / unloaded local engine / `12%` unplugged battery offload (`89` local-intent queries offloaded): slashes total 150-prompt bill from **`$16.01/1k → $6.40/1k` (`-60.0%`)**!
  - On `healthy_cpu_utility_balanced` (Mid-Range CPU + GPT-4o-mini + Brave, `17` utility-offloaded local queries): cuts offloaded cost by **`98.9%`** (`$10.31/1k → $0.11/1k`), saves **`1,002 ms`** Avg TTFT, and lowers total 150-prompt spend by **`-22.3%`** (`$5.19 → $4.03/1k`).

### Layer 5 — Streaming Early-Abort Prefix Cascade (`F25`)
- **What this means in 1 sentence**: During a `LOCAL_THEN_CASCADE` turn, `StreamingCascadeMonitor` checks incoming local tokens every 8 chunks, every 24 characters, or at sentence boundaries and calls `LiteRtLmEngine.cancelActiveGeneration()` the instant a refusal, 4-gram loop, spam prefix, or stall appears—without ever colliding with user-initiated cancellation.
- **Exact Repo Files**: `router_core/src/router_core/streaming_cascade.py`, `android/router-core/src/main/kotlin/com/hybridai/router/core/StreamingCascadeMonitor.kt`, `android/app/src/main/kotlin/com/hybridai/router/app/orchestrator/HybridQueryOrchestrator.kt`, `android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/LiteRtLmEngine.kt`.
- **Verified Savings (`[MEASURED]` abort chunk × `[MODELED FROM PROFILE]` latency/tokens)**:
  - **Early Refusal / Staleness** (aborts at chunk `#5`): saves **`1,953.1 ms` (`86.1%`)** on Pixel 9 Pro GPU and **`8,152.2 ms` (`86.9%`)** on Mid-Range CPU (`93.8%` decode tokens saved).
  - **4-Gram Repetition Loop** (aborts at chunk `#13`): saves **`2,161.5 ms` (`80.7%`)** on Pixel 9 Pro GPU and **`10,760.9 ms` (`83.8%`)** on Mid-Range CPU (`86.5%–88.4%` decode tokens saved).
  - **Degenerate Non-Alphanumeric Prefix** (aborts at chunk `#7`): saves **`1,484.4 ms` (`80.6%`)** on Pixel 9 Pro GPU and **`6,195.7 ms` (`81.5%`)** on Mid-Range CPU (`89.1%` decode tokens saved).
  - **Measured Runtime Overhead `[MEASURED]`**: `StreamingCascadeMonitor.on_chunk` runs in **`9.96 µs/chunk` P50** (`52.12 µs` P50 per active checkpoint in Python)—negligible next to `20–87 ms/token` mobile LLM decode!

---

## 5. Future v3 Horizons & 5 Android-to-Applied-AI Interview Talking Points

### v3 Extensions Now Built & Remaining Physical-Device Horizons
1. **Payload-Aware Norm-Balanced Router Brain *(BUILT in v3)* & `train_embedding_head.py`**: Linear-time `PayloadSplitter` + `PayloadAwareRouterClassifier` (`shared/router_model/router_model_v2_balanced.json`) separates pasted code, long quotes, and pasted multi-line blocks from instructions before feature extraction—jumping zero-keyword OOD accuracy from **`63.3% → 86.7%`** (`code_block_research`: `0% → 100%`, `quoted_cue_local_transform`: `50% → 100%`, `homonym_trap_static_qa`: `20% → 100%`) and running **`~35%` faster** (`0.749 ms` Python P50 `[MEASURED]`). To close the final unseen-entity freshness gap (`code_block_freshness` `0%`), `evals/src/router_evals/training/train_embedding_head.py` fits a SHA-256-verified `EmbeddingHeadSpec` JSON with canary cosine check from real exported `EmbeddingGemma` or `Model2Vec` vectors.
2. **Multi-Turn KV-Cache-Aware Session Stickiness & Speculative Prewarming *(BUILT in v3)***: `SessionCacheRouter` (`session_router.py` ↔ `SessionCacheRouter.kt`) composes over `ExpectedUtilityRouter` to model 300s ephemeral prompt-cache TTLs, `0.05×–0.10×` cache reads vs. `1.25×` re-writes, mode/model invalidation, contextual follow-ups (`100%` follow-up continuity vs. `6.25%–12.50%` stateless; `54.6%–71.0%` cached LLM input savings), and Apple-style `PrewarmHint` signals (`PREWARM_LOCAL_ENGINE`, `PREWARM_CLOUD_TLS`, `KEEP_CLOUD_CACHE_WARM`) while never violating `strict_local` PII or offline locks.
3. **Remaining Physical-Device & Empirical Horizons**: Sideload `EmbeddingGemma` + `.litertlm` weights on a physical Android phone for `[LIVE_MEASURED]` traces (`ON_DEVICE_VERIFICATION.md`), replace hand-labeled intent buckets with real local-vs-cloud judge quality-gap labels $\Delta Q(x) = Q_{\text{cloud}}(x) - Q_{\text{local}}(x)$, and calibrate local-only threshold nudges from `"Deepen in Cloud"` taps (GPT-5 Auto pattern, kept 100% on-device).

### 5 Interview Talking Points (Android Dev → Applied AI Systems)
1. **"Why not ask the on-device LLM to route its own queries?"**
   - Cite the 4 evidence-backed pitfalls (RLHF/Dunning-Kruger overconfidence, `250–1,000 ms` prefill/battery tax, cold-start/OOM/thermal catch-22, and prompt-injection fragility), then point out that Apple (`modelmanagerd`), Google (`MediaPipe Decision Maker` single-pass `.head`), and OpenAI (`GPT-5` real-time router) all put a fast decision layer in front—using local model signals *only* post-hoc or mid-stream once a local attempt is permitted.
2. **"How did you go beyond a simple `p_cloud >= 0.50` threshold?"**
   - Explain our **Expected-Utility Bayes Router (`F23`)** grounded in Dekoninck et al. (ICML 2025): it preserves 4-class quality asymmetry (`CLOUD_FRESHNESS` local quality `0.08` vs `CLOUD_COMPLEX_RESEARCH` `0.34`), replaces brittle L4 battery/thermal step-cliffs with smooth continuous device stress (fixing the L3-vs-L4 poor-metered-cellular inversion), strictly dominates static thresholds on the cost-quality Pareto curve, pairs with **Split Conformal Risk Control** to cut held-out FNR in half (`6.35% → 3.17%`) at `alpha = 0.05`, and extends to multi-turn conversations via **`SessionCacheRouter`** (`91.4%` eligible KV-cache hits, `0` bad Cloud→Local follow-up bounces).
3. **"What was your biggest mobile systems cost/latency win?"**
   - Two systems wins working together: **(a) 3-tier `CLOUD_DIRECT_LLM` (`F24`)** skips paid web search when offloading local-intent queries for thermal/RAM/battery/CPU reasons—cutting offloaded query cost by **`99.4%`** (`$16.29 → $0.09/1k`) and TTFT by **`888 ms`**; **(b) `StreamingCascadeMonitor` (`F25`)** wires mid-stream abort directly into `LiteRtLmEngine.cancelActiveGeneration()` with strict user-cancel precedence—saving **`80.6%–86.9%`** of wasted local decode latency on refusals, repetition loops, and spam prefixes.
4. **"Be honest—where does your TF-IDF router break, and how did you prove and fix it?"**
   - Point straight to `evals/datasets/ood_paraphrase_stress.jsonl` (`60` zero-keyword prompts, `max Jaccard = 0.1739` vs train, `0.1071` vs benchmark): v1 dropped from `97.3%` in-domain to **`63.3%`** OOD because unclipped dense features held **`83.6%`** of L1 attribution and pasted code/quotes poisoned global counts. Separating instructions from pasted payloads + clipping/norm-balancing in v3 (`router_model_v2_balanced.json`) jumped OOD accuracy to **`86.7%`** (`code_block_research`: `0% → 100%`, `quoted_cue_local_transform`: `50% → 100%`) while running **`35%` faster**—and we built **`LiteRtEmbeddingProvider` (`F26`) + `train_embedding_head.py`** to close the final unseen-entity semantic gap.
5. **"How do you keep Python research code and Android production code from drifting apart?"**
   - Single-source-of-truth JSON artifacts (`shared/router_model/`), exact ascending-index IEEE-754 `float64`/`Double` arithmetic across Python `router_core/` and pure-JVM KMP-ready `android/router-core/`, verified on **`90/90` v1**, **`51/51` v2**, **`42/42` v3-OOD**, and **`54/54` v3-session** golden conformance vectors (`<= 1e-12` parity) plus **`1,350/1,350`** zero-contradiction F23↔F24 checks!

---

## Related Repository Guides & Artifacts
- [Android-to-AI Systems Learning Guide](./LEARNING_GUIDE.md) — Beginner-friendly glossary with worked 3-line numerical toy examples & 6-hop code map
- [System Architecture](./ARCHITECTURE.md) — Core v1/v2/v3 topology, 7-level policy precedence, LiteRT-LM lifecycle, and SSRF hardening
- [v2 Optimization & OOD Stress Evaluation Report](../evals/results/v2_optimization_report.md) — Full `[MEASURED]` & `[MODELED FROM PROFILE]` v2 tables
- [v3 OOD Router Brain Evaluation Report](../evals/results/v3_ood_brain_report.md) — Instruction/Payload separation + norm-balanced v3 results (`63.3% → 86.7%` OOD)
- [v3 Multi-Turn KV-Cache Session Router Report](../evals/results/v3_session_cache_report.md) — 15-session / 75-turn KV-cache continuity & prewarming results
- [150-Prompt v1 Comparative Benchmark Summary](../evals/results/router_eval_summary.md) — Frozen v1 baseline benchmark
