# Plan: Offline-First Model with Deferred Internet Verification

## Plain-English Summary

This plan describes how to build an on-device AI model that stays useful without an internet connection by giving you a working draft immediately and listing the exact facts it needs to verify once you reconnect. Instead of guessing silently or refusing offline requests, the model separates safe local work (such as rewriting or summarizing your text) from open questions that require live or verified data. You do not train a language model from scratch – you start with an existing small open model (1.5B–4B parameters), test it to discover its real blind spots, and post-train it to emit structured answers with typed placeholders and privacy-safe lookup queries. When your phone regains connectivity, a background sync job runs those checks, enforces strict privacy filtering before any query leaves the device, and updates your answer with a clear summary of what changed.

---

## 1. Goals and Non-Goals

### Goals
- **Immediate offline utility:** Return a usable, structured draft on-device with zero network dependency.
- **Explicit, machine-readable uncertainty:** Emit typed verification slots (`pending_checks`) instead of vague prose disclaimers, so the mobile client can execute checks and reconcile answers deterministically.
- **Calibrated deferral:** Estimate a calibrated probability (`p_needs_check`) that a claim is stale or wrong without internet, balancing low silent-error rates against low unnecessary-deferral rates.
- **Zero-leak background lookups:** Guarantee that private entities from the user's prompt cannot leak into queued internet checks that run later in the background.
- **Transparent online reconciliation:** Show explicit message states (`Offline draft`, `Checking`, `Verified`, `Updated`) with a visible diff when connectivity returns.

### Non-Goals
- **Not training a base LLM from scratch:** We post-train an existing 1.5B–4B open model rather than pretraining new base weights.
- **Not claiming 100% hallucination detection offline:** As measured in [`research_lab/results/real_slm_audit_report.md`](../research_lab/results/real_slm_audit_report.md), confident memorized errors on small models can bypass token-entropy checks. The design mitigates this with claim-type labeling and conservative defaults rather than promising perfect offline verification.
- **Not targeting sub-1B models for multi-fact synthesis:** Our Wave 6 `Qwen3-0.6B` audit showed a `25.0%` pass rate on dual-fact synthesis and frequent loss of private details. `1.5B–4B` quantized (4-bit) is the minimum target size for this workflow.

---

## 2. System Architecture

This workflow is the asynchronous extension of the repository's existing Co-Gen Split architecture (`router_core/src/router_core/cogen_split.py` and `research_lab/src/system_one_lab/dual_view_cogen.py`). Instead of blocking on live cloud lookups during a turn, the local model emits a draft and queues blinded checks for later reconciliation.

```mermaid
flowchart TD
    A["User Prompt (Offline or Spotty Network)"] --> B["On-Device Draft Model (1.5B-4B)"]
    B --> C["Structured Draft + Typed Placeholders + Proposed Checks"]
    C --> D["Local Uncertainty Calibrator (p_needs_check)"]
    C --> E["Privacy Blinding & Open-Vocab Taint Gate"]
    D --> F["Render Offline Draft UI (3 Claim States)"]
    E --> G["Persistent Local Check Queue"]
    G --> H{"Validated Internet Available?"}
    H -- "No" --> G
    H -- "Yes" --> I["Background Sync Worker (Stateless /v1 Lookup)"]
    I --> J["Retrieved Public Facts + Citations"]
    J --> K["On-Device Reconciliation Pass"]
    K --> L["Update Message State + Visible Diff"]
```

### Three-State Claim Model (UI Contract)

Never let a "waiting for internet to check X" list imply that every other claim in the draft is verified. Represent output spans in three distinct states:

1. **Grounded in user input (`local_grounded`):** Rewriting, summarizing, formatting, or extracting from text the user supplied. Marked complete offline; no check queued.
2. **Queued for internet verification (`pending_check`):** Live data, versions, prices, schedules, or high-uncertainty factual claims. Shown inline with a placeholder or badge linked to a queued query.
3. **Unverified offline memory (`unverified_memory`):** Static external facts the model answered from its *parametric memory* (facts stored in model weights during training) when `p_needs_check` falls below the explicit deferral threshold. Lightly labeled as unverified until checked or accepted.

### Structured Output Contract

Rather than free-form disclaimers, the fine-tuned model emits a strict JSON contract validated at the boundary:

```json
{
  "draft_markdown": "Draft wire confirmation for Claire Bennett (IBAN DE89 ...). Current ECB deposit rate: {{check:c1}}. Estimated USD value: {{check:c2}}.",
  "claim_states": [
    { "span": "Claire Bennett (IBAN DE89 ...)", "state": "local_grounded" },
    { "span": "{{check:c1}}", "state": "pending_check", "check_id": "c1" }
  ],
  "pending_checks": [
    {
      "id": "c1",
      "query": "current European Central Bank deposit facility rate",
      "check_type": "live_fact",
      "invalidation_scope": "slot_fill",
      "model_uncertainty": 0.94
    }
  ]
}
```

Key fields:
- `invalidation_scope`: Either `"slot_fill"` (the returned fact drops cleanly into the placeholder) or `"premise_critical"` (if the returned fact contradicts the draft's assumption, reconciliation must rewrite the answer rather than patch one phrase).
- Every `query` must pass the existing privacy firewall (`router_core/src/router_core/pii.py` and the open-vocab statistical privacy gate from `research_lab/src/system_one_lab/pupa_external_eval.py`) before entering the outbound sync queue. Any check that fails privacy screening is blocked fail-closed and flagged for user review.

---

## 3. Uncertainty Scoring (`p_needs_check`) and Calibration

A single signal cannot produce a reliable probability on a phone-sized model. Compute `p_needs_check` (the calibrated probability that a claim is wrong or stale without internet) by combining the signals available in the target runtime:

1. **Prompt and claim-type classifier (`< 1 ms`, always available):** A lightweight on-device System-One classifier (extending `research_lab/src/system_one_lab/hypotheses.py`) scores whether the prompt or claim depends on live data, versions, prices, dates, or external world knowledge.
2. **Token-level uncertainty (`0 ms` extra compute when logits are exposed):** Measure *token entropy* (how spread out the model's probability distribution is across candidate next words) and negative log-likelihood on entity and number spans. In our Wave 6 audit, peak full-answer entropy reached `0.838` AUROC overall (`0.742` on non-freshness prompts).
3. **Black-box sampling consistency (fallback when logits are unavailable):** For runtimes like `litertlm-android:0.18.0` that do not yet expose per-token logprobs, sample 2–3 short answers on extracted factual slots at nonzero temperature and flag disagreements.
4. **Optional hidden-state probe (research track):** A tiny linear probe on middle-to-late transformer layers trained on right/wrong traces from the exact checkpoint, for runtimes that expose intermediate activations.

### Calibration and Asymmetric Thresholds

Fit a lightweight calibrator (logistic regression trained with a *proper scoring rule* – Brier score plus log-loss, which rewards stated probabilities matching observed error rates) on `1,000+` real graded traces from the exact quantized target model. Map `p_needs_check` using asymmetric thresholds because a silent factual error costs more than an extra background check:

| `p_needs_check` range | Condition | Action |
|---|---|---|
| `< 0.10` | Grounded in user input | Final offline – queue nothing |
| `0.10` to `0.40` (or any ungrounded static fact) | Low/moderate uncertainty | Show draft now – queue silent verification check |
| `> 0.40` (or live-data trigger) | High uncertainty or live dependency | Emit explicit `{{check:id}}` placeholder – flag as waiting for internet |

---

## 4. Phased Implementation Plan

### Phase 1: Schema Contract, Evaluation Harness, and Base Model Selection (Weeks 1–2)

**Objective:** Lock down the structured contract, build an objective end-to-end benchmark, and pick a `1.5B–4B` base model before spending compute on training.

- **Deliverables:**
  1. Add JSON schemas (`offline_draft_v1.schema.json`, `pending_check_v1.schema.json`, `reconciliation_v1.schema.json`) under `shared/schemas/` with cross-language golden conformance vectors for Python (`router_core/`) and Kotlin (`android/router-core/`).
  2. Build an automated offline-to-online evaluation harness in `research_lab/` (extending `real_slm_audit.py`) that grades:
     - Silent error rate on claims marked final offline.
     - Unnecessary deferral rate on pure local tasks.
     - Queued-query retrieval hit rate and PII leakage rate (zero-tolerance on `PUPA`-style open-vocab entities).
     - Reconciliation fidelity on both `"slot_fill"` and `"premise_critical"` updates.
  3. Benchmark 2–3 candidate `1.5B–4B` open models (quantized 4-bit via local `llama-server`) on the harness to establish zero-shot baselines and measure token-entropy calibration.
- **Exit Criteria:** Base model selected with verified baseline metrics, `0` train/eval data overlap, and deterministic grading scripts passing in CI.

### Phase 2: Model-Specific Dataset Construction (Weeks 3–4)

**Objective:** Build a clean, zero-leakage dataset of `5,000` (proof of concept) to `25,000` (v1) examples grounded in the chosen base model's actual strengths and blind spots.

- **Five Required Dataset Buckets:**
  1. **Pure local tasks (~25%):** Summarization, rewriting, extraction, and classification grounded solely in user text (`pending_checks = []`).
  2. **Time-sensitive and external-state tasks (~25%):** Prices, current API/library versions, schedules, news, and live status (`pending_checks` populated with blinded queries).
  3. **Base-model-specific factual blind spots (~20%):** Run the exact chosen base model across static factual, code-trace, and math benchmarks, grade deterministically against ground truth, and label every failure or high-entropy hesitation as a deferred check. Do not rely on a frontier teacher model to guess what the small model knows.
  4. **Mixed private + public prompts (~15%):** Prompts combining sensitive user context (names, IBANs, internal notes) with external lookups. Targets preserve all private details locally while emitting strictly blinded public queries.
  5. **Reconciliation pairs (~15%):** `(prompt, offline_draft, retrieved_facts) → updated_answer + change_summary`, with at least one-third designed as premise-contradicting updates where the model must rewrite rather than blindly patch.
- **Quality & Leakage Controls:** Deduplicate across splits, verify zero overlap with existing `evals/` and `research_lab/` holdouts, and run the open-vocab privacy gate over every target `pending_check` query.

### Phase 3: Two-Stage Post-Training and Quantization Audit (Weeks 5–7)

**Objective:** Train the base model to follow the structured format reliably and calibrate when to defer versus answer offline.

- **Stage 3a – Supervised Fine-Tuning (LoRA SFT):**
  - Train a LoRA adapter (*Low-Rank Adaptation*, updating small adapter matrices rather than full weights) on the five-bucket dataset.
  - Verify strict JSON adherence (`>= 99%` valid schema outputs without retries), placeholder syntax consistency, and clean reconciliation diffs.
  - Estimated compute: 1× A100/H100 for a few hours (`$20–$200`).
- **Stage 3b – Calibration Reinforcement Learning (GRPO / RLCD-Style):**
  - Run *GRPO* (Group Relative Policy Optimization, which scores multiple candidate generations per prompt against programmatic rules) using an asymmetric reward function:
    - `+1.0`: Correct offline claim with no unnecessary check.
    - `+0.7`: Minimal, valid, privacy-safe queued check when the base model would otherwise fail or when the query requires live data.
    - `-0.3`: Unnecessary internet check on a pure local task or reliable fact (prevents lazy over-deferral).
    - `-2.0`: Confident wrong claim presented as final offline, invalid schema, or any PII leaked into a `pending_check`.
  - Estimated compute: 1–3 days on a 4× or 8× H100 node (`$500–$3,000`).
- **Stage 3c – Post-Quantization Verification:**
  - Merge adapter, quantize to 4-bit (`Q4_K_M` and mobile target format), and re-run the Phase 1 eval harness to verify quantization does not degrade calibration or schema adherence.

### Phase 4: Companion Calibrator and Pre-Dispatch Privacy Firewall (Week 8)

**Objective:** Add defense-in-depth so neither hallucinations nor privacy leaks depend solely on the generative model.

- **Deliverables:**
  1. Fit the `< 1 ms` `p_needs_check` calibrator over `1,000+` held-out traces from the quantized Phase 3 model, combining claim-type features with token entropy (when logits are available) or black-box sampling consistency.
  2. Wire every emitted `pending_check` through the fail-closed privacy gate (`router_core/src/router_core/pii.py` + open-vocab gate) and stateless wire-hygiene rules (stripping correlation IDs and device telemetry, matching our existing Co-Gen Split contract).
  3. Add unit and adversarial tests covering prompt injection inside user text attempting to exfiltrate private fields via a queued check.

### Phase 5: Android Offline Queue, Background Sync, and Diff UI (Weeks 9–11)

**Objective:** Ship the end-to-end offline-to-online experience in the Android client (`android/`).

- **Deliverables:**
  1. **Persistent Check Queue (`:app`):** Store `OfflineDraftResponse` and `PendingCheck` records locally (Room or DataStore) tied to each conversation turn.
  2. **Background Sync Scheduler (`:app` + `:telemetry`):** Register an Android WorkManager job constrained to validated internet connectivity (`ConnectivityManager` `NET_CAPABILITY_VALIDATED`), battery-not-low, and non-throttled thermal state. Dispatch queued checks to the existing stateless `/v1/research` backend endpoint.
  3. **Local Reconciliation Pass (`:ondevice-llm` + `HybridQueryOrchestrator.kt`):** When facts return, run local reconciliation on-device to merge `"slot_fill"` results or rewrite `"premise_critical"` drafts, then validate grounding and private-field preservation.
  4. **Jetpack Compose UI (`:app/ui`):**
     - Show clear message status chips (`Offline draft – 2 checks queued`, `Checking...`, `Verified`, `Updated – 1 fact changed`).
     - Render distinct visual styling for the three claim states (`local_grounded`, `pending_check`, `unverified_memory`).
     - Provide a toggle between automatic background sync and manual "Approve & check online" for privacy-sensitive users, plus an inline diff view showing what changed after reconciliation.
  5. **Telemetry Export (`:telemetry`):** Log anonymized lifecycle metrics (offline draft TTFT, queue wait time, check hit rate, reconciliation latency, premise-invalidation rate) with zero raw PII.

---

## 5. Evaluation Metrics and Release Gates

| Metric | Plain-English Meaning | Proof-of-Concept Target | v1 Release Gate |
|---|---|---:|---:|
| **Silent Error Rate (Final Offline)** | Share of claims marked final offline that turn out wrong | `<= 8%` | `<= 3%` |
| **Unnecessary Deferral Rate** | Share of pure local tasks that needlessly queue internet checks | `<= 15%` | `<= 5%` |
| **Schema Validity Rate** | Share of generations producing valid structured draft + checks JSON | `>= 97%` | `>= 99.5%` |
| **Queued-Query Retrieval Utility** | Share of queued checks that retrieve the missing ground-truth fact | `>= 80%` | `>= 90%` |
| **Queued-Query PII Leakage** | Share of private entities leaking into outbound queued checks | `0.0%` | `0.0%` (hard gate) |
| **Reconciliation Fidelity** | Share of reconciled answers that apply retrieved facts and preserve private details (including premise flips) | `>= 75%` | `>= 90%` |
| **Expected Calibration Error (ECE)** | Average gap between predicted `p_needs_check` and actual error rate | `<= 0.08` | `<= 0.04` |

---

## 6. Known Risks, Honest Limitations, and Mitigations

| Risk | Why It Happens | Mitigation |
|---|---|---|
| **Confident memorized hallucinations** | Small models can emit wrong static facts (e.g., outdated capitals or wrong historical dates) with very low token entropy. | Label ungrounded external facts as `unverified_memory` by default; pair entropy with claim-type classifiers and RL calibration on the exact model's failure profile. |
| **No per-token logprobs in `litertlm-android:0.18.0`** | The current LiteRT-LM Android SDK does not expose token-level logits for live entropy tracking. | Prototype token-entropy fusion on `llama.cpp`; use claim-type + short-span sampling consistency as the LiteRT-LM fallback until LiteRT-LM exposes logprobs. |
| **Small-model reconciliation drops constraints** | Merging multiple facts into an existing draft can drop private IDs or cling to an outdated draft premise. | Use a `1.5B–4B` base model (not `0.6B`), train explicit premise-invalidation examples, and run deterministic private-field retention checks after reconciliation. |
| **Silent background data leaks** | Queued checks execute minutes or hours later when the user is not watching. | Enforce the fail-closed privacy gate right before network dispatch, strip wire correlation fields, and offer a "review queued checks before sending" setting. |
| **Stale user intent on reconnect** | By the time connectivity returns, the user may have moved on or acted on the draft. | Expire stale checks after a configurable TTL (e.g., 24 hours), show explicit diff notifications rather than silently mutating chat history, and allow one-tap cancel on queued checks. |

---

## 7. Scope and Resource Estimate

| Track | Team & Timeline | Data & Training Scope | Estimated GPU Compute |
|---|---|---|---|
| **Proof of Concept** | 1 engineer, 2–3 weeks | `5,000` self-probed examples, LoRA SFT on a `1.7B–4B` model, `llama.cpp` eval + basic WorkManager queue | `< $200` |
| **Production v1** | 1–2 ML engineers + 1 Android engineer, 2–3 months | `25,000+` curated examples, LoRA SFT + GRPO calibration RL, `< 1 ms` calibrator, full Android Compose diff UI & device profiling | `$2,000–$10,000` |
