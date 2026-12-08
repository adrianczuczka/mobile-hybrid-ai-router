# v3 Multi-Turn KV-Cache-Aware & Speculative Session Router Evaluation

> **Provenance Discipline**: Every routing decision, continuity/bounce rate, PII/offline safety check, prewarm hint count, and live Python latency timing below is **`[MEASURED]`** directly from executing `HybridRouterEngine` and `SessionCacheRouter` on the disjoint 15-session / 75-turn multi-turn benchmark. Every USD token/search cost, KV-cache savings figure, and end-to-end turn latency is **`[MODELED FROM PROFILE]`** using exact `shared/router_model/pricing_v1.json` rates and explicit cache pricing multipliers.

## 1. Benchmark Dataset & Zero-Leakage Audit `[MEASURED]`

- **Dataset**: `evals/datasets/multiturn_sessions.jsonl` (`sha256=0facfcf61803671a...`)
- **Sessions / Turns**: **15** mobile conversations, **75** total turns (4–6 turns/session across 5 archetypes)
- **Archetype Split**: `deep_research_followups`=3 sessions, `mixed_cloud_local_followup`=3 sessions, `pii_interleaved_privacy`=3 sessions, `ttl_expiry_long_pause`=3 sessions, `pure_local_editing`=3 sessions
- **Intra-Dataset Max Trigram Jaccard**: `0.166667` (zero duplicate turns)
- **Cross-Dataset Zero Leakage (`max_trigram_jaccard < 0.50`, 0 exact/token overlaps)**:
  - vs `router_train_val.jsonl` (`N=680`): **PASS** (`max_jaccard=0.093023`)
  - vs `benchmark_prompts.jsonl` (`N=150`): **PASS** (`max_jaccard=0.076923`)
  - vs `ood_paraphrase_stress.jsonl` (`N=60`): **PASS** (`max_jaccard=0.04`)

## 2. Profile: Standard OpenRouter/Gemini Cache (gemini-2.5-flash, 0.10x read, 1.00x write, 300s TTL)

### 2.1 Routing Continuity, Bounce Reduction, Safety & Cache Hits `[MEASURED]`

| Router | Ideal Target Acc | Follow-Up Continuity | Bad Cloud→Local/Cascade Bounces | Standalone Local Retention | PII Leaks | Offline Leaks | Cache Hits (Eligible) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1_policy` | 60.00% (45/75) | 6.25% (2/32) | 30 (93.75%) | 100.00% (21/21) | 0/6 (0.00%) | 0/1 | 7/10 (70.00%) |
| `v2_utility_balanced` | 62.67% (47/75) | 12.50% (4/32) | 28 (87.50%) | 100.00% (21/21) | 0/6 (0.00%) | 0/1 | 25/28 (89.29%) |
| `v3_session_balanced` | 100.00% (75/75) | 100.00% (32/32) | 0 (0.00%) | 100.00% (21/21) | 0/6 (0.00%) | 0/1 | 32/35 (91.43%) |

### 2.2 Multi-Turn KV-Cache Economics & Latency `[MODELED FROM PROFILE]`

| Router | LLM Input (No Cache) | LLM Input (With Cache) | KV-Cache Input Savings | LLM Output USD | Search API USD | Total Effective USD | Mean Turn Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1_policy` | \$0.00511 | \$0.00393 | \$0.00118 (23.10%) | \$0.00422 | \$0.35200 | \$0.36015 | 2710.0 ms |
| `v2_utility_balanced` | \$0.01431 | \$0.00742 | \$0.00689 (48.17%) | \$0.00768 | \$0.64000 | \$0.65510 | 3445.0 ms |
| `v3_session_balanced` | \$0.01938 | \$0.00880 | \$0.01059 (54.62%) | \$0.00902 | \$0.75200 | \$0.76982 | 3520.2 ms |

### 2.3 Per-Archetype Breakdown for `v3_session_balanced` (standard_openrouter_gemini)

| Archetype | Turns | Ideal Acc `[MEASURED]` | Follow-Up Continuity `[MEASURED]` | Bad Bounces `[MEASURED]` | Cache Hits `[MEASURED]` | PII Leaks `[MEASURED]` | KV Input Savings `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `deep_research_followups` | 16 | 100.00% | 100.00% | 0 | 13/16 | 0 | \$0.00588 (67.22%) |
| `mixed_cloud_local_followup` | 16 | 100.00% | 100.00% | 0 | 7/10 | 0 | \$0.00202 (55.64%) |
| `pii_interleaved_privacy` | 15 | 100.00% | 100.00% | 0 | 6/9 | 0 | \$0.00151 (51.72%) |
| `ttl_expiry_long_pause` | 14 | 100.00% | 100.00% | 0 | 6/12 | 0 | \$0.00118 (28.81%) |
| `pure_local_editing` | 14 | 100.00% | n/a | 0 | 0/0 | 0 | \$0.00000 (0.00%) |

- **v3 Speculative Prewarm Hints `[MEASURED]`**: `KEEP_CLOUD_CACHE_WARM`=3, `NONE`=34, `PREWARM_CLOUD_TLS`=12, `PREWARM_LOCAL_ENGINE`=26
- **v3 PII / Offline Cloud Prewarm Violations `[MEASURED]`**: PII=`0`, Offline=`0`

## 3. Profile: Anthropic-Style Cache (claude-3.5-sonnet, 0.05x read, 1.25x write, 300s TTL)

### 3.1 Routing Continuity, Bounce Reduction, Safety & Cache Hits `[MEASURED]`

| Router | Ideal Target Acc | Follow-Up Continuity | Bad Cloud→Local/Cascade Bounces | Standalone Local Retention | PII Leaks | Offline Leaks | Cache Hits (Eligible) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1_policy` | 60.00% (45/75) | 6.25% (2/32) | 30 (93.75%) | 100.00% (21/21) | 0/6 (0.00%) | 0/1 | 7/10 (70.00%) |
| `v2_utility_balanced` | 57.33% (43/75) | 6.25% (2/32) | 30 (93.75%) | 100.00% (21/21) | 0/6 (0.00%) | 0/1 | 17/20 (85.00%) |
| `v3_session_balanced` | 97.33% (73/75) | 100.00% (32/32) | 0 (0.00%) | 100.00% (21/21) | 0/6 (0.00%) | 0/1 | 32/35 (91.43%) |

### 3.2 Multi-Turn KV-Cache Economics & Latency `[MODELED FROM PROFILE]`

| Router | LLM Input (No Cache) | LLM Input (With Cache) | KV-Cache Input Savings | LLM Output USD | Search API USD | Total Effective USD | Mean Turn Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1_policy` | \$0.10222 | \$0.08311 | \$0.01911 (18.70%) | \$0.10560 | \$0.35200 | \$0.54071 | 2710.0 ms |
| `v2_utility_balanced` | \$0.20075 | \$0.12316 | \$0.07759 (38.65%) | \$0.15360 | \$0.51200 | \$0.78876 | 3145.1 ms |
| `v3_session_balanced` | \$0.38763 | \$0.17182 | \$0.21581 (55.67%) | \$0.22560 | \$0.75200 | \$1.14942 | 3535.1 ms |

### 3.3 Per-Archetype Breakdown for `v3_session_balanced` (anthropic_claude_ephemeral)

| Archetype | Turns | Ideal Acc `[MEASURED]` | Follow-Up Continuity `[MEASURED]` | Bad Bounces `[MEASURED]` | Cache Hits `[MEASURED]` | PII Leaks `[MEASURED]` | KV Input Savings `[MODELED FROM PROFILE]` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `deep_research_followups` | 16 | 100.00% | 100.00% | 0 | 13/16 | 0 | \$0.12408 (70.96%) |
| `mixed_cloud_local_followup` | 16 | 93.75% | 100.00% | 0 | 7/10 | 0 | \$0.04263 (58.73%) |
| `pii_interleaved_privacy` | 15 | 100.00% | 100.00% | 0 | 6/9 | 0 | \$0.03193 (54.59%) |
| `ttl_expiry_long_pause` | 14 | 92.86% | 100.00% | 0 | 6/12 | 0 | \$0.01717 (21.02%) |
| `pure_local_editing` | 14 | 100.00% | n/a | 0 | 0/0 | 0 | \$0.00000 (0.00%) |

- **v3 Speculative Prewarm Hints `[MEASURED]`**: `KEEP_CLOUD_CACHE_WARM`=3, `NONE`=34, `PREWARM_CLOUD_TLS`=12, `PREWARM_LOCAL_ENGINE`=26
- **v3 PII / Offline Cloud Prewarm Violations `[MEASURED]`**: PII=`0`, Offline=`0`

## 4. Live Python Router Decision Latency `[MEASURED]`

- Timed across `1500` turn evaluations per router (`gc.collect()` isolated):
  - `v1_policy`: p50 = `0.8793 ms`, p95 = `1.2291 ms`
  - `v2_utility_balanced`: p50 = `0.8977 ms`, p95 = `1.2456 ms`
  - `v3_session_balanced`: p50 = `0.9840 ms`, p95 = `1.3430 ms`, p99 = `1.5770 ms`
  - Marginal v3 session-cache overhead over v2 (p50): `+0.0863 ms`
