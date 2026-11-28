# E2E Test Suite Ready (`TEST_READY.md`)

> **Project**: `mobile-hybrid-ai-router` — Mobile Hybrid On-Device & Cloud AI Router  
> **Status**: **READY — Gate B PASSED**  
> **Specification**: [TEST_INFRA.md](TEST_INFRA.md) | [PROJECT.md](PROJECT.md)  
> **Feature Coverage**: All **22 features (`F1`–`F22`)** across Tiers 1–4 (Requirement-Driven, Opaque-Box)

---

## 1. Verified Collected Test Counts

| Tier | Directory / Module | Verified Count | Required Minimum | Marker / Tagging Invariant |
|---|---|---|---|---|
| Tier 1 | `tests/e2e/tier1_features/` (6 modules) | 116 | >= 110 | `@pytest.mark.tier1` + single `@pytest.mark.feature("F<N>")`, `>= 5` per `F1`–`F22` |
| Tier 2 | `tests/e2e/tier2_boundaries/` (6 modules) | 118 | >= 110 | `@pytest.mark.tier2` + single `@pytest.mark.feature("F<N>")`, `>= 5` per `F1`–`F22` |
| Tier 3 | `tests/e2e/tier3_pairwise/` (2 modules) | 30 | >= 25 | `@pytest.mark.tier3` + `>= 2` distinct `@pytest.mark.feature("F<N>")` |
| Tier 4 | `tests/e2e/tier4_scenarios/` (5 modules) | 15 | >= 12 | `@pytest.mark.tier4` + `>= 2` distinct `@pytest.mark.feature("F<N>")` |
| Total E2E (Tier 1–4) | `tests/e2e/tier*/` (19 modules) | 279 | >= 257 | 100% offline deterministic (`not live_network`), zero skips/stubs |
| Meta | `tests/e2e/test_suite_meta.py` | 16 | >= 16 | `@pytest.mark.meta` (AST, import, marker, anti-dup, mock TCP, oracle & `TEST_READY.md` schema guards) |
| Grand Total | `tests/e2e/` (23 Python files) | 295 | >= 273 | Collected cleanly under `--strict-markers -W error` (zero errors, zero warnings) |

---

## 2. Canonical Verification Commands

### Pre-M5 / Collection & Meta Hygiene Self-Check (Zero `.venv` Dependency)
```bash
/opt/pipx/bin/pytest --strict-markers -W error --collect-only tests/e2e
/opt/pipx/bin/pytest --strict-markers -W error tests/e2e/test_suite_meta.py -v
```

### Final Milestone Phase 1 — Sequential 4-Tier Offline E2E Gate
```bash
.venv/bin/pytest --strict-markers tests/e2e -m "tier1 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "tier2 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "tier3 and not live_network" -v
.venv/bin/pytest --strict-markers tests/e2e -m "tier4 and not live_network" -v
```

### Final Milestone Phase 1 — Full Offline E2E Suite (All 4 Tiers + Meta)
```bash
.venv/bin/pytest --strict-markers tests/e2e -m "not live_network" -v
```

---

## 3. Feature Coverage Summary (`F1`–`F22`)

| Feature | Summary (`PROJECT.md § 2`) | Milestones | Tier 1 | Tier 2 | Tier 3 | Tier 4 |
|---|---|---|---:|---:|---:|---:|
| F1 | Hybrid On-Device + Cloud Query Routing | M1, M4, M6 | 6 | 6 | 4 | 7 |
| F2 | True Android On-Device LLM Runtime (`LiteRtLmEngine`) | M3 | 5 | 5 | 1 | 2 |
| F3 | External Model Lifecycle & Download/Sideload Manager | M3 | 5 | 5 | 1 | 2 |
| F4 | Pluggable `LocalLlmEngine` Seam | M3 | 5 | 5 | 2 | 2 |
| F5 | Portable Lightweight ML Classifier (`<20 ms`) | M1 | 5 | 5 | 10 | 3 |
| F6 | Cross-Language Python ↔ Kotlin Router Parity | M1, M3, M6 | 5 | 5 | 4 | 4 |
| F7 | Cascading Router & Multi-Signal Confidence Inspector | M1, M3, M4 | 5 | 6 | 3 | 3 |
| F8 | Explicit User "Deepen in Cloud" Escalation | M4 | 5 | 5 | 2 | 2 |
| F9 | Real Android Hardware & Network Telemetry Collector | M3 | 5 | 5 | 9 | 3 |
| F10 | Telemetry-Aware Routing Policy Engine | M1, M3 | 6 | 5 | 16 | 2 |
| F11 | On-Device Checksum-Validated PII Detector | M1, M3 | 5 | 5 | 6 | 4 |
| F12 | Deterministic Indexed PII Redaction | M1, M2, M3 | 6 | 6 | 10 | 2 |
| F13 | Configurable Privacy Routing Modes | M1, M3, M4 | 5 | 6 | 12 | 4 |
| F14 | Platform-Agnostic FastAPI Service & `/v1` REST/SSE API | M2 | 6 | 6 | 7 | 7 |
| F15 | Async Web-Search, SSRF-Safe Fetcher & Cited Synthesis | M2 | 6 | 6 | 3 | 3 |
| F16 | Pluggable Cloud LLM & Web Search Providers | M2 | 5 | 6 | 3 | 5 |
| F17 | Stratified 150-Prompt Eval Set + Disjoint Train/Val Set | M1 | 5 | 5 | 2 | 3 |
| F18 | 3-Setup Comparative Benchmark Harness & Pareto Plots | M5 | 6 | 5 | 3 | 2 |
| F19 | On-Device Android Telemetry Export & Importer | M3, M4, M5 | 5 | 5 | 2 | 2 |
| F20 | Lean Jetpack Compose Reference Client (`:app`) | M4 | 5 | 5 | 3 | 4 |
| F21 | KMP-Ready Pure Kotlin `:router-core` Module | M3 | 5 | 6 | 2 | 4 |
| F22 | Android-to-AI Systems Learning Guide (`docs/LEARNING_GUIDE.md`) | M5 | 5 | 5 | 1 | 1 |

---

## 4. Gate B Verification & Integrity Sign-Off

- **Gate B PASSED**: Unanimous 5/5 strict AND gate (`reviewer_e2e_p2_r2_1` APPROVE, `reviewer_e2e_p2_r2_2` APPROVE, `challenger_e2e_p2_r2_1` CONFIRMED, `challenger_e2e_p2_r2_2` CONFIRMED, `auditor_e2e_p2_r2` CLEAN).
- **Collection Verification**: `/opt/pipx/bin/pytest --strict-markers -W error --collect-only tests/e2e` -> `295` tests collected, zero errors, zero warnings (identical `295` collected under `.venv/bin/pytest --strict-markers -W error`).
- **Meta Self-Validation**: `/opt/pipx/bin/pytest --strict-markers -W error tests/e2e/test_suite_meta.py -v` and `.venv/bin/pytest --strict-markers -W error tests/e2e/test_suite_meta.py -v` -> `16/16` PASSED.
- **Live Stage 1 (M1) Verification**: Full 295-test read-only run against landed M1 deliverables (`router_core`, `shared`, `evals/datasets`) achieved `106` passing tests (`16` Meta + `77` pure-M1 Tier 1/2 + `13` pure-M1 Tier 3), zero M1 regressions, zero skips, and zero false passes across all `189` pending M2–M5 tests.
- **Opaque-Box & Hygiene Invariants Verified**:
  - Zero private `_*` SUT imports or attribute accesses; zero eager non-stdlib/SUT imports at module top level.
  - Zero `pytest.skip` / `skipif` / `xfail` / `unittest.SkipTest`, zero stub/trivial assertions, zero `tests/__init__.py`.
  - 3-layer AST anti-duplicate & subset guard passing across all 4 tiers (`tier1_features`, `tier2_boundaries`, `tier3_pairwise`, `tier4_scenarios`).
  - Python 3.12 `typing.Protocol` exclusion guards and `http_client=` parameter discovery verified in `EvalCliRunner.run_backend_fetcher_probe` and `EvalCliRunner.run_search_adapters_probe`.
  - Loopback `MockOpenAIServer` and `MockSearchAndSsrfServer` verified over real `127.0.0.1:0` TCP sockets; no paid API keys required under `-m "not live_network"`.
  - `@pytest.mark.tier5` pre-registered in `tests/e2e/conftest.py` for seamless Final Milestone Phase 2 integration.

---

## 5. Final Milestone Phase 1 & Phase 2 (M6) Notes

- Execute all commands under `.venv/bin/pytest` once M1–M5 deliverables are complete (`ANDROID_HOME=/opt/android-sdk`, JDK 21, `aapt2` in `build-tools/35.0.0`; no emulator or `/dev/kvm` required).
- `tests/e2e/test_suite_meta.py` remains green with `TEST_READY.md` present and automatically validates this file's schema and Tier 1–4 counts across both Final Milestone Phase 1 and Phase 2 (including `tier5` additions).
