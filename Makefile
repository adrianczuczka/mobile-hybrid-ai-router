.PHONY: help setup lint test eval train conformance android-test android-apk e2e backend-dev lab lab-cogen lab-dual-view lab-pupa lab-slm lab-test clean-artifacts

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
MYPY := .venv/bin/mypy

help:
	@echo "mobile-hybrid-ai-router — Unified Developer Targets"
	@echo "  make setup         Create .venv via uv and install router_core, backend, evals, research_lab"
	@echo "  make lint          Run ruff + mypy across router_core, backend, and evals"
	@echo "  make test          Run offline Python unit, integration, and zero-leakage tests"
	@echo "  make train         Retrain ML router artifact strictly on router_train_val.jsonl"
	@echo "  make conformance   Regenerate shared/conformance/golden_routing_cases.json"
	@echo "  make eval          Run 150-prompt comparative benchmark & render Pareto plots"
	@echo "  make lab           Run Mobile System-One Research Lab (H0-H6 + Wave-2 Co-Gen + Ledger)"
	@echo "  make lab-cogen     Run 64-Prompt Adversarial Sub-Query Co-Gen Stress Eval & Dashboard"
	@echo "  make lab-dual-view Run 80-Prompt Dual-View Blinded Non-Interference Co-Gen Eval & Dashboard"
	@echo "  make lab-pupa      Run Official WildChat PUPA (652) + BM150 Open-Vocab Privacy Gate Eval"
	@echo "  make lab-slm       Reproduce Wave 6 Real Qwen3-0.6B Empirical Co-Gen & Capability Audit"
	@echo "  make lab-test      Run ruff, mypy & pytest on research_lab/"
	@echo "  make android-test  Run all 4 Android Gradle unit/Robolectric/parity suites"
	@echo "  make android-apk   Assemble Android debug APK (:app:assembleDebug)"
	@echo "  make e2e           Run full 4-tier offline opaque-box E2E test suite"
	@echo "  make backend-dev   Start local FastAPI cloud research agent on :8000"

setup:
	uv venv .venv --python 3.12
	uv pip install --python .venv/bin/python -e ./router_core -e ./backend[dev] -e ./evals[dev]
	uv pip install --python .venv/bin/python --no-deps -e ./research_lab

lint:
	$(RUFF) check router_core/src router_core/tests backend/src backend/tests evals/src evals/tests
	$(MYPY) router_core/src backend/src evals/src

test:
	$(PYTEST) router_core/tests backend/tests evals/tests -m "not live_network" -v

train:
	$(PYTHON) evals/src/router_evals/training/train_router.py

conformance:
	$(PYTHON) evals/src/router_evals/training/generate_conformance.py

eval:
	$(PYTHON) evals/src/router_evals/benchmark/run_benchmarks.py --output-dir evals/results

lab:
	$(PYTHON) -m system_one_lab.experiment_runner

lab-cogen:
	$(PYTHON) -m system_one_lab.adversarial_cogen_eval

lab-dual-view:
	$(PYTHON) -m system_one_lab.dual_view_cogen

lab-pupa:
	$(PYTHON) -m system_one_lab.pupa_external_eval

lab-slm:
	$(PYTHON) -m system_one_lab.real_slm_audit

lab-test:
	$(RUFF) check research_lab/src research_lab/tests
	$(MYPY) research_lab/src
	$(PYTEST) research_lab/tests -v

android-test:
	cd android && ./gradlew :router-core:test :telemetry:testDebugUnitTest :ondevice-llm:testDebugUnitTest :app:testDebugUnitTest --no-daemon

android-apk:
	cd android && ./gradlew :app:assembleDebug --no-daemon

e2e:
	$(PYTEST) --strict-markers tests/e2e -m "not live_network" -v

backend-dev:
	.venv/bin/uvicorn research_backend.main:app --host 0.0.0.0 --port 8000 --reload
