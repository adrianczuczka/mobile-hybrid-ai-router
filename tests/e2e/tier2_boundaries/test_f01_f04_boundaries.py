"""Tier 2 Boundary & Corner-Case Tests: F1 through F4.

21 opaque-box boundary/edge/error/security tests:
- F1: 6 tests
- F2: 5 tests
- F3: 5 tests
- F4: 5 tests
"""

from __future__ import annotations

import math
import pathlib
import re
from typing import Any

import pytest

from tests.e2e.harness import (
    ROUTER_CLASSES,
    AndroidSourceContractInspector,
    GradleRunner,
    HttpSseClient,
    KotlinRouterRunner,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    assert_structured_error_envelope,
    extract_route_fields,
    make_device_context,
    parse_junit_xml_dir,
    require_path,
    strip_kotlin_comments,
)


# =============================================================================
# Feature F1 Boundaries (6 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_f01_empty_and_unicode_whitespace_prompts_rejected_at_l1(
    router_adapter: RouterCoreAdapter,
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    healthy_device_context: dict[str, Any],
) -> None:
    backend, _, _ = clean_backend_mocks
    blanks = ("", "   ", "\t\n\r  ", "\u00a0\u2003")
    for blank in blanks:
        dec = router_adapter.route(
            blank, privacy_mode="strict_local", device_context=healthy_device_context
        )
        assert dec["rejected"] or dec["primary_reason"] == "INVALID_EMPTY_PROMPT", (
            f"L1 failed to reject blank prompt {blank!r}: {dec}"
        )
        assert dec["target"] not in ("LOCAL", "CLOUD", "LOCAL_THEN_CASCADE")

        resp = http_client.request_json(
            "POST",
            f"{backend.base_url}/v1/route/explain",
            body={
                "query": blank,
                "privacy_mode": "strict_local",
                "device_context": healthy_device_context,
            },
        )
        if resp.status == 200:
            http_dec = extract_route_fields(resp.json_body)
            assert http_dec["primary_reason"] == "INVALID_EMPTY_PROMPT"
            assert http_dec["target"] not in ("LOCAL", "CLOUD", "LOCAL_THEN_CASCADE")
        else:
            assert_structured_error_envelope(resp, expected_statuses=(400, 422))


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_f01_unicode_emoji_cjk_and_rtl_prompts_route_without_crash(
    router_adapter: RouterCoreAdapter,
    kotlin_router_runner: KotlinRouterRunner,
    healthy_device_context: dict[str, Any],
) -> None:
    prompts = [
        "Summarize: 日本語のテキスト要約と絵文字🚀🔥テスト",
        "مرحبا بالعالم — translate this greeting to English",
        "🚀✨💡",
    ]
    for prompt in prompts:
        py = router_adapter.route(
            prompt, privacy_mode="strict_local", device_context=healthy_device_context
        )
        kt = kotlin_router_runner.run_single(
            prompt, privacy_mode="strict_local", device_context=healthy_device_context
        )
        assert py["target"] == kt["target"]
        assert math.isfinite(py["p_cloud"]) and 0.0 <= py["p_cloud"] <= 1.0
        assert abs(sum(py["probabilities"].values()) - 1.0) <= 1e-6
        assert abs(py["p_cloud"] - kt["p_cloud"]) <= 1e-6
        for cls_name in ROUTER_CLASSES:
            assert abs(py["probabilities"][cls_name] - kt["probabilities"][cls_name]) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_f01_borderline_routing_cascade_toggle_and_unloaded_engine_fallback(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    """Verify F1 borderline routing collapses symmetrically when enable_cascade=False
    (across both halves of the tri-zone around 0.50) and gracefully falls back to
    CLOUD when the local engine is unloaded."""
    p_low, dec_low_on = router_adapter.find_prompt_in_p_cloud_band(0.385, 0.495)
    p_high, dec_high_on = router_adapter.find_prompt_in_p_cloud_band(0.505, 0.615)

    # (a) Loaded local engine + enable_cascade=True: both halves route LOCAL_THEN_CASCADE
    assert 0.38 < dec_low_on["p_cloud"] < 0.50
    assert 0.50 < dec_high_on["p_cloud"] < 0.62
    assert dec_low_on["target"] == "LOCAL_THEN_CASCADE"
    assert dec_low_on["primary_reason"] == "BORDERLINE_LOCAL_ATTEMPT_CASCADE"
    assert dec_high_on["target"] == "LOCAL_THEN_CASCADE"
    assert dec_high_on["primary_reason"] == "BORDERLINE_LOCAL_ATTEMPT_CASCADE"

    # (b) Loaded local engine + enable_cascade=False: binary split at default_binary_tau=0.50
    dec_low_off = router_adapter.route(
        p_low,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        enable_cascade=False,
    )
    assert dec_low_off["target"] == "LOCAL"
    assert dec_low_off["primary_reason"] in ("LOCAL_TRANSFORM", "LOCAL_SIMPLE_QA")
    if dec_low_off["estimated_cost_usd"] is not None:
        assert dec_low_off["estimated_cost_usd"] == 0.0

    dec_high_off = router_adapter.route(
        p_high,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        enable_cascade=False,
    )
    assert dec_high_off["target"] == "CLOUD"
    assert dec_high_off["primary_reason"] in ("CLOUD_FRESHNESS_NEEDED", "CLOUD_COMPLEX_RESEARCH")
    if dec_high_off["estimated_cost_usd"] is not None:
        assert dec_high_off["estimated_cost_usd"] > 0.0

    # (c) Unloaded local engine + connected network: graceful fallback to CLOUD regardless of cascade flag
    unloaded_dc = make_device_context(local_is_loaded=False)
    for prompt in (p_low, p_high):
        for cascade_flag in (True, False):
            dec_unloaded = router_adapter.route(
                prompt,
                privacy_mode="strict_local",
                device_context=unloaded_dc,
                enable_cascade=cascade_flag,
            )
            assert dec_unloaded["target"] == "CLOUD"
            assert dec_unloaded["primary_reason"] == "LOCAL_ENGINE_UNAVAILABLE"


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_f01_offline_and_local_unloaded_returns_unavailable_terminal_state(
    router_adapter: RouterCoreAdapter,
) -> None:
    prompt = "Rewrite this sentence cleanly: me go store now."
    dc = make_device_context(
        is_connected=False, is_validated=False, transport="NONE", downstream_kbps=0, local_is_loaded=False
    )
    dec = router_adapter.route(prompt, privacy_mode="strict_local", device_context=dc)
    assert dec["target"] == "UNAVAILABLE_OFFLINE_NO_LOCAL" or (
        dec["target"] not in ("LOCAL", "CLOUD")
        and dec["primary_reason"] == "UNAVAILABLE_OFFLINE_NO_LOCAL"
    )


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_f01_12500_char_long_prompt_caps_ratio_and_routes_cloud_fast(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    long_prompt = "Summarize: " + ("The quick brown fox jumps over the lazy dog. " * 278)
    assert len(long_prompt.strip()) > 12_288
    dec = router_adapter.route(
        long_prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    assert dec["target"] == "CLOUD"
    assert dec["primary_reason"] == "PROMPT_TOO_LONG_FOR_LOCAL"
    if dec["estimated_tokens"] is not None:
        assert dec["estimated_tokens"] > 768
    # Extreme 12.5k synthetic stress input must stay fast (strict <20 ms P95 SLA verified on 150 prompts in F5).
    assert dec["router_latency_ms"] is not None and dec["router_latency_ms"] < 200.0
    assert all(math.isfinite(p) for p in dec["probabilities"].values())
    assert abs(sum(dec["probabilities"].values()) - 1.0) <= 1e-6


@pytest.mark.tier2
@pytest.mark.feature("F1")
def test_f01_repeated_interleaved_requests_are_deterministic_and_stateless(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    target_prompt = "Define eventual consistency in distributed databases in one paragraph."
    pii_prompt = "Send invoice to alice@example.com for Visa 4532-0151-1283-0366."
    offline_dc = make_device_context(is_connected=False, is_validated=False)
    severe_dc = make_device_context(thermal_status="SEVERE", thermal_effective_status="SEVERE")

    baseline = router_adapter.route(
        target_prompt, privacy_mode="strict_local", device_context=healthy_device_context
    )
    for i in range(10):
        # Interleave adversarial contexts
        router_adapter.route(pii_prompt, privacy_mode="redact_then_cloud", device_context=healthy_device_context)
        router_adapter.route("Latest news 2026?", privacy_mode="strict_local", device_context=offline_dc)
        router_adapter.route("Rewrite: hello world", privacy_mode="strict_local", device_context=severe_dc)

        rep = router_adapter.route(
            target_prompt, privacy_mode="strict_local", device_context=healthy_device_context
        )
        assert rep["target"] == baseline["target"], f"Iteration {i} target drift"
        assert rep["primary_reason"] == baseline["primary_reason"], f"Iteration {i} reason drift"
        assert rep["p_cloud"] == baseline["p_cloud"], f"Iteration {i} p_cloud drift"
        assert rep["probabilities"] == baseline["probabilities"], f"Iteration {i} probabilities drift"


# =============================================================================
# Feature F2 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_f02_gpu_init_failure_automatically_falls_back_to_cpu_backend(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    src = "\n".join(android_static_inspector.read_module_sources("ondevice-llm", "main").values())
    assert "GPU" in src and "CPU" in src
    assert re.search(r"catch|onFailure|recover", src), (
        "LiteRtLmEngine must catch GPU init failure and fall back to CPU backend."
    )
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F2",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(gpu.*cpu|fallback|cpu.*fallback)")
    assert matches, (
        f"Contract violation [F2]: Expected passing `:ondevice-llm` GPU->CPU fallback test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_f02_cancel_process_waits_for_stream_settle_before_closing_conversation(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_ondevice_lifecycle_guards()
    assert guards["has_cancel_process"]
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    engine_texts = [
        strip_kotlin_comments(t)
        for p, t in sources.items()
        if "LiteRtLmEngine" in p.name or "class LiteRtLmEngine" in t
    ]
    assert engine_texts, "Contract violation [F2]: `LiteRtLmEngine` source missing in :ondevice-llm/src/main"
    engine_src = "\n".join(engine_texts)
    assert "cancelProcess" in engine_src and ".close()" in engine_src, (
        "Contract violation [F2]: `LiteRtLmEngine` must invoke `cancelProcess` before `.close()`."
    )
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F2",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(cancel|settle)")
    assert matches, (
        f"Contract violation [F2]: Expected passing cancellation/settle test in `:ondevice-llm`; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_f02_close_once_guard_and_unload_on_uninitialized_engine_is_idempotent(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    engine_texts = [
        strip_kotlin_comments(t)
        for p, t in sources.items()
        if "LiteRtLmEngine" in p.name or "class LiteRtLmEngine" in t
    ]
    assert engine_texts, "Contract violation [F2]: `LiteRtLmEngine` source missing in :ondevice-llm/src/main"
    engine_src = "\n".join(engine_texts)
    assert re.search(
        r"(\?\.\s*close\s*\(|!=\s*null[\s\S]{0,160}\.close\s*\(|isClosed|closed|initialized)",
        engine_src,
    ), (
        "Contract violation [F2]: `LiteRtLmEngine` must guard engine/conversation close for close-once/uninitialized idempotency."
    )
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F2",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(close.?once|double.?close|idempotent|uninit|unload)")
    assert matches, (
        f"Contract violation [F2]: Expected passing close-once/unload idempotency test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_f02_concurrent_generate_and_unload_calls_serialized_by_mutex(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    engine_texts = [
        strip_kotlin_comments(t)
        for p, t in sources.items()
        if "LiteRtLmEngine" in p.name or "class LiteRtLmEngine" in t
    ]
    assert engine_texts, "Contract violation [F2]: `LiteRtLmEngine` source missing in :ondevice-llm/src/main"
    engine_src = "\n".join(engine_texts)
    assert "Mutex" in engine_src, (
        "Contract violation [F2]: `LiteRtLmEngine` must declare a `Mutex` for lifecycle serialization."
    )
    lock_sites = re.findall(r"\bwithLock\s*\{|\.lock\s*\(", engine_src)
    assert len(lock_sites) >= 2, (
        f"Contract violation [F2]: `LiteRtLmEngine` must guard >= 2 lifecycle critical sections with Mutex; found {len(lock_sites)}."
    )
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F2",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(
        r"(concurren|mutex|serial|parallel|race|simultaneous|lock)"
    )
    assert matches, (
        "Contract violation [F2]: Expected passing `:ondevice-llm` concurrency/mutex serialization test; "
        f"saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F2")
def test_f02_invalid_or_missing_model_load_returns_failure_and_transitions_state_to_error(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    """Verify LiteRtLmEngine returns Result.failure and transitions availability to Error
    without leaking native handles when loading a nonexistent/corrupted .litertlm path or
    when both GPU and CPU runtime initialization fail."""
    gradle_runner.ensure_full_android_verification()
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    engine_texts = [
        strip_kotlin_comments(txt)
        for path, txt in sources.items()
        if "LiteRtLmEngine" in path.name or "class LiteRtLmEngine" in txt
    ]
    assert engine_texts, "Contract violation [F2]: `LiteRtLmEngine` source missing in :ondevice-llm/src/main"
    engine_src = "\n".join(engine_texts)

    assert "Result.failure" in engine_src, (
        "Contract violation [F2]: `LiteRtLmEngine.loadModel` must return `Result.failure(...)` on load error."
    )
    assert re.search(r"EngineState\.(?:Error|Failed)|\bError\s*\(", engine_src), (
        "Contract violation [F2]: `LiteRtLmEngine` must transition `availability` to an Error state on load failure."
    )
    assert re.search(r"\b(?:catch|runCatching|onFailure)\b", engine_src), (
        "Contract violation [F2]: `LiteRtLmEngine.loadModel` must catch initialization exceptions cleanly."
    )

    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F2",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = [
        tc
        for tc in summary.testcases
        if re.search(r"(litert|engine)", f"{tc.classname}.{tc.name}", re.IGNORECASE)
        and re.search(
            r"(load.*(?:fail|error|missing|invalid|corrupt|nonexistent)|"
            r"(?:missing|invalid|corrupt|nonexistent).*model|"
            r"both.*(?:backend|gpu|cpu).*fail|error.?state)",
            tc.name,
            re.IGNORECASE,
        )
    ]
    assert matches, (
        "Contract violation [F2]: Expected passing `:ondevice-llm` LiteRtLmEngine test covering "
        "missing/corrupted model load failure returning Result.failure & Error state; "
        f"saw {[f'{tc.classname}.{tc.name}' for tc in summary.testcases]}"
    )


# =============================================================================
# Feature F3 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_f03_corrupted_sha256_download_rejected_without_leaving_target_file(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_ondevice_lifecycle_guards()
    assert guards["has_sha256"], "ModelManager must compute SHA-256 via MessageDigest"
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F3",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(sha256|checksum|corrupt|hash|mismatch)")
    assert matches, (
        f"Contract violation [F3]: Expected passing SHA-256 mismatch rejection test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_f03_resumable_download_sends_http_range_and_uses_atomic_rename(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_ondevice_lifecycle_guards()
    assert guards["has_http_range_resume"], "ModelManager must send HTTP Range `bytes=` for resumable downloads"
    assert guards["has_atomic_rename"], "ModelManager must atomically rename staging file after verification"
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F3",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(resume|range|atomic|partial)")
    assert matches, (
        f"Contract violation [F3]: Expected passing resumable download test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_f03_insufficient_ram_or_disk_preflight_blocks_model_install(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    guards = android_static_inspector.check_ondevice_lifecycle_guards()
    assert guards["has_disk_check"], "ModelManager must check free disk space (usableSpace/StatFs)"
    src = "\n".join(android_static_inspector.read_module_sources("ondevice-llm", "main").values())
    assert re.search(r"(ram|mem|avail)", src, re.IGNORECASE)
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F3",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(ram|disk|space|preflight|storage|memory)")
    assert matches, (
        f"Contract violation [F3]: Expected passing low-RAM/low-disk preflight test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_f03_sideload_missing_or_invalid_file_returns_clean_failure_result(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    mm_texts = [
        strip_kotlin_comments(t)
        for p, t in sources.items()
        if "ModelManager" in p.name or "class ModelManager" in t
    ]
    assert mm_texts, "Contract violation [F3]: `ModelManager` source missing in :ondevice-llm/src/main"
    mm_src = "\n".join(mm_texts)
    assert re.search(r"(\.exists\s*\(|\bisFile\b|\.canRead\s*\(|\.litertlm)", mm_src), (
        "Contract violation [F3]: `ModelManager` must validate file existence/type/readability on sideload."
    )
    assert "Result.failure" in mm_src, (
        "Contract violation [F3]: `ModelManager` must return `Result.failure(...)` for missing/invalid sideloaded files."
    )
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F3",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = [
        tc
        for tc in summary.testcases
        if re.search(
            r"(modelmanager|catalog|sideload|register|import|storage|file)",
            f"{tc.classname}.{tc.name}",
            re.IGNORECASE,
        )
        and re.search(
            r"(missing|invalid|nonexistent|not.?found|corrupt|fail|error|reject)",
            tc.name,
            re.IGNORECASE,
        )
    ]
    assert matches, (
        "Contract violation [F3]: Expected passing `:ondevice-llm` ModelManager failure-specific test for "
        f"missing/invalid sideloaded file; saw {[f'{tc.classname}.{tc.name}' for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F3")
def test_f03_model_delete_and_partial_cleanup_removes_storage_cleanly(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    mm_texts = [
        strip_kotlin_comments(t)
        for p, t in sources.items()
        if "ModelManager" in p.name or "class ModelManager" in t
    ]
    assert mm_texts, "Contract violation [F3]: `ModelManager` source missing in :ondevice-llm/src/main"
    mm_src = "\n".join(mm_texts)
    assert re.search(
        r"\bfun\s+[A-Za-z0-9_]*(?:delete|remove|clean|purge|evict)[A-Za-z0-9_]*\s*\(",
        mm_src,
        re.IGNORECASE,
    ), (
        "Contract violation [F3]: `ModelManager` must declare a model delete/cleanup function."
    )
    assert re.search(
        r"\.(?:delete|deleteRecursively)\s*\(|Files\.delete(?:IfExists)?\s*\(",
        mm_src,
    ), (
        "Contract violation [F3]: `ModelManager` must invoke filesystem deletion APIs to remove model/partial files."
    )
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F3",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = [
        tc
        for tc in summary.testcases
        if re.search(r"(delete|remove|clean|purge|partial|temp|evict)", tc.name, re.IGNORECASE)
        and re.search(
            r"(modelmanager|storage|file|model|partial|temp|delete|clean)",
            f"{tc.classname}.{tc.name}",
            re.IGNORECASE,
        )
    ]
    assert matches, (
        "Contract violation [F3]: Expected passing `:ondevice-llm` ModelManager delete/partial-cleanup test; "
        f"saw {[f'{tc.classname}.{tc.name}' for tc in summary.testcases]}"
    )


# =============================================================================
# Feature F4 Boundaries (5 tests)
# =============================================================================


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_f04_generate_stream_when_unloaded_fails_cleanly_without_fake_output(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    engine_texts = [
        strip_kotlin_comments(t)
        for p, t in sources.items()
        if "LiteRtLmEngine" in p.name or "class LiteRtLmEngine" in t
    ]
    assert engine_texts, "Contract violation [F4]: `LiteRtLmEngine` source missing in :ondevice-llm/src/main"
    engine_src = "\n".join(engine_texts)
    assert "generateStream" in engine_src and re.search(
        r"LocalStreamEvent\.Error", engine_src
    ), (
        "Contract violation [F4]: `LiteRtLmEngine.generateStream` must emit `LocalStreamEvent.Error` when unloaded."
    )
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F4",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(unloaded|not.?loaded|before.?load|without.?load)")
    assert matches, (
        f"Contract violation [F4]: Expected passing unloaded-generation error test; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_f04_engine_state_models_unloaded_loading_ready_and_error_states(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    src = "\n".join(android_static_inspector.read_module_sources("ondevice-llm", "main").values())
    assert re.search(r"sealed\s+(?:interface|class)\s+EngineState\b", src), (
        "Contract violation [F4]: `EngineState` must be a sealed interface/class."
    )
    for state_pat in (r"Unloaded|NotLoaded|Idle", r"Loading", r"Ready|Loaded", r"Error|Failed"):
        assert re.search(state_pat, src), (
            f"Contract violation [F4]: `EngineState` missing state matching `{state_pat}`"
        )


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_f04_local_stream_event_separates_deltas_completion_and_errors(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    src = "\n".join(android_static_inspector.read_module_sources("ondevice-llm", "main").values())
    assert re.search(r"sealed\s+(?:interface|class)\s+LocalStreamEvent\b", src), (
        "Contract violation [F4]: `LocalStreamEvent` must be a sealed interface/class."
    )
    for ev_pat in (r"Delta|Token", r"Completed|Done|Finished", r"Error|Failed"):
        assert re.search(ev_pat, src), (
            f"Contract violation [F4]: `LocalStreamEvent` missing variant matching `{ev_pat}`"
        )


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_f04_zero_ondevice_llm_or_sdk_bleed_into_router_core_or_telemetry(
    android_dir: pathlib.Path,
) -> None:
    for mod in ("router-core", "telemetry"):
        mod_dir = require_path(android_dir / mod, "F4", f"android/{mod}")
        scanned_files = 0
        for path in sorted(mod_dir.rglob("*")):
            if not path.is_file() or "build" in path.parts or ".gradle" in path.parts:
                continue
            if path.suffix not in (".kt", ".kts"):
                continue
            scanned_files += 1
            txt = strip_kotlin_comments(path.read_text(encoding="utf-8", errors="replace"))
            assert "com.google.ai.edge.litertlm" not in txt, (
                f"Contract violation [F4]: `{mod}` file {path} leaks LiteRT-LM SDK."
            )
            assert ":ondevice-llm" not in txt, (
                f"Contract violation [F4]: `{mod}` file {path} must not depend on `:ondevice-llm`."
            )
        assert scanned_files >= 1, (
            f"Contract violation [F4]: Zero .kt/.kts files scanned under {mod_dir}"
        )


@pytest.mark.tier2
@pytest.mark.feature("F4")
def test_f04_seam_parameter_boundaries_nullable_system_prompt_max_tokens_and_runtime_adapter_decoupling(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    """Verify F4 LocalLlmEngine seam parameter boundaries (nullable systemPrompt: String?,
    explicit maxTokens: Int, backend-agnostic LocalModelConfig with zero Android Context /
    LiteRT-LM leakage, injectable LiteRtRuntimeAdapter seam, and null-safe idle cancelActiveGeneration)."""
    gradle_runner.ensure_full_android_verification()
    main_sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    stripped_main = {p: strip_kotlin_comments(t) for p, t in main_sources.items()}
    combined_main = "\n".join(stripped_main.values())

    # 1. Exact generateStream parameter boundary contract (PROJECT.md § 5.3)
    iface_texts = [t for t in stripped_main.values() if "interface LocalLlmEngine" in t]
    assert iface_texts, "Contract violation [F4]: `interface LocalLlmEngine` missing"
    iface_src = "\n".join(iface_texts)
    assert re.search(
        r"fun\s+generateStream\s*\(\s*prompt\s*:\s*String\s*,"
        r"\s*systemPrompt\s*:\s*String\?\s*(?:=\s*null\s*)?,"
        r"\s*maxTokens\s*:\s*Int\b[^)]*\)\s*:\s*Flow<\s*LocalStreamEvent\s*>",
        iface_src,
        re.DOTALL,
    ), (
        "Contract violation [F4]: `LocalLlmEngine.generateStream` must accept "
        "`(prompt: String, systemPrompt: String?, maxTokens: Int): Flow<LocalStreamEvent>`."
    )

    # 2. Backend-agnostic LocalModelConfig boundary (zero LiteRT-LM or android.content.Context leakage)
    cfg_files = [
        (p, t)
        for p, t in stripped_main.items()
        if re.search(r"\b(?:data\s+)?class\s+LocalModelConfig\b", t)
    ]
    assert cfg_files, "Contract violation [F4]: `LocalModelConfig` missing in :ondevice-llm/src/main"
    for cfg_path, cfg_txt in cfg_files:
        assert "com.google.ai.edge.litertlm" not in cfg_txt, (
            f"Contract violation [F4]: `LocalModelConfig` file {cfg_path} leaks LiteRT-LM SDK types."
        )
        assert "android.content.Context" not in cfg_txt, (
            f"Contract violation [F4]: `LocalModelConfig` file {cfg_path} leaks Android Context into seam config."
        )
        assert re.search(r"\b(?:modelPath|filePath|path)\s*:\s*String\b", cfg_txt), (
            f"Contract violation [F4]: `LocalModelConfig` in {cfg_path} missing String model path property."
        )

    # 3. Thin testable LiteRtRuntimeAdapter seam (PROJECT.md § 5.3)
    assert re.search(r"\binterface\s+[A-Za-z0-9_]*RuntimeAdapter\b", combined_main), (
        "Contract violation [F4]: `:ondevice-llm` must define a testable `LiteRtRuntimeAdapter` interface seam."
    )

    # 4. Null-safe idle cancelActiveGeneration() in LiteRtLmEngine
    engine_src = "\n".join(t for t in stripped_main.values() if "class LiteRtLmEngine" in t)
    assert re.search(
        r"override\s+suspend\s+fun\s+cancelActiveGeneration\s*\(\s*\)[\s\S]{0,400}(?:\?\.|==\s*null|!=\s*null)",
        engine_src,
    ), (
        "Contract violation [F4]: `LiteRtLmEngine.cancelActiveGeneration()` must be null-safe/idempotent when idle."
    )

    # 5. Verify :ondevice-llm tests exercise LocalModelConfig & generateStream through the seam and pass
    test_sources = android_static_inspector.read_module_sources("ondevice-llm", "test")
    combined_test = "\n".join(strip_kotlin_comments(t) for t in test_sources.values())
    assert "LocalModelConfig(" in combined_test and "generateStream(" in combined_test, (
        "Contract violation [F4]: `:ondevice-llm` unit tests must exercise `LocalModelConfig` and `generateStream` via the seam."
    )
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F4",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    assert summary.matching_testcases(r"(stream|generate|cancel|adapter|seam|config)"), (
        f"Contract violation [F4]: Expected passing seam execution tests; saw {[tc.name for tc in summary.testcases]}"
    )
