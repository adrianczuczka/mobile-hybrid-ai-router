"""Tier 1 Feature Coverage Tests: F1 (Hybrid Routing) through F4 (Pluggable LocalLlmEngine Seam).

21 opaque-box happy-path contract tests:
- F1: 6 tests
- F2: 5 tests
- F3: 5 tests
- F4: 5 tests
"""

from __future__ import annotations

import pathlib
import re
from typing import Any

import pytest

from tests.e2e.harness import (
    AndroidSourceContractInspector,
    ApkInspector,
    GradleRunner,
    HttpSseClient,
    LiveBackendProcess,
    MockOpenAIServer,
    MockSearchAndSsrfServer,
    RouterCoreAdapter,
    extract_route_fields,
    load_json,
    parse_junit_xml_dir,
    require_path,
    validate_json_with_schema,
)

# =============================================================================
# Feature F1: Hybrid On-Device + Cloud Query Routing (6 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_f01_simple_local_transform_routes_local_with_zero_cloud_cost(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
    shared_dir: pathlib.Path,
) -> None:
    pricing_path = require_path(
        shared_dir / "router_model" / "pricing_v1.json",
        "F1",
        "shared/router_model/pricing_v1.json",
    )
    pricing = load_json(pricing_path)
    assert pricing, "pricing_v1.json must be non-empty"

    prompt = (
        "Summarize this release note into 3 crisp bullet points: "
        "The app now supports dark mode, faster startup, and lower memory usage."
    )
    decision = router_adapter.route(
        prompt,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        enable_cascade=True,
    )

    assert decision["target"] == "LOCAL"
    assert decision["primary_reason"] == "LOCAL_TRANSFORM"
    assert decision["p_cloud"] <= 0.38
    probs = decision["probabilities"]
    assert len(probs) == 4
    assert abs(sum(probs.values()) - 1.0) <= 1e-6
    cost = (
        decision["estimated_cost_usd"]
        if decision["estimated_cost_usd"] is not None
        else router_adapter.estimate_cost("local/on-device", 64, 64)["total_cost_usd"]
    )
    assert cost == 0.0
    assert decision["router_latency_ms"] is not None
    assert 0.0 <= decision["router_latency_ms"] < 20.0


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_f01_static_simple_qa_routes_local(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = "Define idempotency in HTTP REST APIs in two simple sentences."
    decision = router_adapter.route(
        prompt,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        enable_cascade=True,
    )

    assert decision["target"] == "LOCAL"
    assert decision["primary_reason"] in ("LOCAL_SIMPLE_QA", "LOCAL_TRANSFORM")
    assert decision["p_cloud"] <= 0.38
    probs = decision["probabilities"]
    local_mass = probs["LOCAL_SIMPLE_QA"] + probs["LOCAL_TRANSFORM"]
    assert local_mass >= 0.62
    if decision["estimated_cost_usd"] is not None:
        assert decision["estimated_cost_usd"] == 0.0


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_f01_freshness_query_escalates_to_cloud(
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
) -> None:
    prompt = (
        "What is the latest stable Android Studio release version and "
        "breaking tech news from today in 2026?"
    )
    decision = router_adapter.route(
        prompt,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
        enable_cascade=True,
    )

    assert decision["target"] == "CLOUD"
    assert decision["primary_reason"] == "CLOUD_FRESHNESS_NEEDED"
    assert decision["p_cloud"] >= 0.62
    probs = decision["probabilities"]
    assert probs["CLOUD_FRESHNESS"] >= probs["CLOUD_COMPLEX_RESEARCH"]
    if decision["estimated_cost_usd"] is not None:
        assert decision["estimated_cost_usd"] > 0.0


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_f01_complex_multi_step_research_escalates_to_cloud_with_cited_report(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    healthy_device_context: dict[str, Any],
) -> None:
    backend, mock_openai, _mock_search = clean_backend_mocks
    mock_openai.config.answer_text = (
        "LiteRT-LM targets NPU and GPU acceleration on Android [1], "
        "whereas hybrid routers escalate multi-step comparisons for cited reports [2]."
    )
    prompt = (
        "Compare LiteRT-LM, llama.cpp, and ML Kit Gemini Nano architecture trade-offs "
        "for Android edge LLM inference, evaluate latency vs RAM benchmarks, and "
        "provide a cited report with sources."
    )

    explain_resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/route/explain",
        body={
            "query": prompt,
            "privacy_mode": "strict_local",
            "device_context": healthy_device_context,
            "enable_cascade": True,
        },
    )
    assert explain_resp.status == 200, f"Unexpected explain status: {explain_resp.raw_body!r}"
    explain = extract_route_fields(explain_resp.json_body)
    assert explain["target"] == "CLOUD"
    assert explain["primary_reason"] == "CLOUD_COMPLEX_RESEARCH"
    assert explain["p_cloud"] >= 0.62

    research_resp = http_client.request_json(
        "POST",
        f"{backend.base_url}/v1/research",
        body={"query": prompt},
    )
    assert research_resp.status == 200, f"Unexpected research status: {research_resp.raw_body!r}"
    assert research_resp.headers.get("x-request-id")
    body = research_resp.json_body
    assert isinstance(body, dict)
    assert body["answer"] and "[1]" in body["answer"]
    assert isinstance(body["citations"], list) and len(body["citations"]) >= 1
    assert body["usage"]["total_cost_usd"] > 0.0
    assert body["timing"]["total_ms"] > 0.0


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_f01_route_explain_endpoint_matches_local_router_decision_and_schema(
    clean_backend_mocks: tuple[LiveBackendProcess, MockOpenAIServer, MockSearchAndSsrfServer],
    http_client: HttpSseClient,
    router_adapter: RouterCoreAdapter,
    healthy_device_context: dict[str, Any],
    shared_dir: pathlib.Path,
) -> None:
    backend, _, _ = clean_backend_mocks
    schemas_dir = require_path(shared_dir / "schemas", "F1", "shared/schemas directory")
    decision_schemas = sorted(schemas_dir.glob("*decision*.json")) + sorted(
        schemas_dir.glob("*route*.json")
    )
    assert decision_schemas, f"No route/decision JSON Schema found under {schemas_dir}"

    prompts = [
        "Summarize these meeting notes in two sentences: Launch moved to Friday.",
        "Explain what a hash table collision is in plain language.",
        "What is the latest breaking AI news and stock price today in 2026?",
        "Compare LiteRT-LM vs llama.cpp architecture trade-offs and cite benchmark sources.",
    ]
    for prompt in prompts:
        local_dec = router_adapter.route(
            prompt,
            privacy_mode="strict_local",
            device_context=healthy_device_context,
            enable_cascade=True,
        )
        resp = http_client.request_json(
            "POST",
            f"{backend.base_url}/v1/route/explain",
            body={
                "query": prompt,
                "privacy_mode": "strict_local",
                "device_context": healthy_device_context,
                "enable_cascade": True,
            },
        )
        assert resp.status == 200, f"/v1/route/explain failed: {resp.raw_body!r}"
        assert resp.headers.get("x-request-id")
        http_dec = extract_route_fields(resp.json_body)
        assert isinstance(http_dec["top_features"], list) and len(http_dec["top_features"]) >= 1
        assert http_dec["pii_scan"] is not None
        assert http_dec["router_latency_ms"] is not None and http_dec["router_latency_ms"] >= 0.0
        assert http_dec["target"] == local_dec["target"]
        assert http_dec["primary_reason"] == local_dec["primary_reason"]
        assert abs(http_dec["p_cloud"] - local_dec["p_cloud"]) <= 1e-6

        # Validate raw decision payload against decision schema if matching schema exists
        for schema_path in decision_schemas:
            if "decision" in schema_path.name.lower():
                candidate = (
                    resp.json_body.get("decision")
                    if isinstance(resp.json_body, dict)
                    and isinstance(resp.json_body.get("decision"), dict)
                    else resp.json_body
                )
                validate_json_with_schema(candidate, schema_path, feature="F1")
                break


@pytest.mark.tier1
@pytest.mark.feature("F1")
def test_f01_android_hybrid_orchestrator_routing_tests_pass_under_gradle(
    gradle_runner: GradleRunner,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    summary = parse_junit_xml_dir(
        android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
        feature="F1",
    )
    assert summary.total_tests >= 3
    assert summary.failures == 0
    assert summary.errors == 0
    assert summary.skipped == 0
    matches = summary.matching_testcases(r"(orchestrat|hybrid|route|local.*cloud)")
    assert matches, (
        "Contract violation [F1]: Expected at least one passing Android `:app` test "
        f"covering hybrid routing/orchestrator; saw {[tc.name for tc in summary.testcases]}"
    )


# =============================================================================
# Feature F2: True Android On-Device LLM Runtime (`LiteRtLmEngine`) (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_f02_ondevice_llm_pins_litertlm_0_18_0_and_excludes_deprecated_mediapipe(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    android_static_inspector.check_settings_gradle_repo_order()
    pin_info = android_static_inspector.check_litert_dependency_pin()
    assert pin_info["has_0_18_0_pin"], (
        "Contract violation [F2]: `com.google.ai.edge.litertlm:litertlm-android:0.18.0` "
        "must be pinned in android/ondevice-llm/build.gradle.kts."
    )
    assert not pin_info["banned_hits"], (
        f"Contract violation [F2]: Forbidden deprecated MediaPipe or buggy 0.19.1 references found: "
        f"{pin_info['banned_hits']}"
    )

    deps_res = gradle_runner.run_tasks(
        ":ondevice-llm:dependencies",
        extra_args=("--configuration", "debugRuntimeClasspath"),
        use_cache=True,
        timeout=240.0,
    )
    assert deps_res.returncode == 0, f"Gradle dependency graph failed:\n{deps_res.stderr[-1500:]}"
    assert "com.google.ai.edge.litertlm:litertlm-android:0.18.0" in deps_res.stdout, (
        "Contract violation [F2]: Resolved `:ondevice-llm` debugRuntimeClasspath does not include "
        "`com.google.ai.edge.litertlm:litertlm-android:0.18.0`."
    )
    assert "tasks-genai" not in deps_res.stdout
    assert "litertlm-android:0.19.1" not in deps_res.stdout


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_f02_compiled_apk_manifest_declares_opencl_and_vndk_native_libraries(
    gradle_runner: GradleRunner,
    apk_inspector: ApkInspector,
) -> None:
    gradle_runner.ensure_full_android_verification()
    native_libs = apk_inspector.parse_uses_native_libraries()
    assert "libvndksupport.so" in native_libs, (
        f"Contract violation [F2]: Compiled APK AndroidManifest.xml missing "
        f"`uses-native-library` for `libvndksupport.so`; found {native_libs}"
    )
    assert "libOpenCL.so" in native_libs, (
        f"Contract violation [F2]: Compiled APK AndroidManifest.xml missing "
        f"`uses-native-library` for `libOpenCL.so`; found {native_libs}"
    )
    assert native_libs["libvndksupport.so"] is False
    assert native_libs["libOpenCL.so"] is False


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_f02_litertlm_engine_streaming_and_lifecycle_tests_pass_under_gradle(
    gradle_runner: GradleRunner,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F2",
    )
    assert summary.total_tests >= 5
    assert summary.failures == 0
    assert summary.errors == 0
    assert summary.skipped == 0
    matches = summary.matching_testcases(r"(litert|engine|stream|lifecycle|load|unload)")
    assert matches, (
        "Contract violation [F2]: Expected passing `:ondevice-llm` tests covering "
        f"LiteRtLmEngine streaming & lifecycle; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_f02_production_adapter_binds_real_litertlm_sdk_with_single_thread_and_mutex(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    guards = android_static_inspector.check_ondevice_lifecycle_guards()
    assert guards["has_litert_engine"], "Missing `LiteRtLmEngine` class in :ondevice-llm src/main"
    assert guards["imports_litert_sdk"], "Production :ondevice-llm must bind real `com.google.ai.edge.litertlm` SDK"
    assert guards["has_mutex"], "LiteRtLmEngine must serialize Engine/Conversation access with `Mutex`"
    assert guards["has_single_thread_executor"], (
        "LiteRtLmEngine must own a dedicated single-thread executor/dispatcher"
    )
    assert guards["has_cancel_process"], "LiteRtLmEngine must invoke `cancelProcess()` on cancellation"
    assert guards["has_gpu_and_cpu_backends"], "LiteRtLmEngine must support GPU and CPU backends"


@pytest.mark.tier1
@pytest.mark.feature("F2")
def test_f02_android_toolchain_versions_match_sdk35_kotlin24_gradle813(
    gradle_runner: GradleRunner,
    apk_inspector: ApkInspector,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    gradle_runner.ensure_full_android_verification()
    info = android_static_inspector.check_toolchain_versions()
    assert "gradle-8.14.9-" in info["gradle_wrapper"], (
        "Gradle wrapper must pin patched version 8.14.9 (GHSA-586q-8676-p43g)"
    )
    assert "8.13.2" in info["combined_gradle"], "AGP must pin 8.13.2"
    assert "2.4.21" in info["combined_gradle"], "Kotlin must pin 2.4.21"
    assert "35.0.0" in info["combined_gradle"], "buildToolsVersion must pin 35.0.0"
    assert (
        "VERSION_17" in info["combined_gradle"]
        or "JVM_17" in info["combined_gradle"]
        or 'jvmTarget = "17"' in info["combined_gradle"]
    ), "Android modules must target Java 17 bytecode"

    sdks = apk_inspector.parse_sdk_versions()
    assert sdks["minSdk"] == 24, f"Expected minSdk=24, got {sdks}"
    assert sdks["targetSdk"] == 35, f"Expected targetSdk=35, got {sdks}"
    if sdks["compileSdk"] is not None:
        assert sdks["compileSdk"] == 35, f"Expected compileSdk=35, got {sdks}"


# =============================================================================
# Feature F3: External Model Lifecycle & Download/Sideload Manager (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_f03_apk_assets_contain_zero_bundled_llm_weights(
    gradle_runner: GradleRunner,
    apk_inspector: ApkInspector,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    gradle_runner.ensure_full_android_verification()
    apk_path = apk_inspector.resolve_apk()
    bundled = apk_inspector.find_bundled_weight_files(apk_path)
    assert not bundled, f"Contract violation [F3]: Bundled weight files found in APK: {bundled}"
    source_assets = android_static_inspector.check_assets_model_weights()
    assert not source_assets, (
        f"Contract violation [F3]: Model weight files committed under android/*/src/main/assets/: {source_assets}"
    )
    assert apk_path.stat().st_size < 150 * 1024 * 1024, (
        f"Contract violation [F3]: APK size ({apk_path.stat().st_size} bytes) exceeds 150 MB sanity ceiling."
    )


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_f03_model_catalog_and_manager_gradle_tests_pass(
    gradle_runner: GradleRunner,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F3",
    )
    assert summary.failures == 0
    assert summary.errors == 0
    assert summary.skipped == 0
    matches = summary.matching_testcases(r"(modelmanager|modelcatalog|catalog|download|sha|sideload)")
    assert matches, (
        "Contract violation [F3]: Expected passing `:ondevice-llm` unit tests for "
        f"ModelManager/ModelCatalog; saw {[tc.name for tc in summary.testcases]}"
    )


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_f03_model_manager_stores_in_filesdir_models_and_configures_warm_cachedir(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    guards = android_static_inspector.check_ondevice_lifecycle_guards()
    assert guards["has_model_manager"], "Missing `ModelManager` in :ondevice-llm src/main"
    assert guards["has_filesdir_models"], "ModelManager must store `.litertlm` files in `filesDir/models/`"
    assert guards["has_cachedir"], "LiteRT-LM configuration must wire Android `cacheDir` for warm cache"

    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    combined = "\n".join(sources.values())
    assert not re.search(r"assets\.open\s*\([^)]*litertlm", combined, re.IGNORECASE), (
        "Contract violation [F3]: ModelManager must never load `.litertlm` weights from APK assets."
    )


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_f03_model_catalog_declares_litertlm_profiles_with_sha256_and_ram_metadata(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    catalog_texts = [
        txt for path, txt in sources.items() if "ModelCatalog" in path.name or "ModelCatalog" in txt
    ]
    assert catalog_texts, "Contract violation [F3]: `ModelCatalog` missing in android/ondevice-llm/src/main"
    combined = "\n".join(catalog_texts)
    assert ".litertlm" in combined, "ModelCatalog must declare at least one `.litertlm` model profile"
    assert re.search(r"sha256", combined, re.IGNORECASE), "ModelCatalog profile must declare SHA-256 checksum metadata"
    assert re.search(r"(minRam|min_ram|ramMb|requiredRam)", combined, re.IGNORECASE), (
        "ModelCatalog profile must declare minimum RAM requirement metadata"
    )
    assert re.search(r"(downloadUrl|url|https://)", combined, re.IGNORECASE), (
        "ModelCatalog profile must declare a download URL"
    )
    assert re.search(r"(sizeBytes|bytes|fileSize)", combined, re.IGNORECASE), (
        "ModelCatalog profile must declare expected byte size"
    )


@pytest.mark.tier1
@pytest.mark.feature("F3")
def test_f03_sideload_registration_supports_local_litertlm_file_path(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    combined = "\n".join(sources.values())
    assert re.search(r"\bfun\s+[A-Za-z0-9_]*(?:sideload|register|import)[A-Za-z0-9_]*\s*\(", combined, re.IGNORECASE), (
        "Contract violation [F3]: `ModelManager` must expose a sideload / local file registration method."
    )
    summary = parse_junit_xml_dir(
        android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        feature="F3",
    )
    assert summary.failures == 0 and summary.errors == 0 and summary.skipped == 0
    matches = summary.matching_testcases(r"(sideload|local.*file|register|import)")
    assert matches, (
        "Contract violation [F3]: Expected passing `:ondevice-llm` test verifying sideload registration; "
        f"saw {[tc.name for tc in summary.testcases]}"
    )


# =============================================================================
# Feature F4: Pluggable `LocalLlmEngine` Seam (5 tests)
# =============================================================================


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_f04_local_llm_engine_interface_exposes_exact_contract_members(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    gradle_runner.ensure_full_android_verification()
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    iface_files = [
        txt for txt in sources.values() if "interface LocalLlmEngine" in txt
    ]
    assert iface_files, "Contract violation [F4]: `interface LocalLlmEngine` missing in :ondevice-llm src/main"
    iface_text = "\n".join(iface_files)
    assert re.search(r"val\s+availability\s*:\s*StateFlow<\s*EngineState\s*>", iface_text)
    assert re.search(r"suspend\s+fun\s+loadModel\s*\([^)]*LocalModelConfig[^)]*\)\s*:\s*Result<\s*Unit\s*>", iface_text)
    assert re.search(r"fun\s+generateStream\s*\([^)]*\)\s*:\s*Flow<\s*LocalStreamEvent\s*>", iface_text)
    assert re.search(r"suspend\s+fun\s+cancelActiveGeneration\s*\(\s*\)", iface_text)
    assert re.search(r"suspend\s+fun\s+unload\s*\(\s*\)", iface_text)


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_f04_litertlm_engine_implements_seam_without_sdk_type_leakage(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    litert_files = [txt for txt in sources.values() if "class LiteRtLmEngine" in txt]
    assert litert_files, "Missing `class LiteRtLmEngine`"
    assert any(
        re.search(r"class\s+LiteRtLmEngine[\s\S]*?:\s*[^{]*\bLocalLlmEngine\b", txt)
        for txt in litert_files
    ), "Contract violation [F4]: `LiteRtLmEngine` must implement `LocalLlmEngine`"

    for path, txt in sources.items():
        if any(
            decl in txt
            for decl in (
                "interface LocalLlmEngine",
                "sealed interface EngineState",
                "sealed class EngineState",
                "data class LocalModelConfig",
                "sealed interface LocalStreamEvent",
                "sealed class LocalStreamEvent",
            )
        ):
            assert "com.google.ai.edge.litertlm" not in txt, (
                f"Contract violation [F4]: Public seam file {path} leaks `com.google.ai.edge.litertlm` SDK types!"
            )


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_f04_app_ui_and_orchestrator_depend_on_local_llm_engine_abstraction(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    gradle_runner.ensure_full_android_verification()
    app_sources = android_static_inspector.read_module_sources("app", "main")
    assert any("LocalLlmEngine" in txt for txt in app_sources.values()), (
        "Contract violation [F4]: `:app` must consume the `LocalLlmEngine` seam."
    )
    for path, txt in app_sources.items():
        assert "com.google.ai.edge.litertlm" not in txt, (
            f"Contract violation [F4]: `:app` source {path} directly imports LiteRT-LM SDK instead of using :ondevice-llm seam."
        )
        if "AppContainer" not in path.name and "AppContainer" not in txt:
            assert "LiteRtLmEngine(" not in txt, (
                f"Contract violation [F4]: Concrete `LiteRtLmEngine` construction in {path} should be confined to `AppContainer`."
            )


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_f04_zero_fake_or_canned_llm_implementations_in_production_src_main(
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    violations = android_static_inspector.find_fake_llm_patterns_in_main()
    assert not violations, (
        f"Contract violation [F4]: Banned fake/stub/canned LLM classes found in src/main/: {violations}"
    )

    ondevice_sources = android_static_inspector.read_module_sources("ondevice-llm", "main")
    impl_classes: list[str] = []
    for path, txt in ondevice_sources.items():
        for m in re.finditer(r"class\s+([A-Za-z0-9_]+)[\s\S]{0,200}?:\s*[^{]*\bLocalLlmEngine\b", txt):
            impl_classes.append(f"{path.name}:{m.group(1)}")
    assert impl_classes, "Expected `LiteRtLmEngine` implementation of `LocalLlmEngine` in src/main/"
    for entry in impl_classes:
        cls_name = entry.split(":", 1)[1].lower()
        assert not any(bad in cls_name for bad in ("fake", "mock", "stub", "dummy", "canned", "simulated")), (
            f"Contract violation [F4]: Suspicious fake production LocalLlmEngine class: {entry}"
        )


@pytest.mark.tier1
@pytest.mark.feature("F4")
def test_f04_test_doubles_live_exclusively_in_src_test_and_pass_gradle_tests(
    gradle_runner: GradleRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
) -> None:
    gradle_runner.ensure_full_android_verification()
    assert not android_static_inspector.find_fake_llm_patterns_in_main()

    ondevice_tests = android_static_inspector.read_module_sources("ondevice-llm", "test")
    app_tests = android_static_inspector.read_module_sources("app", "test")
    combined_test_src = "\n".join(list(ondevice_tests.values()) + list(app_tests.values()))
    assert (
        "LocalLlmEngine" in combined_test_src or "LiteRtRuntimeAdapter" in combined_test_src
    ), "Expected test doubles for `LocalLlmEngine` / `LiteRtRuntimeAdapter` under `src/test/`"

    for mod in ("ondevice-llm", "app"):
        summary = parse_junit_xml_dir(
            android_dir / mod / "build" / "test-results" / "testDebugUnitTest",
            feature="F4",
        )
        assert summary.total_tests > 0
        assert summary.failures == 0
        assert summary.errors == 0
        assert summary.skipped == 0
