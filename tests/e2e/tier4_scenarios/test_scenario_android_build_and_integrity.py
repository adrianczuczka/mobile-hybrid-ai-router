"""Tier 4 Real-World E2E Scenarios — Module 5: Full Android Build, APK & KMP Integrity (S13-S15).

Exercises the complete headless Linux Android build & verification pipeline:
- S13: Full 4-module Gradle unit test verification (`:router-core`, `:telemetry`, `:ondevice-llm`, `:app`)
  + `:app:assembleDebug` APK packaging & signature verification.
- S14: Binary `aapt2` manifest/SDK/OpenCL/VNDK/permission verification + zero bundled weights +
  complete static architectural integrity audit (Maven mirror, LiteRT 0.18.0 pin, zero fake LLMs,
  zero Hilt, zero dead `TRIM_MEMORY_RUNNING_*`, `AppContainer` manual DI).
- S15: Pure-JVM KMP `:router-core` JAR Java-17 bytecode audit + live CLI smoke test + Gradle
  resolved classpath isolation + clean multi-module dependency graph (`LocalLlmEngine` / `AppContainer`).
"""

from __future__ import annotations

import pathlib
import re
import struct
import zipfile
from typing import Any

import pytest

from tests.e2e.harness import (
    FORBIDDEN_WEIGHT_EXTENSIONS,
    ROUTER_CLASSES,
    AndroidSourceContractInspector,
    ApkInspector,
    GradleRunner,
    KotlinRouterRunner,
    RouterCoreAdapter,
    parse_junit_xml_dir,
    require_path,
)


@pytest.mark.tier4
@pytest.mark.feature("F1")
@pytest.mark.feature("F2")
@pytest.mark.feature("F3")
@pytest.mark.feature("F8")
@pytest.mark.feature("F9")
@pytest.mark.feature("F19")
@pytest.mark.feature("F20")
@pytest.mark.feature("F21")
def test_scenario_s13_full_android_multimodule_gradle_verification_and_apk_assembly(
    gradle_runner: GradleRunner,
    apk_inspector: ApkInspector,
    android_dir: pathlib.Path,
) -> None:
    """S13: Full 4-module Gradle test + :app:assembleDebug verification with JUnit XML & signed debug APK audit."""
    gradle_runner.ensure_full_android_verification()

    junit_dirs = {
        "router-core": android_dir / "router-core" / "build" / "test-results" / "test",
        "telemetry": android_dir / "telemetry" / "build" / "test-results" / "testDebugUnitTest",
        "ondevice-llm": android_dir / "ondevice-llm" / "build" / "test-results" / "testDebugUnitTest",
        "app": android_dir / "app" / "build" / "test-results" / "testDebugUnitTest",
    }
    module_reports = {
        mod: parse_junit_xml_dir(res_dir, feature="F20") for mod, res_dir in junit_dirs.items()
    }

    for mod, report in module_reports.items():
        assert report.total_tests > 0, f"Module :{mod} executed 0 tests"
        assert report.failures == 0 and report.errors == 0 and report.skipped == 0, (
            f"Module :{mod} had JUnit failures/errors/skips: {report}"
        )
    aggregate_tests = sum(r.total_tests for r in module_reports.values())
    assert aggregate_tests >= 20, f"Expected >= 20 aggregate Android unit tests, got {aggregate_tests}"

    # Verify domain-specific test presence across all 4 modules
    domain_patterns = {
        "router-core": r"conformance|golden|router|pii|policy|classifier",
        "telemetry": r"battery|thermal|network|connectivity|memory|export|telemetry",
        "ondevice-llm": r"litert|engine|model|manager|fallback|sha",
        "app": r"orchestrator|sse|stream|deepen|cloudresearch|privacy",
    }
    for mod, pat in domain_patterns.items():
        matched = module_reports[mod].matching_testcases(pat)
        assert len(matched) >= 1, (
            f"Module :{mod} JUnit report missing domain tests matching `{pat}`"
        )

    # Debug APK packaging & signature verification
    apk_path = apk_inspector.resolve_apk()
    assert zipfile.is_zipfile(apk_path), f"Assembled APK is not a valid ZIP archive: {apk_path}"
    apk_size = apk_path.stat().st_size
    assert 100_000 < apk_size < 150_000_000, (
        f"Assembled debug APK size out of bounds ({apk_size} bytes); check packaging or accidental weights"
    )

    entries = apk_inspector.list_entries(apk_path)
    assert "AndroidManifest.xml" in entries
    assert any(e.endswith(".dex") for e in entries)
    assert "resources.arsc" in entries

    has_v1_sig = any(e.startswith("META-INF/") and e.endswith(".SF") for e in entries) and any(
        e.startswith("META-INF/") and e.endswith((".RSA", ".DSA", ".EC")) for e in entries
    )
    has_v2_v3_sig = b"APK Sig Block 42" in apk_path.read_bytes()
    assert has_v1_sig or has_v2_v3_sig, (
        f"Debug APK {apk_path} contains neither JAR v1 nor APK Signature Scheme v2/v3 signing block"
    )


@pytest.mark.tier4
@pytest.mark.feature("F2")
@pytest.mark.feature("F3")
@pytest.mark.feature("F4")
@pytest.mark.feature("F9")
@pytest.mark.feature("F20")
def test_scenario_s14_compiled_apk_manifest_and_architectural_integrity_audit(
    gradle_runner: GradleRunner,
    apk_inspector: ApkInspector,
    android_static_inspector: AndroidSourceContractInspector,
) -> None:
    """S14: Binary aapt2 APK manifest audit + zero bundled weights + complete static architectural integrity report."""
    gradle_runner.ensure_full_android_verification()

    badging = apk_inspector.dump_badging()
    xmltree = apk_inspector.dump_manifest_xmltree()
    apk_entries = apk_inspector.list_entries()
    permissions = apk_inspector.parse_permissions()

    sdk_versions = ApkInspector.parse_sdk_versions_from_badging(badging)
    native_libs = ApkInspector.parse_uses_native_libraries_from_xmltree(xmltree)

    apk_weights = [
        e
        for e in apk_entries
        if e.lower().endswith(FORBIDDEN_WEIGHT_EXTENSIONS)
        or (e.lower().startswith(("assets/", "res/raw/")) and e.lower().endswith(".bin"))
    ]

    app_sources = android_static_inspector.read_module_sources("app", "main", strip_comments=True)
    combined_app_src = "\n".join(app_sources.values())

    arch_audit: dict[str, Any] = {
        "sdk_versions": sdk_versions,
        "native_libs": native_libs,
        "has_launcher": (
            "launchable-activity:" in badging
            and "android.intent.action.MAIN" in xmltree
            and "android.intent.category.LAUNCHER" in xmltree
        ),
        "has_network_perms": (
            "android.permission.INTERNET" in permissions
            and "android.permission.ACCESS_NETWORK_STATE" in permissions
        ),
        "apk_weights": apk_weights,
        "assets_weights": android_static_inspector.check_assets_model_weights(),
        "repo_order": android_static_inspector.check_settings_gradle_repo_order(),
        "litert_pin": android_static_inspector.check_litert_dependency_pin(),
        "fake_llms": android_static_inspector.find_fake_llm_patterns_in_main(),
        "hilt_refs": android_static_inspector.find_hilt_references(),
        "dead_trim": android_static_inspector.find_dead_trim_memory_usage(),
        "ondevice_guards": android_static_inspector.check_ondevice_lifecycle_guards(),
        "has_manual_app_container": bool(re.search(r"\bclass\s+AppContainer\b|\bAppContainer\b", combined_app_src)),
    }

    assert arch_audit["sdk_versions"] == {"minSdk": 24, "targetSdk": 35, "compileSdk": 35}
    assert arch_audit["native_libs"].get("libOpenCL.so") is False
    assert arch_audit["native_libs"].get("libvndksupport.so") is False
    assert arch_audit["has_launcher"] is True
    assert arch_audit["has_network_perms"] is True
    assert arch_audit["apk_weights"] == [] and arch_audit["assets_weights"] == []
    assert "pluginManagement" in arch_audit["repo_order"]
    assert "dependencyResolutionManagement" in arch_audit["repo_order"]
    assert arch_audit["litert_pin"]["has_0_18_0_pin"] is True and arch_audit["litert_pin"]["banned_hits"] == []
    assert arch_audit["fake_llms"] == []
    assert arch_audit["hilt_refs"] == []
    assert arch_audit["dead_trim"] == []
    for guard_key in (
        "has_local_llm_engine",
        "has_litert_engine",
        "has_mutex",
        "has_cancel_process",
        "has_filesdir_models",
        "has_sha256",
    ):
        assert arch_audit["ondevice_guards"][guard_key] is True, (
            f"Missing :ondevice-llm architectural guard `{guard_key}`"
        )
    assert arch_audit["has_manual_app_container"] is True


@pytest.mark.tier4
@pytest.mark.feature("F4")
@pytest.mark.feature("F6")
@pytest.mark.feature("F20")
@pytest.mark.feature("F21")
def test_scenario_s15_kmp_router_core_pure_jvm_jar_and_clean_dependency_graph(
    router_adapter: RouterCoreAdapter,
    gradle_runner: GradleRunner,
    kotlin_router_runner: KotlinRouterRunner,
    android_static_inspector: AndroidSourceContractInspector,
    android_dir: pathlib.Path,
    healthy_device_context: dict[str, Any],
) -> None:
    """S15: Standalone pure-JVM :router-core JAR Java-17 audit, live JVM CLI smoke, classpath isolation, and clean DI graph."""
    # 1. Build standalone :router-core JAR & audit Java 17 bytecode + zero Android refs
    jar_res = gradle_runner.run_tasks(":router-core:jar", use_cache=True, timeout=300.0)
    assert jar_res.returncode == 0, f":router-core:jar failed:\n{jar_res.stderr[-1500:]}"

    libs_dir = android_dir / "router-core" / "build" / "libs"
    jars = [
        p
        for p in sorted(libs_dir.glob("*.jar"))
        if not p.name.endswith(("-sources.jar", "-javadoc.jar"))
    ]
    assert jars, f"No compiled :router-core JAR found under {libs_dir}"

    class_names: list[str] = []
    bytecode_violations: list[str] = []
    with zipfile.ZipFile(jars[0], "r") as zf:
        for entry in zf.namelist():
            if not entry.endswith(".class"):
                continue
            class_names.append(entry)
            raw = zf.read(entry)
            if raw[:4] != b"\xca\xfe\xba\xbe":
                bytecode_violations.append(f"{entry}: invalid classfile magic")
                continue
            major_ver = struct.unpack(">H", raw[6:8])[0]
            if major_ver > 61:
                bytecode_violations.append(f"{entry}: bytecode major {major_ver} > 61 (Java 17)")
            for bad_desc in (b"Landroid/", b"Landroidx/", b"Lcom/google/android/", b"Lcom/google/ai/edge/litertlm/"):
                if bad_desc in raw:
                    bytecode_violations.append(f"{entry}: contains forbidden descriptor {bad_desc!r}")

    assert not bytecode_violations, "Pure-JVM :router-core JAR bytecode violations:\n" + "\n".join(bytecode_violations)
    joined_classes = "\n".join(class_names)
    for component_rx in (
        r"Pii(?:Detector|Redactor|Scanner)",
        r"MlRouterClassifier",
        r"RoutingPolicyEngine",
        r"CascadeEvaluator",
        r"CostLatencyEstimator",
        r"RouterCliMain",
    ):
        assert re.search(component_rx, joined_classes), (
            f"Compiled :router-core JAR missing expected core class `{component_rx}`"
        )

    # Live pure-JVM smoke routing request using a calibrated low-p_cloud prompt + Python parity check
    smoke_prompt, py_smoke = router_adapter.find_prompt_in_p_cloud_band(0.0, 0.35)
    assert py_smoke["target"] == "LOCAL"
    smoke = kotlin_router_runner.run_single(
        smoke_prompt,
        privacy_mode="strict_local",
        device_context=healthy_device_context,
    )
    assert smoke["target"] == "LOCAL"
    assert smoke["target"] == py_smoke["target"]
    assert abs(sum(float(smoke["probabilities"][c]) for c in ROUTER_CLASSES) - 1.0) <= 1e-6
    for cls in ROUTER_CLASSES:
        assert abs(float(smoke["probabilities"][cls]) - float(py_smoke["probabilities"][cls])) <= 1e-6
    assert abs(float(smoke["p_cloud"]) - float(py_smoke["p_cloud"])) <= 1e-6

    # 2. Gradle resolved classpath isolation audit for compileClasspath & runtimeClasspath
    classpath_outputs = {
        cfg: gradle_runner.run_tasks(
            ":router-core:dependencies",
            extra_args=("--configuration", cfg),
            use_cache=True,
            timeout=240.0,
        )
        for cfg in ("compileClasspath", "runtimeClasspath")
    }
    forbidden_cp_tokens = ("com.android.", "androidx.", "com.google.android.", "android.jar", "litertlm")
    for cfg, res in classpath_outputs.items():
        assert res.returncode == 0, f":router-core:dependencies --configuration {cfg} failed"
        cp_low = res.stdout.lower()
        leaks = [tok for tok in forbidden_cp_tokens if tok in cp_low]
        assert not leaks, f":router-core {cfg} leaked Android/LiteRT dependencies: {leaks}"

    # 3. Multi-module clean dependency graph & LocalLlmEngine / AppContainer DI boundary audit
    rc_build = android_static_inspector.strip_config_comments(
        require_path(
            android_dir / "router-core" / "build.gradle.kts", "F21", "router-core/build.gradle.kts"
        ).read_text(encoding="utf-8"),
        ".kts",
    )
    rc_src = "\n".join(
        android_static_inspector.read_module_sources("router-core", "main", strip_comments=True).values()
    )
    tel_build = android_static_inspector.strip_config_comments(
        require_path(
            android_dir / "telemetry" / "build.gradle.kts", "F9", "telemetry/build.gradle.kts"
        ).read_text(encoding="utf-8"),
        ".kts",
    )
    tel_src = "\n".join(
        android_static_inspector.read_module_sources("telemetry", "main", strip_comments=True).values()
    )
    app_sources = android_static_inspector.read_module_sources("app", "main", strip_comments=True)

    graph_report = {
        "router_core_android_imports": android_static_inspector.find_android_imports_in_router_core(),
        "router_core_litert_bleed": (
            "ondevice-llm" in rc_build
            or "com.google.ai.edge.litertlm" in rc_build
            or "com.google.ai.edge.litertlm" in rc_src
            or ":ondevice-llm" in rc_src
        ),
        "telemetry_litert_bleed": (
            "ondevice-llm" in tel_build
            or "com.google.ai.edge.litertlm" in tel_build
            or "com.google.ai.edge.litertlm" in tel_src
            or ":ondevice-llm" in tel_src
        ),
        "app_direct_sdk_imports": [
            str(p) for p, txt in app_sources.items() if "import com.google.ai.edge.litertlm" in txt
        ],
        "ui_or_orch_direct_litert_engine": [
            str(p)
            for p, txt in app_sources.items()
            if ("@Composable" in txt or "HybridQueryOrchestrator" in p.name)
            and "AppContainer" not in p.name
            and "LiteRtLmEngine" in txt
        ],
        "app_container_files": [p for p, txt in app_sources.items() if "AppContainer" in p.name or "class AppContainer" in txt],
        "hilt_refs": android_static_inspector.find_hilt_references(),
    }

    assert graph_report["router_core_android_imports"] == []
    assert graph_report["router_core_litert_bleed"] is False
    assert graph_report["telemetry_litert_bleed"] is False
    assert graph_report["app_direct_sdk_imports"] == []
    assert graph_report["ui_or_orch_direct_litert_engine"] == []
    assert len(graph_report["app_container_files"]) >= 1
    assert graph_report["hilt_refs"] == []
