package com.hybridai.router.app

import android.content.Context
import android.content.pm.PackageManager
import android.net.ConnectivityManager
import androidx.test.core.app.ApplicationProvider
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.RoutingTarget
import com.hybridai.router.ondevice.LiteRtLmEngine
import com.hybridai.router.ondevice.LlamaCppJniEngine
import com.hybridai.router.ondevice.LocalEngineRuntimeKind
import com.hybridai.router.ondevice.OpenAiCompatLocalLlmEngine
import com.hybridai.router.ondevice.SwitchableLocalLlmEngine
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class AppAssetsAndContainerTest {

    @Test
    fun bundledAssetsLoadRealHybridRouterEngineWithSha256AndZeroBinaryWeights() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val engine = AppContainer.loadRouterEngineFromAssets(context)

        assertEquals("hybrid-router-multinomial-v1", engine.model.modelId)

        val healthy = DeviceContext.defaultHealthy()
        val localDecision = engine.route(
            query = "Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint.",
            privacyMode = PrivacyMode.STRICT_LOCAL,
            deviceContext = healthy,
        )
        assertEquals(RoutingTarget.LOCAL, localDecision.target)

        val cloudDecision = engine.route(
            query = "Compare Google Cloud Spanner, CockroachDB, and Amazon Aurora DSQL for globally distributed financial workloads with citations.",
            privacyMode = PrivacyMode.STRICT_LOCAL,
            deviceContext = healthy,
        )
        assertEquals(RoutingTarget.CLOUD, cloudDecision.target)

        // Walk all bundled assets and verify zero binary model weights are packaged in APK assets.
        val allAssetPaths = mutableListOf<String>()
        fun walk(prefix: String) {
            val entries = context.assets.list(prefix) ?: return
            for (entry in entries) {
                val fullPath = if (prefix.isEmpty()) entry else "$prefix/$entry"
                val children = context.assets.list(fullPath)
                if (!children.isNullOrEmpty()) {
                    walk(fullPath)
                } else {
                    allAssetPaths.add(fullPath)
                }
            }
        }
        walk("")

        val routerAssets = allAssetPaths.filter { it.startsWith("router_model/") }.toSet()
        assertEquals(
            setOf(
                "router_model/router_model_v1.json",
                "router_model/pii_rules_v1.json",
                "router_model/policy_defaults_v1.json",
                "router_model/pricing_v1.json",
            ),
            routerAssets,
        )

        val forbiddenExtensions = listOf(".litertlm", ".gguf", ".tflite", ".task", ".onnx", ".safetensors")
        val forbiddenAssets = allAssetPaths.filter { path ->
            forbiddenExtensions.any { ext -> path.endsWith(ext, ignoreCase = true) }
        }
        assertTrue("Forbidden bundled weights found in APK assets: $forbiddenAssets", forbiddenAssets.isEmpty())
    }

    @Test
    fun appContainerWiresProductionLiteRtLmEngineAndShutsDownCleanly() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val container = AppContainer.create(context)
        try {
            val switchable = container.localLlmEngine as? SwitchableLocalLlmEngine
            assertNotNull("AppContainer must wire SwitchableLocalLlmEngine", switchable)
            assertTrue(
                "SwitchableLocalLlmEngine must include production LiteRtLmEngine",
                switchable!!.engineFor(LocalEngineRuntimeKind.LITERT_LM) is LiteRtLmEngine,
            )
            assertTrue(
                "SwitchableLocalLlmEngine must include OpenAiCompatLocalLlmEngine",
                switchable.engineFor(LocalEngineRuntimeKind.LLAMA_SERVER_HTTP) is OpenAiCompatLocalLlmEngine,
            )
            assertTrue(
                "SwitchableLocalLlmEngine must include LlamaCppJniEngine",
                switchable.engineFor(LocalEngineRuntimeKind.LLAMA_CPP_JNI) is LlamaCppJniEngine,
            )
            val calibrator = AppContainer.loadOfflineCalibratorFromAssets(context)
            assertNotNull("Expected offline_first/v12_grpo_q4km_calibrator.json in APK assets", calibrator)
            container.start()
            val engine = runBlocking { container.awaitRouterEngine() }
            assertEquals("hybrid-router-multinomial-v1", engine.model.modelId)

            val deviceContext = container.deviceContextCollector.collect()
            assertEquals("android", deviceContext.platform)
            assertNotNull(deviceContext.deviceModel)
        } finally {
            container.close()
        }
    }

    @Test
    fun mergedManifestDeclaresRequiredPermissionsAndMainActivity() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val flags = PackageManager.PackageInfoFlags.of(
            PackageManager.GET_PERMISSIONS.toLong() or PackageManager.GET_ACTIVITIES.toLong(),
        )
        val pkgInfo = context.packageManager.getPackageInfo(context.packageName, flags)
        val permissions = pkgInfo.requestedPermissions?.toSet() ?: emptySet()
        assertTrue(
            "Merged manifest missing INTERNET permission: $permissions",
            "android.permission.INTERNET" in permissions,
        )
        assertTrue(
            "Merged manifest missing ACCESS_NETWORK_STATE permission: $permissions",
            "android.permission.ACCESS_NETWORK_STATE" in permissions,
        )

        val activities = pkgInfo.activities?.map { it.name }?.toSet() ?: emptySet()
        assertTrue(
            "Merged manifest missing MainActivity: $activities",
            MainActivity::class.java.name in activities,
        )
    }

    @Test
    fun appContainerStartAfterCloseDoesNotLeakNetworkCallback() {
        val context: Context = ApplicationProvider.getApplicationContext()
        val connectivityManager = context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val shadowCm = Shadows.shadowOf(connectivityManager)

        val container = AppContainer.create(context)
        container.close()
        val callbacksAfterClose = shadowCm.networkCallbacks.size

        // Calling start() on an already-closed AppContainer MUST NOT register any NetworkCallback.
        container.start()
        assertEquals(callbacksAfterClose, shadowCm.networkCallbacks.size)
    }
}
