package com.hybridai.router.telemetry

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.hybridai.router.core.LocalEngineContext
import com.hybridai.router.core.StrictJsonObject
import com.hybridai.router.core.StrictJsonParser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class DeviceContextCollectorTest {

    @Test
    fun collectsSchemaCompliantAndroidDeviceContext() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val collector = DeviceContextCollector(
            context = context,
            localEngineContextProvider = {
                LocalEngineContext(
                    runtime = "litert_lm",
                    modelId = "qwen3-0.6b",
                    backend = "GPU",
                    isLoaded = true,
                )
            },
        )
        collector.startMonitoring()
        val ctx = collector.collect()
        collector.close()

        assertEquals("android", ctx.platform)
        assertEquals(35, ctx.osApiLevel)
        assertTrue(ctx.deviceModel.isNotBlank())
        assertTrue(ctx.localEngine.isLoaded)
        assertEquals("qwen3-0.6b", ctx.localEngine.modelId)

        val serialized = ctx.toJson()
        val parsed = StrictJsonParser.parse(serialized) as StrictJsonObject
        assertEquals(
            setOf("platform", "os_api_level", "device_model", "battery", "thermal", "memory", "network", "local_engine"),
            parsed.entries.keys,
        )
        val thermalObj = parsed["thermal"] as StrictJsonObject
        assertEquals(setOf("status", "headroom", "effective_status"), thermalObj.entries.keys)
    }

    @Test
    fun resolvesDeviceModelWithoutDuplicatingManufacturerOrBlank() {
        assertEquals("Google Pixel 9", DeviceContextCollector.resolveDeviceModel("Google", "Pixel 9"))
        assertEquals("Pixel 9", DeviceContextCollector.resolveDeviceModel("Pixel", "Pixel 9"))
        assertEquals("Android Device", DeviceContextCollector.resolveDeviceModel("  ", ""))
    }
}
