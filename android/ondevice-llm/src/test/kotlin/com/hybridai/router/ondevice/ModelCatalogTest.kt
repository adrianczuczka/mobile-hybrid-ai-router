package com.hybridai.router.ondevice

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelCatalogTest {

    @Test
    fun catalogContainsThreeVerifiedLitertCommunitySpecs() {
        assertEquals(3, ModelCatalog.ALL.size)
        assertEquals("qwen3-0.6b", ModelCatalog.DEFAULT.id)
        assertEquals("Qwen3-0.6B.litertlm", ModelCatalog.QWEN3_0_6B.fileName)
        assertEquals("gemma3-1b-it-int4.litertlm", ModelCatalog.GEMMA3_1B_IT_INT4.fileName)
        assertEquals("gemma-4-E2B-it.litertlm", ModelCatalog.GEMMA4_E2B_IT.fileName)

        assertFalse(ModelCatalog.QWEN3_0_6B.requiresAuth)
        assertTrue(ModelCatalog.GEMMA3_1B_IT_INT4.requiresAuth)
        assertFalse(ModelCatalog.GEMMA4_E2B_IT.requiresAuth)

        val hex64 = Regex("^[0-9a-f]{64}$")
        for (spec in ModelCatalog.ALL) {
            assertTrue(spec.id.isNotBlank())
            assertTrue(spec.fileName.endsWith(".litertlm"))
            assertTrue(spec.downloadUrl.startsWith("https://huggingface.co/litert-community/"))
            assertTrue(spec.expectedSizeBytes > 0L)
            assertTrue(spec.minFreeRamMb >= 1536)
            assertTrue(spec.recommendedMaxTokens >= 2048)
            if (spec.sha256 != null) {
                assertTrue("Invalid SHA-256 on ${spec.id}: ${spec.sha256}", hex64.matches(spec.sha256))
            }
            assertEquals(spec, ModelCatalog.findById(spec.id))
        }
        assertNull(ModelCatalog.findById("nonexistent-model"))
        assertNotNull(ModelCatalog.findById("gemma3-1b-it-int4"))
    }

    @Test
    fun ggufCatalogSpecUsesMmapFriendlyRamThresholdAndValidMetadata() {
        val hex64 = Regex("^[0-9a-f]{64}$")
        val mobile17b = ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM
        assertTrue(mobile17b.fileName.endsWith(".gguf"))
        assertFalse(mobile17b.requiresAuth)
        assertTrue(mobile17b.downloadUrl.startsWith("https://huggingface.co/"))
        assertEquals(1536, mobile17b.minFreeRamMb)
        assertTrue(mobile17b.sha256 != null && hex64.matches(mobile17b.sha256))
        assertEquals(mobile17b, ModelCatalog.findById(mobile17b.id))

        val spec = ModelCatalog.OFFLINE_FIRST_QWEN3_4B_Q4KM
        assertTrue(spec.fileName.endsWith(".gguf"))
        assertFalse(spec.requiresAuth)
        assertTrue(spec.downloadUrl.startsWith("https://huggingface.co/"))
        assertEquals(1792, spec.minFreeRamMb)
        assertTrue(spec.sha256 != null && hex64.matches(spec.sha256))
        assertEquals(spec, ModelCatalog.findById(spec.id))
        assertEquals(2, ModelCatalog.GGUF_MODELS.size)
    }
}
