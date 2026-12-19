package com.hybridai.router.ondevice

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class LlamaCppJniEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeNativeBridge(
        private val nativeLoaded: Boolean = true,
        private val handleToReturn: Long = 1234L,
        private val usingGpu: Boolean = true,
        private val pieces: List<String> = listOf(
            """{"schema_version":"1.0","draft_markdown":"ok",""",
            """"answer_grounding":"user_text_only","offline_uncertainty":0.1,"pending_checks":[]}""",
        ),
    ) : LlamaCppNativeBridge {
        var lastJsonSchema: String? = null
        var lastDisableThinking: Boolean? = null
        var freedHandles = mutableListOf<Long>()
        var cancelledHandles = mutableListOf<Long>()

        override fun isNativeLibraryLoaded(): Boolean = nativeLoaded
        override fun loadModel(modelPath: String, nCtx: Int, nThreads: Int, nGpuLayers: Int): Long = handleToReturn
        override fun isUsingGpu(handle: Long): Boolean = usingGpu
        override fun generateStream(
            handle: Long,
            systemPrompt: String,
            userPrompt: String,
            maxTokens: Int,
            temperature: Float,
            jsonSchema: String?,
            disableThinking: Boolean,
            listener: LlamaCppTokenListener?,
        ): LlamaCppGenerateOutput {
            lastJsonSchema = jsonSchema
            lastDisableThinking = disableThinking
            val sb = StringBuilder()
            pieces.forEachIndexed { idx, piece ->
                sb.append(piece)
                listener?.onToken(piece, idx)
            }
            return LlamaCppGenerateOutput(
                fullText = sb.toString(),
                tokenCount = pieces.size,
                meanTokenLogprob = -0.14,
                maxTokenEntropy = 0.72,
                prefix8TokenEntropy = 0.31,
                cancelled = false,
            )
        }

        override fun cancel(handle: Long) {
            cancelledHandles.add(handle)
        }

        override fun freeModel(handle: Long) {
            freedHandles.add(handle)
        }
    }

    @Test
    fun failsGracefullyWhenNativeLibraryNotBundled() = runTest {
        val bridge = FakeNativeBridge(nativeLoaded = false)
        val engine = LlamaCppJniEngine(bridge = bridge)
        val file = tempFolder.newFile("model.gguf").apply { writeText("gguf") }

        val res = engine.loadModel(LocalModelConfig(modelId = "test", modelPath = file.absolutePath))
        assertTrue(res.isFailure)
        assertTrue(res.exceptionOrNull() is UnsatisfiedLinkError)
        assertTrue(engine.availability.value is EngineState.Error)
        engine.close()
    }

    @Test
    fun loadsStreamsTokensWithEntropyAndSchemaCancelsAndUnloads() = runTest {
        val bridge = FakeNativeBridge(nativeLoaded = true, handleToReturn = 99L)
        val engine = LlamaCppJniEngine(bridge = bridge)
        val file = tempFolder.newFile("qwen3.gguf").apply { writeText("gguf-bytes") }

        val res = engine.loadModel(LocalModelConfig(modelId = "qwen3-v12", modelPath = file.absolutePath))
        assertTrue(res.isSuccess)
        assertTrue(engine.availability.value is EngineState.Ready)

        val schema = """{"type":"object"}"""
        val events = engine.generateConstrainedStream(
            prompt = "Test prompt",
            systemPrompt = "System",
            maxTokens = 256,
            jsonSchema = schema,
            disableThinking = true,
        ).toList()
        val tokens = events.filterIsInstance<LocalStreamEvent.Token>()
        assertEquals(2, tokens.size)
        val completed = events.filterIsInstance<LocalStreamEvent.Completed>().single()
        assertTrue(completed.fullText.contains("user_text_only"))
        assertEquals(2, completed.tokenCount)
        assertEquals(-0.14, completed.meanTokenLogprob!!, 1e-6)
        assertEquals(0.72, completed.maxTokenEntropy!!, 1e-6)
        assertEquals(0.31, completed.prefix8TokenEntropy!!, 1e-6)
        assertEquals(schema, bridge.lastJsonSchema)
        assertEquals(true, bridge.lastDisableThinking)

        engine.cancelActiveGeneration()
        assertEquals(listOf(99L), bridge.cancelledHandles)

        engine.unload()
        assertEquals(listOf(99L), bridge.freedHandles)
        assertTrue(engine.availability.value is EngineState.Unloaded)
        engine.close()
    }

    @Test
    fun reportsCpuFallbackWhenVulkanGpuIsUnavailable() = runTest {
        val bridge = FakeNativeBridge(nativeLoaded = true, handleToReturn = 77L, usingGpu = false)
        val engine = LlamaCppJniEngine(bridge = bridge)
        val file = tempFolder.newFile("qwen3-fallback.gguf").apply { writeText("gguf-bytes") }

        val res = engine.loadModel(
            LocalModelConfig(
                modelId = "qwen3-v12",
                modelPath = file.absolutePath,
                preferredBackend = LlmBackend.GPU,
            ),
        )
        assertTrue(res.isSuccess)
        val ready = engine.availability.value as EngineState.Ready
        assertEquals(LlmBackend.CPU, ready.activeBackend)
        assertTrue(ready.fellBackFromGpu)
        engine.close()
    }
}
