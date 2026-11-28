package com.hybridai.router.ondevice

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class LiteRtLmEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun createDummyModelFile(): File =
        File(tempFolder.root, "qwen3-0.6b.litertlm").apply {
            writeBytes("dummy-model-weights-for-unit-test".toByteArray())
        }

    @Test
    fun loadsGpuStreamsTokensComputesMetricsAndUsesSingleExecutorThread() = runBlocking {
        val modelFile = createDummyModelFile()
        val nowNanos = AtomicLong(1_000_000_000L)
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("Fast", " local", " reply"),
            onEachChunkEmitted = { nowNanos.addAndGet(50_000_000L) }, // +50 ms per chunk
        )
        val engine = LiteRtLmEngine(
            runtimeAdapter = adapter,
            clockNanos = { nowNanos.get() },
        )

        try {
            val loadRes = engine.loadModel(
                LocalModelConfig(
                    modelId = "qwen3-0.6b",
                    modelPath = modelFile.absolutePath,
                    preferredBackend = LlmBackend.GPU,
                ),
            )
            assertTrue(loadRes.isSuccess)
            val ready = engine.availability.value as EngineState.Ready
            assertEquals("litert_lm", ready.runtime)
            assertEquals("qwen3-0.6b", ready.modelId)
            assertEquals(LlmBackend.GPU, ready.activeBackend)
            assertFalse(ready.fellBackFromGpu)

            val ctx = ready.toLocalEngineContext()
            assertTrue(ctx.isLoaded)
            assertEquals("GPU", ctx.backend)
            assertEquals("qwen3-0.6b", ctx.modelId)

            val events = engine.generateStream("Summarize this", maxTokens = 128).toList()
            val tokens = events.filterIsInstance<LocalStreamEvent.Token>()
            val completed = events.filterIsInstance<LocalStreamEvent.Completed>().single()

            assertEquals(3, tokens.size)
            assertEquals("Fast local reply", completed.fullText)
            assertEquals(3, completed.tokenCount)
            assertNotNull(completed.ttftMs)
            assertNotNull(completed.decodeTokensPerSec)
            assertFalse(completed.cancelled)

            // Back to Ready after generation completes
            assertTrue(engine.availability.value is EngineState.Ready)
            // Every adapter call ran on the single dedicated "litert-lm-engine" OS thread
            assertEquals("Expected strictly 1 executor thread ID: ${adapter.adapterThreadIds}", 1, adapter.adapterThreadIds.size)
            assertTrue(
                "Expected all thread names to start with litert-lm-engine: ${adapter.adapterThreadNames}",
                adapter.adapterThreadNames.all { it.startsWith("litert-lm-engine") },
            )

            // Double unload must close engine strictly ONCE
            engine.unload()
            engine.unload()
            assertEquals(EngineState.Unloaded, engine.availability.value)
            assertEquals(1, adapter.engineCloseCount.get())
            assertEquals(0, adapter.doubleCloseViolations.get())
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun fallsBackFromGpuToCpuWithoutClosingFailedUninitializedGpuHandle() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(
            failGpuWith = FakeLiteRtRuntimeAdapter.openClMissingException(),
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            val res = engine.loadModel(
                LocalModelConfig(
                    modelId = "qwen3-0.6b",
                    modelPath = modelFile.absolutePath,
                    preferredBackend = LlmBackend.GPU,
                    fallbackToCpu = true,
                ),
            )
            assertTrue(res.isSuccess)
            val ready = engine.availability.value as EngineState.Ready
            assertEquals(LlmBackend.CPU, ready.activeBackend)
            assertTrue(ready.fellBackFromGpu)
            assertTrue(ready.fallbackReason!!.contains("OpenCL"))
            assertEquals(listOf("init(GPU)", "init(CPU)"), adapter.events)
            assertEquals(0, adapter.engineCloseCount.get())
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun failsCleanlyWhenBothGpuAndCpuInitFailOrModelFileMissing() = runBlocking {
        val adapter = FakeLiteRtRuntimeAdapter(
            failGpuWith = FakeLiteRtRuntimeAdapter.openClMissingException(),
            failCpuWith = RuntimeException("Out of native memory"),
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            // Missing model file rejected before touching adapter
            val missingRes = engine.loadModel(
                LocalModelConfig(
                    modelId = "missing",
                    modelPath = File(tempFolder.root, "does_not_exist.litertlm").absolutePath,
                ),
            )
            assertTrue(missingRes.isFailure)
            assertTrue(engine.availability.value is EngineState.Error)
            assertTrue(adapter.events.isEmpty())

            // Both GPU & CPU fail -> zero close() calls
            val modelFile = createDummyModelFile()
            val bothFail = engine.loadModel(
                LocalModelConfig(
                    modelId = "qwen3-0.6b",
                    modelPath = modelFile.absolutePath,
                    preferredBackend = LlmBackend.GPU,
                    fallbackToCpu = true,
                ),
            )
            assertTrue(bothFail.isFailure)
            assertTrue(engine.availability.value is EngineState.Error)
            assertEquals(0, adapter.engineCloseCount.get())
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun cancelsMidStreamOnDownstreamTakeAndOrdersCancelSettleBeforeConversationClose() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("tok1", "tok2", "tok3", "tok4"),
            blockAfterChunkIndex = 1,
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)
            val collected = engine.generateStream("Generate long response").take(2).toList()
            assertEquals(2, collected.size)

            val cancelIdx = adapter.events.indexOf("cancelProcess")
            val settledIdx = adapter.events.indexOf("stream.settled.cancelled")
            val closeConvIdx = adapter.events.indexOf("conversation.close")

            assertTrue("Expected cancelProcess event: ${adapter.events}", cancelIdx >= 0)
            assertTrue("Expected settled event: ${adapter.events}", settledIdx > cancelIdx)
            assertTrue("Expected conversation.close strictly AFTER settle: ${adapter.events}", closeConvIdx > settledIdx)
            assertEquals(1, adapter.conversationCloseCount.get())
            assertTrue(engine.availability.value is EngineState.Ready)
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun unloadWhileStreamingOrdersCancelSettleCloseConversationCloseEngine() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("tok1", "tok2", "tok3"),
            blockAfterChunkIndex = 0,
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)

            val streamJob = async(Dispatchers.Default) {
                engine.generateStream("Stream until unload").toList()
            }
            assertTrue("Stream did not reach blocked point", adapter.streamBlockedLatch.await(5, TimeUnit.SECONDS))

            engine.unload()
            val streamEvents = streamJob.await()
            assertTrue(streamEvents.any { it is LocalStreamEvent.Token })

            val cancelIdx = adapter.events.indexOf("cancelProcess")
            val settledIdx = adapter.events.indexOf("stream.settled.cancelled")
            val closeConvIdx = adapter.events.indexOf("conversation.close")
            val closeEngIdx = adapter.events.indexOf("engine.close(GPU)")

            assertTrue("Strict lifecycle order violated: ${adapter.events}", cancelIdx >= 0)
            assertTrue("Expected settle after cancel: ${adapter.events}", settledIdx > cancelIdx)
            assertTrue("Expected conversation.close after settle: ${adapter.events}", closeConvIdx > settledIdx)
            assertTrue("Expected engine.close after conversation.close: ${adapter.events}", closeEngIdx > closeConvIdx)
            assertEquals(EngineState.Unloaded, engine.availability.value)
            assertEquals(0, adapter.doubleCloseViolations.get())
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun cancelActiveGenerationSettlesStreamAndReturnsEngineToReady() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("part1", "part2", "part3"),
            blockAfterChunkIndex = 0,
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)
            val streamJob = async(Dispatchers.Default) {
                engine.generateStream("Cancel me mid-stream").toList()
            }
            assertTrue("Stream did not reach blocked point", adapter.streamBlockedLatch.await(5, TimeUnit.SECONDS))

            engine.cancelActiveGeneration()
            val events = streamJob.await()
            val completed = events.filterIsInstance<LocalStreamEvent.Completed>().single()
            assertTrue(completed.cancelled)
            assertEquals("part1", completed.fullText)

            val cancelIdx = adapter.events.indexOf("cancelProcess")
            val settledIdx = adapter.events.indexOf("stream.settled.cancelled")
            val closeConvIdx = adapter.events.indexOf("conversation.close")
            assertTrue("Expected cancelProcess -> settle -> conversation.close: ${adapter.events}", cancelIdx >= 0 && settledIdx > cancelIdx && closeConvIdx > settledIdx)
            assertTrue(engine.availability.value is EngineState.Ready)
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun pluggableLocalLlmEngineSeamAllowsAlternativeRuntimeWithoutCoupling() = runBlocking {
        val altEngine: LocalLlmEngine = object : LocalLlmEngine {
            override val runtimeId: String = "llama_cpp"
            private val state = MutableStateFlow<EngineState>(EngineState.Unloaded)
            override val availability: StateFlow<EngineState> = state.asStateFlow()

            override suspend fun loadModel(config: LocalModelConfig): Result<Unit> {
                state.value = EngineState.Ready(runtimeId, config.modelId, LlmBackend.CPU)
                return Result.success(Unit)
            }

            override fun generateStream(prompt: String, systemPrompt: String?, maxTokens: Int): Flow<LocalStreamEvent> =
                flowOf(
                    LocalStreamEvent.Token("ok", 1),
                    LocalStreamEvent.Completed("ok", 1, 10.0, 20.0, 50.0),
                )

            override suspend fun cancelActiveGeneration() = Unit
            override suspend fun unload() {
                state.value = EngineState.Unloaded
            }
            override fun close() {
                state.value = EngineState.Unloaded
            }
        }

        assertTrue(altEngine.loadModel(LocalModelConfig("alt-gguf", "/tmp/alt.gguf")).isSuccess)
        val ctx = altEngine.availability.value.toLocalEngineContext()
        assertEquals("llama_cpp", ctx.runtime)
        assertEquals("alt-gguf", ctx.modelId)
        assertEquals("CPU", ctx.backend)
        assertTrue(ctx.isLoaded)
        assertEquals(2, altEngine.generateStream("hi").toList().size)
        altEngine.unload()
        assertFalse(altEngine.availability.value.toLocalEngineContext().isLoaded)
    }

    @Test
    fun rapidBurst200ChunksUnderSlowCollectorDeliversAllTokensAndCompletedEvent() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = (1..200).map { "t$it " },
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)
            val received = ArrayList<LocalStreamEvent>()
            engine.generateStream("burst prompt")
                .collect { event ->
                    kotlinx.coroutines.delay(2)
                    received.add(event)
                }

            val tokens = received.filterIsInstance<LocalStreamEvent.Token>()
            val completed = received.filterIsInstance<LocalStreamEvent.Completed>()
            assertEquals("All 200 tokens must be delivered without backpressure drop", 200, tokens.size)
            assertEquals("Completed event must never be dropped", 1, completed.size)
            assertEquals(200, completed.single().tokenCount)
            assertFalse(completed.single().cancelled)
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun closeWhileStreamingOrdersCancelSettleCloseConversationCloseEngineWithoutHangingCollector() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("tok1", "tok2", "tok3"),
            blockAfterChunkIndex = 0,
            cancelSettleDelayMs = 120L,
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)
            val streamJob = async(Dispatchers.Default) {
                engine.generateStream("close mid-stream").toList()
            }
            assertTrue("Stream did not reach blocked point", adapter.streamBlockedLatch.await(5, TimeUnit.SECONDS))

            engine.close()

            val streamEvents = kotlinx.coroutines.withTimeout(5_000L) { streamJob.await() }
            assertTrue("Collector should observe at least initial token before termination", streamEvents.isNotEmpty())

            val cancelIdx = adapter.events.indexOf("cancelProcess")
            val settledIdx = adapter.events.indexOf("stream.settled.cancelled")
            val closeConvIdx = adapter.events.indexOf("conversation.close")
            val closeEngIdx = adapter.events.indexOf("engine.close(GPU)")

            assertTrue("Expected cancelProcess: ${adapter.events}", cancelIdx >= 0)
            assertTrue("Expected stream.settled.cancelled strictly after cancelProcess: ${adapter.events}", settledIdx > cancelIdx)
            assertTrue("Expected conversation.close strictly after settle: ${adapter.events}", closeConvIdx > settledIdx)
            assertTrue("Expected engine.close strictly after conversation.close: ${adapter.events}", closeEngIdx > closeConvIdx)
            assertEquals(EngineState.Unloaded, engine.availability.value)
            assertEquals(0, adapter.doubleCloseViolations.get())
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun overlappingGenerateStreamKeepsAvailabilityGeneratingWhileSecondStreamRuns() = runBlocking {
        val modelFile = createDummyModelFile()
        val conv1Blocked = java.util.concurrent.CountDownLatch(1)
        val conv2Blocked = java.util.concurrent.CountDownLatch(1)
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("tok1", "tok2"),
            blockAfterChunkIndex = 0,
            onConversationBlocked = { convId ->
                if (convId == 1) conv1Blocked.countDown()
                if (convId == 2) conv2Blocked.countDown()
            },
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)
            val s1 = async(Dispatchers.Default) { engine.generateStream("first").toList() }
            assertTrue("conv1 did not block", conv1Blocked.await(5, TimeUnit.SECONDS))

            val s2 = async(Dispatchers.Default) { engine.generateStream("second").toList() }
            assertTrue("conv2 did not block", conv2Blocked.await(5, TimeUnit.SECONDS))

            // Wait for s1 cleanup (including finally -> settleAndCloseGeneration) to finish
            kotlinx.coroutines.withTimeout(5_000L) { s1.await() }
            kotlinx.coroutines.delay(150)

            assertTrue(
                "Availability must remain Generating while stream 2 runs, got: ${engine.availability.value}",
                engine.availability.value is EngineState.Generating,
            )

            engine.cancelActiveGeneration()
            kotlinx.coroutines.withTimeout(5_000L) { s2.await() }
            assertTrue(
                "Availability should return to Ready after stream 2 settles, got: ${engine.availability.value}",
                engine.availability.value is EngineState.Ready,
            )
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun concurrentLoadModelCallsCloseReplacedHandlesWithoutLeaking() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter()
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            val gate = kotlinx.coroutines.CompletableDeferred<Unit>()
            val jobs = (1..3).map { idx ->
                async(Dispatchers.Default) {
                    gate.await()
                    engine.loadModel(LocalModelConfig("model-$idx", modelFile.absolutePath))
                }
            }
            gate.complete(Unit)
            val results = jobs.map { it.await() }
            assertTrue("All concurrent loadModel calls should succeed", results.all { it.isSuccess })

            engine.unload()
            assertEquals(3, adapter.engineCreateCount.get())
            assertEquals("Every created native engine handle must be closed", 3, adapter.engineCloseCount.get())
            assertEquals(0, adapter.doubleCloseViolations.get())
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun loadModelWithMissingFileWhileLoadedPreservesReadyStateAndOldHandle() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(chunksToEmit = listOf("still-working"))
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("valid-model", modelFile.absolutePath)).isSuccess)
            val missingRes = engine.loadModel(
                LocalModelConfig(
                    modelId = "missing-model",
                    modelPath = File(tempFolder.root, "missing.litertlm").absolutePath,
                ),
            )
            assertTrue(missingRes.isFailure)
            assertEquals("Existing native engine handle must remain open", 0, adapter.engineCloseCount.get())
            val state = engine.availability.value as EngineState.Ready
            assertEquals("valid-model", state.modelId)

            val events = engine.generateStream("ping").toList()
            val completed = events.filterIsInstance<LocalStreamEvent.Completed>().single()
            assertEquals("still-working", completed.fullText)
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun racingOnDoneAndOnErrorCallbacksEmitStrictlyOneTerminalEventAcross80Runs() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(raceDoneAndError = true)
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("race-model", modelFile.absolutePath)).isSuccess)
            repeat(80) { iter ->
                val events = engine.generateStream("race $iter").toList()
                val terminalCount = events.count { it is LocalStreamEvent.Completed || it is LocalStreamEvent.Error }
                assertEquals(
                    "Iteration $iter must emit strictly 1 terminal event, got $events",
                    1,
                    terminalCount,
                )
            }
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun cancellingLoadModelMidInitPropagatesCancellationSkipsCpuFallbackAndClosesOrphanHandle() = runBlocking {
        val modelFile = createDummyModelFile()
        repeat(10) { iter ->
            val gpuStarted = CountDownLatch(1)
            val allowGpuFinish = CountDownLatch(1)
            val adapter = FakeLiteRtRuntimeAdapter(
                onBeforeInit = { backend ->
                    if (backend == LlmBackend.GPU) {
                        gpuStarted.countDown()
                        allowGpuFinish.await(5, TimeUnit.SECONDS)
                    }
                },
                onBeforeEngineClose = if (iter % 2 == 1) {
                    { Thread.sleep(5) }
                } else {
                    null
                },
            )
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)

            try {
                var caughtCancellation = false
                var returnedNormally = false
                val job = async(Dispatchers.Default) {
                    try {
                        engine.loadModel(
                            LocalModelConfig(
                                modelId = "cancel-model-$iter",
                                modelPath = modelFile.absolutePath,
                                preferredBackend = LlmBackend.GPU,
                                fallbackToCpu = true,
                            ),
                        )
                        returnedNormally = true
                    } catch (ce: CancellationException) {
                        caughtCancellation = true
                        throw ce
                    }
                }
                assertTrue("iter=$iter GPU init did not start", gpuStarted.await(5, TimeUnit.SECONDS))
                job.cancel()
                allowGpuFinish.countDown()
                withTimeout(5_000L) { job.join() }

                assertTrue("iter=$iter CancellationException must propagate from loadModel()", caughtCancellation)
                assertFalse("iter=$iter loadModel() must not swallow CancellationException", returnedNormally)
                assertFalse(
                    "iter=$iter CPU fallback must NOT run on cancellation: ${adapter.events}",
                    adapter.events.contains("init(CPU)"),
                )
                assertEquals("iter=$iter orphan GPU handle count", 1, adapter.engineCreateCount.get())
                assertEquals("iter=$iter orphan GPU handle must be closed once", 1, adapter.engineCloseCount.get())
                assertEquals("iter=$iter doubleCloseViolations", 0, adapter.doubleCloseViolations.get())
                assertEquals(
                    "iter=$iter single-thread affinity violated: ${adapter.adapterThreadNames}",
                    1,
                    adapter.adapterThreadIds.size,
                )
                assertTrue(
                    "iter=$iter off-engine thread call: ${adapter.adapterThreadNames}",
                    adapter.adapterThreadNames.all { it.startsWith("litert-lm-engine") },
                )
                assertEquals("iter=$iter availability", EngineState.Unloaded, engine.availability.value)
            } finally {
                engine.close()
                adapter.shutdown()
            }
        }
    }

    @Test
    fun rejectsInvalidLocalModelConfigFieldsAndNonPositiveMaxTokens() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter()
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            val invalidConfigs = listOf(
                LocalModelConfig("   ", modelFile.absolutePath),
                LocalModelConfig("m", modelFile.absolutePath, maxNumTokens = 0),
                LocalModelConfig("m", modelFile.absolutePath, maxNumTokens = -10),
                LocalModelConfig("m", modelFile.absolutePath, topK = 0),
                LocalModelConfig("m", modelFile.absolutePath, topK = -5),
                LocalModelConfig("m", modelFile.absolutePath, topP = -0.1),
                LocalModelConfig("m", modelFile.absolutePath, topP = 1.5),
                LocalModelConfig("m", modelFile.absolutePath, topP = Double.NaN),
                LocalModelConfig("m", modelFile.absolutePath, temperature = -0.5),
                LocalModelConfig("m", modelFile.absolutePath, temperature = Double.NaN),
                LocalModelConfig("m", modelFile.absolutePath, cpuThreadCount = 0),
                LocalModelConfig("m", modelFile.absolutePath, cpuThreadCount = -2),
            )
            for (bad in invalidConfigs) {
                val res = engine.loadModel(bad)
                assertTrue("Expected failure for $bad", res.isFailure)
                assertTrue(
                    "Expected IllegalArgumentException for $bad, got ${res.exceptionOrNull()}",
                    res.exceptionOrNull() is IllegalArgumentException,
                )
            }
            assertTrue("Adapter must not be called for invalid configs: ${adapter.events}", adapter.events.isEmpty())

            // Valid load, then invalid maxTokens <= 0 must emit INVALID_MAX_TOKENS without creating conversation
            assertTrue(engine.loadModel(LocalModelConfig("valid", modelFile.absolutePath)).isSuccess)
            for (badMax in listOf(0, -5)) {
                val events = engine.generateStream("hello", maxTokens = badMax).toList()
                val err = events.filterIsInstance<LocalStreamEvent.Error>().single()
                assertEquals("INVALID_MAX_TOKENS", err.code)
            }
            assertEquals("No conversation should be created for invalid maxTokens", 0, adapter.conversationCreateCount.get())
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun cancellingGenerateStreamMidCreateConversationClosesConversationOnceOnEngineThread() = runBlocking {
        val modelFile = createDummyModelFile()
        repeat(10) { iter ->
            val enteredCreate = CountDownLatch(1)
            val releaseCreate = CountDownLatch(1)
            val adapter = FakeLiteRtRuntimeAdapter(
                onBeforeCreateConversation = {
                    enteredCreate.countDown()
                    releaseCreate.await(5, TimeUnit.SECONDS)
                },
            )
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)

            try {
                assertTrue(engine.loadModel(LocalModelConfig("conv-cancel-$iter", modelFile.absolutePath)).isSuccess)
                val job = async(Dispatchers.Default) {
                    engine.generateStream("cancel mid create $iter").toList()
                }
                assertTrue("iter=$iter createConversation did not start", enteredCreate.await(5, TimeUnit.SECONDS))
                job.cancel()
                delay(5)
                releaseCreate.countDown()
                withTimeout(5_000L) { job.join() }

                assertEquals("iter=$iter conversationCreateCount", 1, adapter.conversationCreateCount.get())
                assertEquals("iter=$iter conversationCloseCount", 1, adapter.conversationCloseCount.get())
                assertEquals("iter=$iter doubleCloseViolations", 0, adapter.doubleCloseViolations.get())
                assertEquals(
                    "iter=$iter single-thread affinity violated: ${adapter.adapterThreadNames}",
                    1,
                    adapter.adapterThreadIds.size,
                )
                assertTrue(
                    "iter=$iter off-engine thread call: ${adapter.adapterThreadNames}",
                    adapter.adapterThreadNames.all { it.startsWith("litert-lm-engine") },
                )
                assertFalse(
                    "iter=$iter sendMessageAsync must not run after cancel: ${adapter.events}",
                    adapter.events.contains("sendMessageAsync"),
                )
                assertTrue(
                    "iter=$iter availability must remain Ready, got ${engine.availability.value}",
                    engine.availability.value is EngineState.Ready,
                )
            } finally {
                engine.close()
                adapter.shutdown()
            }
        }
    }

    @Test
    fun closeRacingWithUnloadWhileStreamingPreservesStrictOrderWithoutDoubleClose() = runBlocking {
        val modelFile = createDummyModelFile()
        val closeDelaysMs = listOf(0L, 5L, 15L, 30L, 60L, 90L, 115L, 120L, 125L, 140L)
        for ((iter, closeDelayMs) in closeDelaysMs.withIndex()) {
            val adapter = FakeLiteRtRuntimeAdapter(
                chunksToEmit = listOf("tok1", "tok2", "tok3"),
                blockAfterChunkIndex = 0,
                cancelSettleDelayMs = 120L,
            )
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)

            try {
                assertTrue(engine.loadModel(LocalModelConfig("race-unload-$iter", modelFile.absolutePath)).isSuccess)
                val streamJob = async(Dispatchers.Default) {
                    engine.generateStream("stream-$iter").toList()
                }
                assertTrue("iter=$iter stream did not reach blocked point", adapter.streamBlockedLatch.await(5, TimeUnit.SECONDS))

                val unloadJob = async(Dispatchers.Default) {
                    engine.unload()
                }
                val closeJob = async(Dispatchers.IO) {
                    if (closeDelayMs > 0L) delay(closeDelayMs)
                    engine.close()
                }

                withTimeout(5_000L) {
                    streamJob.await()
                    unloadJob.await()
                    closeJob.await()
                }

                val cancelIdx = adapter.events.indexOf("cancelProcess")
                val settledIdx = adapter.events.indexOf("stream.settled.cancelled")
                val closeConvIdx = adapter.events.indexOf("conversation.close")
                val closeEngIdx = adapter.events.indexOf("engine.close(GPU)")

                assertTrue("iter=$iter delay=$closeDelayMs missing cancelProcess: ${adapter.events}", cancelIdx >= 0)
                assertTrue("iter=$iter delay=$closeDelayMs settle order: ${adapter.events}", settledIdx > cancelIdx)
                assertTrue("iter=$iter delay=$closeDelayMs conv.close order: ${adapter.events}", closeConvIdx > settledIdx)
                assertTrue("iter=$iter delay=$closeDelayMs engine.close order: ${adapter.events}", closeEngIdx > closeConvIdx)
                assertEquals("iter=$iter delay=$closeDelayMs engineCloseCount", 1, adapter.engineCloseCount.get())
                assertEquals("iter=$iter delay=$closeDelayMs conversationCloseCount", 1, adapter.conversationCloseCount.get())
                assertEquals("iter=$iter delay=$closeDelayMs doubleCloseViolations", 0, adapter.doubleCloseViolations.get())
                assertEquals(
                    "iter=$iter delay=$closeDelayMs single-thread affinity: ${adapter.adapterThreadNames}",
                    1,
                    adapter.adapterThreadIds.size,
                )
                assertEquals("iter=$iter delay=$closeDelayMs availability", EngineState.Unloaded, engine.availability.value)
            } finally {
                engine.close()
                adapter.shutdown()
            }
        }
    }

    @Test
    fun closeDuringCreateConversationWindowNeverHangsLeaksOrCorruptsState() = runBlocking {
        val modelFile = createDummyModelFile()
        repeat(20) { iter ->
            val enteredCreate = CountDownLatch(1)
            val releaseCreate = CountDownLatch(1)
            val afterCreate = CountDownLatch(1)
            val adapter = FakeLiteRtRuntimeAdapter(
                chunksToEmit = listOf("tok1", "tok2"),
                onBeforeCreateConversation = if (iter % 2 == 0) {
                    {
                        enteredCreate.countDown()
                        releaseCreate.await(5, TimeUnit.SECONDS)
                    }
                } else {
                    null
                },
                onAfterCreateConversation = if (iter % 2 == 1) {
                    {
                        afterCreate.countDown()
                        Thread.sleep(5)
                    }
                } else {
                    null
                },
            )
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)

            try {
                assertTrue(engine.loadModel(LocalModelConfig("win-$iter", modelFile.absolutePath)).isSuccess)
                val closeJob: kotlinx.coroutines.Deferred<Unit>
                val streamJob: kotlinx.coroutines.Deferred<List<LocalStreamEvent>>

                if (iter % 2 == 0) {
                    streamJob = async(Dispatchers.Default) {
                        engine.generateStream("det-$iter").toList()
                    }
                    assertTrue("iter=$iter createConversation did not start", enteredCreate.await(5, TimeUnit.SECONDS))
                    closeJob = async(Dispatchers.IO) { engine.close() }
                    delay(10)
                    releaseCreate.countDown()
                } else {
                    closeJob = async(Dispatchers.IO) {
                        assertTrue("iter=$iter afterCreate not reached", afterCreate.await(5, TimeUnit.SECONDS))
                        engine.close()
                    }
                    streamJob = async(Dispatchers.Default) {
                        engine.generateStream("det-$iter").toList()
                    }
                }

                withTimeout(5_000L) {
                    streamJob.await()
                    closeJob.await()
                }

                assertEquals(
                    "iter=$iter leaked conversation",
                    adapter.conversationCreateCount.get(),
                    adapter.conversationCloseCount.get(),
                )
                assertEquals("iter=$iter engineCloseCount", 1, adapter.engineCloseCount.get())
                assertEquals("iter=$iter doubleCloseViolations", 0, adapter.doubleCloseViolations.get())
                assertEquals(
                    "iter=$iter single-thread affinity: ${adapter.adapterThreadNames}",
                    1,
                    adapter.adapterThreadIds.size,
                )
                assertEquals("iter=$iter availability", EngineState.Unloaded, engine.availability.value)

                val convCloseIdx = adapter.events.indexOf("conversation.close")
                val engCloseIdx = adapter.events.indexOf("engine.close(GPU)")
                assertTrue("iter=$iter expected engine.close(GPU): ${adapter.events}", engCloseIdx >= 0)
                if (convCloseIdx >= 0) {
                    assertTrue("iter=$iter conv.close must precede engine.close: ${adapter.events}", convCloseIdx < engCloseIdx)
                }
                val sendIdx = adapter.events.indexOf("sendMessageAsync")
                val cancelIdx = adapter.events.indexOf("cancelProcess")
                if (sendIdx >= 0 && cancelIdx >= 0) {
                    assertTrue("iter=$iter sendMessageAsync must precede cancelProcess: ${adapter.events}", sendIdx < cancelIdx)
                }
            } finally {
                engine.close()
                adapter.shutdown()
            }
        }
    }

    @Test
    fun closeRacingWithGenerateStreamHighContentionAcross40IterationsZeroHangsOrLeaks() = runBlocking {
        val modelFile = createDummyModelFile()
        repeat(40) { iter ->
            val adapter = FakeLiteRtRuntimeAdapter(
                chunksToEmit = listOf("a", "b", "c"),
            )
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)

            try {
                assertTrue(engine.loadModel(LocalModelConfig("stress-gen-$iter", modelFile.absolutePath)).isSuccess)
                val gate = CompletableDeferred<Unit>()
                val jitterMs = (iter % 5) * 2L
                val streamJob = async(Dispatchers.Default) {
                    gate.await()
                    engine.generateStream("race-$iter").toList()
                }
                val closeJob = async(Dispatchers.IO) {
                    gate.await()
                    if (jitterMs > 0L) delay(jitterMs)
                    engine.close()
                }
                gate.complete(Unit)

                withTimeout(5_000L) {
                    streamJob.await()
                    closeJob.await()
                }

                assertEquals(
                    "iter=$iter conversationCreateCount == conversationCloseCount",
                    adapter.conversationCreateCount.get(),
                    adapter.conversationCloseCount.get(),
                )
                assertEquals(
                    "iter=$iter engineCreateCount == engineCloseCount",
                    adapter.engineCreateCount.get(),
                    adapter.engineCloseCount.get(),
                )
                assertEquals("iter=$iter doubleCloseViolations", 0, adapter.doubleCloseViolations.get())
                assertEquals(
                    "iter=$iter single-thread affinity: ${adapter.adapterThreadNames}",
                    1,
                    adapter.adapterThreadIds.size,
                )
                assertEquals("iter=$iter availability", EngineState.Unloaded, engine.availability.value)

                val convCloseIdx = adapter.events.indexOf("conversation.close")
                val engCloseIdx = adapter.events.indexOf("engine.close(GPU)")
                if (convCloseIdx >= 0 && engCloseIdx >= 0) {
                    assertTrue("iter=$iter conv.close < engine.close: ${adapter.events}", convCloseIdx < engCloseIdx)
                }
                val sendIdx = adapter.events.indexOf("sendMessageAsync")
                val cancelIdx = adapter.events.indexOf("cancelProcess")
                if (sendIdx >= 0 && cancelIdx >= 0) {
                    assertTrue("iter=$iter sendMessageAsync < cancelProcess: ${adapter.events}", sendIdx < cancelIdx)
                }
            } finally {
                engine.close()
                adapter.shutdown()
            }
        }
    }

    @Test
    fun closeDuringLoadModelGpuInitSkipsCpuFallbackAndReturnsFailureWithoutCorruptingCallerJob() = runBlocking {
        val modelFile = createDummyModelFile()

        // Sub-case A: Interruptible onBeforeInit awaiting latch -> close() interrupts GPU init immediately
        run {
            val gpuStarted = CountDownLatch(1)
            val allowGpuFinish = CountDownLatch(1)
            val adapter = FakeLiteRtRuntimeAdapter(
                onBeforeInit = { backend ->
                    if (backend == LlmBackend.GPU) {
                        gpuStarted.countDown()
                        allowGpuFinish.await(5, TimeUnit.SECONDS)
                    }
                },
            )
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)
            try {
                val loadJob = async(Dispatchers.Default) {
                    val res = engine.loadModel(
                        LocalModelConfig(
                            modelId = "close-gpu-int",
                            modelPath = modelFile.absolutePath,
                            preferredBackend = LlmBackend.GPU,
                            fallbackToCpu = true,
                        ),
                    )
                    // Proves caller coroutine Job was NOT poisoned/cancelled by shutdown
                    delay(1)
                    res
                }
                assertTrue("Sub-case A: GPU init did not start", gpuStarted.await(5, TimeUnit.SECONDS))
                val closeJob = async(Dispatchers.IO) { engine.close() }

                val res = withTimeout(5_000L) {
                    closeJob.await()
                    loadJob.await()
                }
                assertTrue("Sub-case A: expected failure", res.isFailure)
                assertTrue(
                    "Sub-case A: expected IllegalStateException, got ${res.exceptionOrNull()}",
                    res.exceptionOrNull() is IllegalStateException,
                )
                assertFalse("Sub-case A: CPU fallback must NOT run: ${adapter.events}", adapter.events.contains("init(CPU)"))
                assertEquals("Sub-case A: engine handle count", adapter.engineCreateCount.get(), adapter.engineCloseCount.get())
                assertEquals("Sub-case A: doubleCloseViolations", 0, adapter.doubleCloseViolations.get())
                assertEquals("Sub-case A: single-thread affinity", 1, adapter.adapterThreadIds.size)
                assertEquals("Sub-case A: availability", EngineState.Unloaded, engine.availability.value)
            } finally {
                allowGpuFinish.countDown()
                engine.close()
                adapter.shutdown()
            }
        }

        // Sub-case B: Uninterruptible onBeforeInit catching InterruptedException once and returning a handle
        run {
            val gpuStarted = CountDownLatch(1)
            val allowGpuFinish = CountDownLatch(1)
            val adapter = FakeLiteRtRuntimeAdapter(
                onBeforeInit = { backend ->
                    if (backend == LlmBackend.GPU) {
                        gpuStarted.countDown()
                        try {
                            allowGpuFinish.await(5, TimeUnit.SECONDS)
                        } catch (_: InterruptedException) {
                            // Simulate uninterruptible native JNI init returning a live handle after close()
                        }
                    }
                },
            )
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)
            try {
                val loadJob = async(Dispatchers.Default) {
                    val res = engine.loadModel(
                        LocalModelConfig(
                            modelId = "close-gpu-unint",
                            modelPath = modelFile.absolutePath,
                            preferredBackend = LlmBackend.GPU,
                            fallbackToCpu = true,
                        ),
                    )
                    // Proves caller coroutine Job was NOT poisoned/cancelled by shutdown
                    delay(1)
                    res
                }
                assertTrue("Sub-case B: GPU init did not start", gpuStarted.await(5, TimeUnit.SECONDS))
                val closeJob = async(Dispatchers.IO) { engine.close() }

                val res = withTimeout(5_000L) {
                    closeJob.await()
                    loadJob.await()
                }
                assertTrue("Sub-case B: expected failure", res.isFailure)
                assertTrue(
                    "Sub-case B: expected IllegalStateException, got ${res.exceptionOrNull()}",
                    res.exceptionOrNull() is IllegalStateException,
                )
                assertFalse("Sub-case B: CPU fallback must NOT run: ${adapter.events}", adapter.events.contains("init(CPU)"))
                assertEquals("Sub-case B: expected 1 created orphan handle", 1, adapter.engineCreateCount.get())
                assertEquals("Sub-case B: orphan handle must be closed once", 1, adapter.engineCloseCount.get())
                assertEquals("Sub-case B: doubleCloseViolations", 0, adapter.doubleCloseViolations.get())
                assertEquals("Sub-case B: single-thread affinity", 1, adapter.adapterThreadIds.size)
                assertEquals("Sub-case B: availability", EngineState.Unloaded, engine.availability.value)
            } finally {
                allowGpuFinish.countDown()
                engine.close()
                adapter.shutdown()
            }
        }
    }

    @Test
    fun closeRacingWithLoadModelHighContentionAcross40IterationsZeroLeaksAndUnloaded() = runBlocking {
        val modelFile = createDummyModelFile()
        repeat(40) { iter ->
            val adapter = FakeLiteRtRuntimeAdapter(
                failGpuWith = if (iter % 2 == 1) FakeLiteRtRuntimeAdapter.openClMissingException() else null,
            )
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)

            try {
                val gate = CompletableDeferred<Unit>()
                val jitterMs = (iter % 5).toLong()
                val loadJob = async(Dispatchers.Default) {
                    gate.await()
                    val r = engine.loadModel(
                        LocalModelConfig(
                            modelId = "stress-load-$iter",
                            modelPath = modelFile.absolutePath,
                            preferredBackend = LlmBackend.GPU,
                            fallbackToCpu = true,
                        ),
                    )
                    // Proves caller coroutine Job was NOT cancelled on close()
                    delay(1)
                    r
                }
                val closeJob = async(Dispatchers.IO) {
                    gate.await()
                    if (jitterMs > 0L) delay(jitterMs)
                    engine.close()
                }
                gate.complete(Unit)

                val result = withTimeout(5_000L) {
                    val r = loadJob.await()
                    closeJob.await()
                    r
                }
                if (result.isFailure) {
                    assertTrue(
                        "iter=$iter expected IllegalStateException on close race, got ${result.exceptionOrNull()}",
                        result.exceptionOrNull() is IllegalStateException,
                    )
                }
                assertEquals(
                    "iter=$iter engineCreateCount == engineCloseCount",
                    adapter.engineCreateCount.get(),
                    adapter.engineCloseCount.get(),
                )
                assertEquals("iter=$iter doubleCloseViolations", 0, adapter.doubleCloseViolations.get())
                assertTrue(
                    "iter=$iter single-thread affinity: ${adapter.adapterThreadNames}",
                    adapter.adapterThreadIds.size <= 1,
                )
                assertEquals("iter=$iter availability", EngineState.Unloaded, engine.availability.value)
            } finally {
                engine.close()
                adapter.shutdown()
            }
        }
    }

    @Test
    fun collectorThrowingMidStreamSettlesClosesConversationAndRestoresReady() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("tok1", "tok2", "tok3"),
            blockAfterChunkIndex = 0,
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("throw-model", modelFile.absolutePath)).isSuccess)
            var caughtBoom: IllegalStateException? = null
            try {
                engine.generateStream("boom prompt").collect { event ->
                    if (event is LocalStreamEvent.Token) {
                        throw IllegalStateException("collector boom")
                    }
                }
            } catch (ise: IllegalStateException) {
                caughtBoom = ise
            }

            assertNotNull("Collector exception must propagate to caller", caughtBoom)
            assertEquals("collector boom", caughtBoom!!.message)

            val cancelIdx = adapter.events.indexOf("cancelProcess")
            val settledIdx = adapter.events.indexOf("stream.settled.cancelled")
            val closeConvIdx = adapter.events.indexOf("conversation.close")
            assertTrue("Expected cancelProcess: ${adapter.events}", cancelIdx >= 0)
            assertTrue("Expected stream.settled.cancelled after cancelProcess: ${adapter.events}", settledIdx > cancelIdx)
            assertTrue("Expected conversation.close after settle: ${adapter.events}", closeConvIdx > settledIdx)
            assertEquals(1, adapter.conversationCloseCount.get())
            assertEquals(0, adapter.doubleCloseViolations.get())
            assertEquals(1, adapter.adapterThreadIds.size)
            assertTrue(
                "Expected availability to return to Ready, got ${engine.availability.value}",
                engine.availability.value is EngineState.Ready,
            )
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }
}
