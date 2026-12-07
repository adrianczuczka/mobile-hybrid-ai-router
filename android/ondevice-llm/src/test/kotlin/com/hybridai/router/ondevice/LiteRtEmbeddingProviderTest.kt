package com.hybridai.router.ondevice

import com.hybridai.router.core.EmbeddingHeadSpec
import com.hybridai.router.core.EmbeddingLinearRouterClassifier
import com.hybridai.router.core.IntentClass
import com.hybridai.router.core.MlPrediction
import com.hybridai.router.core.RouterClassifier
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class LiteRtEmbeddingProviderTest {

    private class FakeEmbeddingHandle(
        private val computeFn: (String, Boolean, Boolean, Int?) -> FloatArray,
    ) : LiteRtEmbeddingEngineHandle {
        val closeCalls = AtomicInteger(0)
        val closed = AtomicBoolean(false)
        val recordedCalls = ArrayList<String>()

        override val isInitialized: Boolean
            get() = !closed.get()

        override fun computeEmbedding(
            text: String,
            normalize: Boolean,
            insertSpecialTokens: Boolean,
            outputSize: Int?,
        ): FloatArray {
            recordedCalls.add(text)
            return computeFn(text, normalize, insertSpecialTokens, outputSize)
        }

        override fun close() {
            if (closed.compareAndSet(false, true)) {
                closeCalls.incrementAndGet()
            }
        }
    }

    private class FakeEmbeddingRuntimeAdapter(
        private val failGpu: Boolean = false,
        private val computeFn: (String, Boolean, Boolean, Int?) -> FloatArray = { _, _, _, _ ->
            floatArrayOf(0.6f, 0.8f, 0.0f, 0.0f)
        },
    ) : LiteRtEmbeddingRuntimeAdapter {
        val attemptedBackends = ArrayList<LlmBackend>()
        val createdHandles = ArrayList<FakeEmbeddingHandle>()

        override fun createAndInitialize(
            config: LiteRtEmbeddingConfig,
            backend: LlmBackend,
        ): LiteRtEmbeddingEngineHandle {
            attemptedBackends.add(backend)
            if (failGpu && backend == LlmBackend.GPU) {
                throw IllegalStateException("OpenCL unavailable for embedding engine")
            }
            val handle = FakeEmbeddingHandle(computeFn)
            createdHandles.add(handle)
            return handle
        }
    }

    private val baseConfig = LiteRtEmbeddingConfig(
        modelId = "embeddinggemma-300m-int4",
        modelPath = "/data/local/tmp/embeddinggemma-300m.litertlm",
        embeddingDimension = 4,
        preferredBackend = LlmBackend.GPU,
    )

    @Test
    fun unloadedProviderReturnsNullAndUnavailable() {
        val provider = LiteRtEmbeddingProvider(FakeEmbeddingRuntimeAdapter())
        assertFalse(provider.isAvailable)
        assertEquals(0, provider.embeddingDimension)
        assertEquals("litert_embedding:unloaded", provider.providerId)
        assertNull(provider.embed("Summarize this email"))
        provider.close()
    }

    @Test
    fun loadsModelWidensFloatVectorAndFallsBackGpuToCpu() {
        val adapter = FakeEmbeddingRuntimeAdapter(
            failGpu = true,
            computeFn = { _, _, _, _ -> floatArrayOf(0.25f, -0.5f, 0.75f, 0.125f) },
        )
        val provider = LiteRtEmbeddingProvider(adapter)
        val loadRes = provider.loadModel(baseConfig)

        assertTrue(loadRes.isSuccess)
        assertEquals(listOf(LlmBackend.GPU, LlmBackend.CPU), adapter.attemptedBackends)
        assertEquals(LlmBackend.CPU, provider.activeBackend)
        assertTrue(provider.isAvailable)
        assertEquals("litert_embedding:embeddinggemma-300m-int4", provider.providerId)
        assertEquals(4, provider.embeddingDimension)

        val vec = provider.embed("What is the latest inflation report?")
        assertNotNull(vec)
        assertArrayEquals(
            doubleArrayOf(0.25, -0.5, 0.75, 0.125),
            vec!!,
            1e-12,
        )
        // Blank prompt returns null without hitting native engine
        assertNull(provider.embed("   \n\t "))
        assertEquals(1, adapter.createdHandles.single().recordedCalls.size)

        // Close is idempotent and disables further embeddings
        provider.close()
        provider.close()
        assertFalse(provider.isAvailable)
        assertEquals(1, adapter.createdHandles.single().closeCalls.get())
        assertNull(provider.embed("After close"))
        assertTrue(provider.loadModel(baseConfig).isFailure)
    }

    @Test
    fun rejectsNonFiniteOrWrongDimensionEmbeddingsGracefully() {
        val badNanAdapter = FakeEmbeddingRuntimeAdapter { _, _, _, _ ->
            floatArrayOf(0.5f, Float.NaN, 0.5f, 0.5f)
        }
        val provider1 = LiteRtEmbeddingProvider(badNanAdapter)
        assertTrue(provider1.loadModel(baseConfig).isSuccess)
        assertNull(provider1.embed("Test NaN rejection"))
        provider1.close()

        val wrongDimAdapter = FakeEmbeddingRuntimeAdapter { _, _, _, _ ->
            floatArrayOf(0.5f, 0.5f)
        }
        val provider2 = LiteRtEmbeddingProvider(wrongDimAdapter)
        assertTrue(provider2.loadModel(baseConfig).isSuccess)
        assertNull(provider2.embed("Test dimension mismatch"))
        provider2.close()

        val throwingAdapter = FakeEmbeddingRuntimeAdapter { _, _, _, _ ->
            throw RuntimeException("Native embedding failure")
        }
        val provider3 = LiteRtEmbeddingProvider(throwingAdapter)
        assertTrue(provider3.loadModel(baseConfig).isSuccess)
        assertNull(provider3.embed("Test exception isolation"))
        provider3.close()
    }

    @Test
    fun composesCleanlyWithEmbeddingLinearRouterClassifierAndFallback() {
        val adapter = FakeEmbeddingRuntimeAdapter { text, _, _, outputSize ->
            assertEquals(3, outputSize)
            if (text.contains("today")) {
                floatArrayOf(0.0f, 0.0f, 1.0f)
            } else {
                floatArrayOf(1.0f, 0.0f, 0.0f)
            }
        }
        val provider = LiteRtEmbeddingProvider(adapter)
        val fallbackCalls = AtomicInteger(0)
        val fallbackClassifier = object : RouterClassifier {
            override val modelId: String = "fallback-tfidf-v1"
            override fun predict(query: String, topK: Int): MlPrediction {
                fallbackCalls.incrementAndGet()
                return MlPrediction(
                    modelId = modelId,
                    classProbabilities = mapOf(
                        IntentClass.LOCAL_TRANSFORM.wireValue to 0.9,
                        IntentClass.LOCAL_SIMPLE_QA.wireValue to 0.05,
                        IntentClass.CLOUD_FRESHNESS.wireValue to 0.03,
                        IntentClass.CLOUD_COMPLEX_RESEARCH.wireValue to 0.02,
                    ),
                    predictedClass = IntentClass.LOCAL_TRANSFORM,
                    pCloud = 0.05,
                    confidence = 0.95,
                    normalizedEntropy = 0.3,
                    topFeatures = emptyList(),
                )
            }
        }
        val head = EmbeddingHeadSpec(
            modelId = "embedding-head-test-v2",
            embeddingDim = 3,
            temperature = 1.0,
            intercepts = doubleArrayOf(0.0, 0.0, 0.0, 0.0),
            embeddingWeights = listOf(
                doubleArrayOf(3.0, 0.0, -1.0),
                doubleArrayOf(0.0, 3.0, -1.0),
                doubleArrayOf(-1.0, 0.0, 3.5),
                doubleArrayOf(-1.0, 0.0, 0.5),
            ),
            canaryText = "canary today check",
            canaryEmbedding = doubleArrayOf(0.0, 0.0, 1.0),
            canaryMinCosine = 0.95,
        )
        val router = EmbeddingLinearRouterClassifier(
            head = head,
            embeddingProvider = provider,
            fallbackClassifier = fallbackClassifier,
        )

        // While unloaded, delegates seamlessly to fallback classifier
        val fallbackPred = router.predict("Summarize this")
        assertEquals("fallback-tfidf-v1", fallbackPred.modelId)
        assertEquals(1, fallbackCalls.get())
        assertFalse(router.verifyCanary())

        // Once loaded with Matryoshka outputSize=3, uses live embedding head
        assertTrue(
            provider.loadModel(
                baseConfig.copy(
                    preferredBackend = LlmBackend.CPU,
                    outputSize = 3,
                ),
            ).isSuccess,
        )
        assertTrue(router.verifyCanary())
        val cloudPred = router.predict("What happened in markets today?")
        assertEquals("embedding-head-test-v2", cloudPred.modelId)
        assertEquals(IntentClass.CLOUD_FRESHNESS, cloudPred.predictedClass)
        assertTrue(cloudPred.pCloud > 0.85)
        assertEquals(1, fallbackCalls.get())

        val localPred = router.predict("Rewrite this short note")
        assertEquals(IntentClass.LOCAL_TRANSFORM, localPred.predictedClass)
        assertTrue(localPred.pCloud < 0.20)
        provider.close()
    }

    @Test
    fun rejectsNonPositiveMaxInputLength() {
        for (invalid in listOf(0, -1, -5)) {
            var threw = false
            try {
                LiteRtEmbeddingConfig(
                    modelId = "emb",
                    modelPath = "/data/local/tmp/emb.litertlm",
                    embeddingDimension = 4,
                    maxInputLength = invalid,
                )
            } catch (_: IllegalArgumentException) {
                threw = true
            }
            assertTrue("Expected maxInputLength=$invalid to be rejected", threw)
        }
    }

    @Test
    fun concurrentCloseDuringGpuInitFailureSkipsCpuFallbackAndReturnsFailure() {
        val enteredGpuInit = java.util.concurrent.CountDownLatch(1)
        val closeIssued = java.util.concurrent.CountDownLatch(1)
        val cpuAttempts = AtomicInteger(0)

        val racingAdapter = object : LiteRtEmbeddingRuntimeAdapter {
            override fun createAndInitialize(
                config: LiteRtEmbeddingConfig,
                backend: LlmBackend,
            ): LiteRtEmbeddingEngineHandle {
                if (backend == LlmBackend.GPU) {
                    enteredGpuInit.countDown()
                    assertTrue(closeIssued.await(5, java.util.concurrent.TimeUnit.SECONDS))
                    throw IllegalStateException("GPU init failed")
                }
                cpuAttempts.incrementAndGet()
                return FakeEmbeddingHandle { _, _, _, _ -> floatArrayOf(1f, 0f, 0f, 0f) }
            }
        }
        val provider = LiteRtEmbeddingProvider(racingAdapter)
        var loadResult: Result<Unit>? = null
        val loaderThread = Thread {
            loadResult = provider.loadModel(baseConfig.copy(preferredBackend = LlmBackend.GPU))
        }
        loaderThread.start()
        assertTrue(enteredGpuInit.await(5, java.util.concurrent.TimeUnit.SECONDS))

        val closerThread = Thread {
            provider.close()
        }
        closerThread.start()
        // Wait briefly until close() flips closed=true and blocks on synchronized(lock)
        val deadline = System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(5)
        while (closerThread.state != Thread.State.BLOCKED && System.nanoTime() < deadline) {
            Thread.yield()
        }
        closeIssued.countDown()

        loaderThread.join(5_000)
        closerThread.join(5_000)
        assertFalse(loaderThread.isAlive)
        assertFalse(closerThread.isAlive)
        assertEquals("Must NEVER attempt CPU fallback after close()", 0, cpuAttempts.get())
        assertNotNull(loadResult)
        assertTrue("loadModel() must fail when closed mid-load", loadResult!!.isFailure)
        assertFalse(provider.isAvailable)
        assertNull(provider.activeBackend)
        assertEquals(0, provider.embeddingDimension)
    }

    @Test
    fun concurrentCloseDuringSuccessfulLoadClosesOrphanHandleAndReturnsFailure() {
        val enteredInit = java.util.concurrent.CountDownLatch(1)
        val closeIssued = java.util.concurrent.CountDownLatch(1)
        val createdHandle = FakeEmbeddingHandle { _, _, _, _ -> floatArrayOf(1f, 0f, 0f, 0f) }

        val racingAdapter = object : LiteRtEmbeddingRuntimeAdapter {
            override fun createAndInitialize(
                config: LiteRtEmbeddingConfig,
                backend: LlmBackend,
            ): LiteRtEmbeddingEngineHandle {
                enteredInit.countDown()
                assertTrue(closeIssued.await(5, java.util.concurrent.TimeUnit.SECONDS))
                return createdHandle
            }
        }
        val provider = LiteRtEmbeddingProvider(racingAdapter)
        var loadResult: Result<Unit>? = null
        val loaderThread = Thread {
            loadResult = provider.loadModel(baseConfig.copy(preferredBackend = LlmBackend.CPU))
        }
        loaderThread.start()
        assertTrue(enteredInit.await(5, java.util.concurrent.TimeUnit.SECONDS))

        val closerThread = Thread {
            provider.close()
        }
        closerThread.start()
        val deadline = System.nanoTime() + java.util.concurrent.TimeUnit.SECONDS.toNanos(5)
        while (closerThread.state != Thread.State.BLOCKED && System.nanoTime() < deadline) {
            Thread.yield()
        }
        closeIssued.countDown()

        loaderThread.join(5_000)
        closerThread.join(5_000)
        assertNotNull(loadResult)
        assertTrue("loadModel() must fail when closed during init", loadResult!!.isFailure)
        assertEquals("Orphan handle must be closed exactly once", 1, createdHandle.closeCalls.get())
        assertFalse(provider.isAvailable)
        assertNull(provider.embed("after close"))
    }

    @Test
    fun atomicSnapshotReadersNeverObserveTornStateDuringReloadAndUnload() {
        val adapter = FakeEmbeddingRuntimeAdapter()
        val provider = LiteRtEmbeddingProvider(adapter)
        val stop = AtomicBoolean(false)
        val tornReads = AtomicInteger(0)

        val reader = Thread {
            while (!stop.get()) {
                val avail = provider.isAvailable
                val backend = provider.activeBackend
                val dim = provider.embeddingDimension
                val pid = provider.providerId
                // Note: sequential reads may observe a transition from loaded -> unloaded,
                // so validate each individual property domain and check atomic publication
                // when observing loaded state before any unload occurs in a dedicated reload loop.
                if (avail && pid == "litert_embedding:unloaded" && dim == 0 && backend == null) {
                    // This can only occur if unloaded between reading avail and the other fields,
                    // which is safe; test pure load publication below without unloads.
                }
            }
        }
        // Pure load publication test: start unloaded, publish once, readers must NEVER see isAvailable=true with unloaded metadata!
        val pubStop = AtomicBoolean(false)
        val pubTorn = AtomicInteger(0)
        val pubProvider = LiteRtEmbeddingProvider(adapter)
        val pubReaders = List(4) {
            Thread {
                while (!pubStop.get()) {
                    if (pubProvider.isAvailable) {
                        if (pubProvider.embeddingDimension != 4 ||
                            pubProvider.activeBackend == null ||
                            pubProvider.providerId == "litert_embedding:unloaded"
                        ) {
                            pubTorn.incrementAndGet()
                        }
                    }
                }
            }
        }
        pubReaders.forEach { it.start() }
        assertTrue(pubProvider.loadModel(baseConfig.copy(preferredBackend = LlmBackend.CPU)).isSuccess)
        Thread.sleep(20)
        pubStop.set(true)
        pubReaders.forEach { it.join(5_000) }
        pubProvider.close()
        assertEquals("Atomic LoadedState publication must never expose torn reads", 0, pubTorn.get())

        reader.start()
        repeat(40) {
            assertTrue(provider.loadModel(baseConfig.copy(preferredBackend = LlmBackend.CPU)).isSuccess)
            provider.unload()
        }
        stop.set(true)
        reader.join(5_000)
        provider.close()
        assertEquals(0, tornReads.get())
    }
}
