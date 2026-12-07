package com.hybridai.router.ondevice

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.EmbeddingEngine
import com.google.ai.edge.litertlm.EmbeddingEngineConfig
import com.google.ai.edge.litertlm.EmbeddingOptions
import com.google.ai.edge.litertlm.InputData
import com.hybridai.router.core.SemanticEmbeddingProvider
import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Configuration for loading an external `.litertlm` embedding model (e.g., EmbeddingGemma-300M)
 * via Google AI Edge LiteRT-LM `0.18.0`'s bundled [EmbeddingEngine].
 */
data class LiteRtEmbeddingConfig(
    val modelId: String,
    val modelPath: String,
    val embeddingDimension: Int,
    val preferredBackend: LlmBackend = LlmBackend.CPU,
    val cacheDir: String? = null,
    val maxInputLength: Int? = null,
    val normalize: Boolean = true,
    val insertSpecialTokens: Boolean = true,
    val outputSize: Int? = null,
    val cpuThreadCount: Int = 4,
) {
    init {
        require(modelId.isNotBlank()) { "modelId must not be blank" }
        require(modelPath.isNotBlank()) { "modelPath must not be blank" }
        require(embeddingDimension > 0) { "embeddingDimension must be > 0, got $embeddingDimension" }
        if (maxInputLength != null) {
            require(maxInputLength > 0) { "maxInputLength must be > 0, got $maxInputLength" }
        }
        if (outputSize != null) {
            require(outputSize > 0 && outputSize <= embeddingDimension) {
                "outputSize ($outputSize) must be in 1..$embeddingDimension"
            }
        }
        require(cpuThreadCount > 0) { "cpuThreadCount must be > 0, got $cpuThreadCount" }
    }
}

/**
 * Thin runtime abstraction over `com.google.ai.edge.litertlm.EmbeddingEngine` (`0.18.0`).
 *
 * Production uses [RealLiteRtEmbeddingRuntimeAdapter]. Test doubles belong strictly under `src/test/`.
 * Zero fake or synthetic embeddings exist in `src/main/`.
 */
interface LiteRtEmbeddingRuntimeAdapter {
    fun createAndInitialize(
        config: LiteRtEmbeddingConfig,
        backend: LlmBackend,
    ): LiteRtEmbeddingEngineHandle
}

interface LiteRtEmbeddingEngineHandle : Closeable {
    val isInitialized: Boolean

    fun computeEmbedding(
        text: String,
        normalize: Boolean,
        insertSpecialTokens: Boolean,
        outputSize: Int?,
    ): FloatArray
}

/**
 * Real production adapter wrapping `com.google.ai.edge.litertlm:litertlm-android:0.18.0`
 * [EmbeddingEngine]. Zero additional Gradle dependencies and zero APK size overhead.
 */
class RealLiteRtEmbeddingRuntimeAdapter : LiteRtEmbeddingRuntimeAdapter {

    override fun createAndInitialize(
        config: LiteRtEmbeddingConfig,
        backend: LlmBackend,
    ): LiteRtEmbeddingEngineHandle {
        val liteRtBackend: Backend = when (backend) {
            LlmBackend.GPU -> Backend.GPU()
            LlmBackend.CPU -> Backend.CPU(threadCount = config.cpuThreadCount)
            LlmBackend.NPU -> Backend.NPU()
        }
        val engineConfig = EmbeddingEngineConfig(
            modelPath = config.modelPath,
            backend = liteRtBackend,
            cacheDir = config.cacheDir,
            maxInputLength = config.maxInputLength,
        )
        val engine = EmbeddingEngine(engineConfig)
        // Propagate immediately if initialize() fails without closing an uninitialized engine.
        engine.initialize()
        return RealLiteRtEmbeddingEngineHandle(engine)
    }

    private class RealLiteRtEmbeddingEngineHandle(
        private val engine: EmbeddingEngine,
    ) : LiteRtEmbeddingEngineHandle {
        private val handleLock = Any()
        private var closed: Boolean = false

        override val isInitialized: Boolean
            get() = synchronized(handleLock) {
                !closed && runCatching { engine.isInitialized() }.getOrDefault(false)
            }

        override fun computeEmbedding(
            text: String,
            normalize: Boolean,
            insertSpecialTokens: Boolean,
            outputSize: Int?,
        ): FloatArray = synchronized(handleLock) {
            check(!closed) { "LiteRT EmbeddingEngine handle is closed." }
            val options = EmbeddingOptions(
                normalize = normalize,
                insertSpecialTokens = insertSpecialTokens,
                outputSize = outputSize,
            )
            val response = engine.computeEmbedding(
                contents = listOf(InputData.Text(text)),
                options = options,
            )
            response.embedding
        }

        override fun close() {
            synchronized(handleLock) {
                if (!closed) {
                    closed = true
                    if (runCatching { engine.isInitialized() }.getOrDefault(false)) {
                        engine.close()
                    }
                }
            }
        }
    }
}

/**
 * On-device [SemanticEmbeddingProvider] backed by Google AI Edge LiteRT-LM [EmbeddingEngine] (F26).
 *
 * Supports automatic GPU -> CPU backend fallback on initialization failure, close-once lifecycle
 * safety, atomic immutable state publication, Matryoshka `outputSize` slicing, and graceful `null`
 * return when unloaded or on error so callers (such as `EmbeddingLinearRouterClassifier`) can fall
 * back cleanly to `MlRouterClassifier`.
 */
class LiteRtEmbeddingProvider(
    private val runtimeAdapter: LiteRtEmbeddingRuntimeAdapter = RealLiteRtEmbeddingRuntimeAdapter(),
) : SemanticEmbeddingProvider, Closeable {

    private data class LoadedState(
        val handle: LiteRtEmbeddingEngineHandle,
        val config: LiteRtEmbeddingConfig,
        val backend: LlmBackend,
    )

    private val lock = Any()
    private val closed = AtomicBoolean(false)

    @Volatile
    private var loadedState: LoadedState? = null

    val activeBackend: LlmBackend?
        get() = if (closed.get()) null else loadedState?.backend

    override val providerId: String
        get() {
            val cfg = if (closed.get()) null else loadedState?.config
            return "litert_embedding:${cfg?.modelId ?: "unloaded"}"
        }

    override val embeddingDimension: Int
        get() {
            val cfg = if (closed.get()) null else loadedState?.config
            return cfg?.let { it.outputSize ?: it.embeddingDimension } ?: 0
        }

    override val isAvailable: Boolean
        get() {
            if (closed.get()) return false
            val state = loadedState ?: return false
            return state.handle.isInitialized
        }

    fun loadModel(config: LiteRtEmbeddingConfig): Result<Unit> = synchronized(lock) {
        if (closed.get()) {
            return Result.failure(IllegalStateException("LiteRtEmbeddingProvider is already closed."))
        }
        unloadLocked()

        var chosenBackend = config.preferredBackend
        val handle = try {
            runtimeAdapter.createAndInitialize(config, chosenBackend)
        } catch (gpuOrPrimaryErr: Throwable) {
            if (closed.get()) {
                return Result.failure(
                    IllegalStateException(
                        "LiteRtEmbeddingProvider was closed during model load.",
                        gpuOrPrimaryErr,
                    ),
                )
            }
            if (chosenBackend == LlmBackend.GPU) {
                chosenBackend = LlmBackend.CPU
                try {
                    runtimeAdapter.createAndInitialize(config, chosenBackend)
                } catch (cpuErr: Throwable) {
                    cpuErr.addSuppressed(gpuOrPrimaryErr)
                    return Result.failure(cpuErr)
                }
            } else {
                return Result.failure(gpuOrPrimaryErr)
            }
        }

        if (closed.get()) {
            runCatching { handle.close() }
            return Result.failure(IllegalStateException("LiteRtEmbeddingProvider was closed during model load."))
        }

        loadedState = LoadedState(
            handle = handle,
            config = config,
            backend = chosenBackend,
        )
        Result.success(Unit)
    }

    override fun embed(text: String): DoubleArray? {
        if (text.isBlank()) return null
        return synchronized(lock) {
            if (closed.get()) return null
            val state = loadedState ?: return null
            val handle = state.handle
            val cfg = state.config
            if (!handle.isInitialized) return null

            val raw = runCatching {
                handle.computeEmbedding(
                    text = text,
                    normalize = cfg.normalize,
                    insertSpecialTokens = cfg.insertSpecialTokens,
                    outputSize = cfg.outputSize,
                )
            }.getOrNull() ?: return null

            val expectedDim = cfg.outputSize ?: cfg.embeddingDimension
            if (raw.isEmpty() || raw.size != expectedDim) {
                return null
            }
            val result = DoubleArray(raw.size)
            for (i in raw.indices) {
                val d = raw[i].toDouble()
                if (!d.isFinite()) {
                    return null
                }
                result[i] = d
            }
            result
        }
    }

    fun unload() {
        synchronized(lock) {
            unloadLocked()
        }
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            synchronized(lock) {
                unloadLocked()
            }
        }
    }

    private fun unloadLocked() {
        val state = loadedState
        loadedState = null
        if (state != null) {
            runCatching { state.handle.close() }
        }
    }
}
