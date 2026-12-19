package com.hybridai.router.ondevice

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.isActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Callback invoked from native `llama.cpp` JNI as each valid UTF-8 token piece is decoded.
 * Return `false` to abort generation immediately on the native thread.
 */
fun interface LlamaCppTokenListener {
    fun onToken(piece: String, tokenIndex: Int): Boolean
}

data class LlamaCppGenerateOutput(
    val fullText: String,
    val tokenCount: Int,
    val meanTokenLogprob: Double? = null,
    val maxTokenEntropy: Double? = null,
    val prefix8TokenEntropy: Double? = null,
    val cancelled: Boolean = false,
)

/**
 * Native JNI bridge contract for on-device `llama.cpp` GGUF inference (`libllama_offline_jni.so`).
 *
 * Designed as a clean, testable seam so [LlamaCppJniEngine] runs standalone offline on-device
 * once `llama.cpp` is compiled for `arm64-v8a` via Android NDK (`android/ondevice-llm/src/main/cpp/`),
 * while degrading gracefully when the native `.so` is absent in JVM/dev builds.
 */
interface LlamaCppNativeBridge {
    fun isNativeLibraryLoaded(): Boolean
    fun loadModel(modelPath: String, nCtx: Int, nThreads: Int, nGpuLayers: Int): Long
    fun isUsingGpu(handle: Long): Boolean = false
    fun generateStream(
        handle: Long,
        systemPrompt: String,
        userPrompt: String,
        maxTokens: Int,
        temperature: Float,
        jsonSchema: String?,
        disableThinking: Boolean,
        listener: LlamaCppTokenListener?,
    ): LlamaCppGenerateOutput
    fun cancel(handle: Long)
    fun freeModel(handle: Long)
}

class RealLlamaCppNativeBridge : LlamaCppNativeBridge {
    private val loaded: Boolean = runCatching {
        System.loadLibrary("llama_offline_jni")
        true
    }.getOrDefault(false)

    override fun isNativeLibraryLoaded(): Boolean = loaded

    override fun loadModel(modelPath: String, nCtx: Int, nThreads: Int, nGpuLayers: Int): Long =
        nativeLoadModel(modelPath, nCtx, nThreads, nGpuLayers)

    override fun isUsingGpu(handle: Long): Boolean = nativeIsUsingGpu(handle)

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
        val stats = DoubleArray(5)
        val fullText = nativeGenerateStream(
            handle,
            systemPrompt,
            userPrompt,
            maxTokens,
            temperature,
            jsonSchema,
            disableThinking,
            listener,
            stats,
        )
        val tokenCount = stats[3].toInt().coerceAtLeast(0)
        return LlamaCppGenerateOutput(
            fullText = fullText,
            tokenCount = tokenCount,
            meanTokenLogprob = if (tokenCount > 0) stats[0] else null,
            maxTokenEntropy = if (tokenCount > 0) stats[1] else null,
            prefix8TokenEntropy = if (tokenCount > 0) stats[2] else null,
            cancelled = stats[4] >= 0.5,
        )
    }

    override fun cancel(handle: Long) = nativeCancel(handle)
    override fun freeModel(handle: Long) = nativeFreeModel(handle)

    private external fun nativeLoadModel(modelPath: String, nCtx: Int, nThreads: Int, nGpuLayers: Int): Long
    private external fun nativeIsUsingGpu(handle: Long): Boolean
    private external fun nativeGenerateStream(
        handle: Long,
        systemPrompt: String,
        userPrompt: String,
        maxTokens: Int,
        temperature: Float,
        jsonSchema: String?,
        disableThinking: Boolean,
        listener: LlamaCppTokenListener?,
        outStats: DoubleArray,
    ): String
    private external fun nativeCancel(handle: Long)
    private external fun nativeFreeModel(handle: Long)
}

/**
 * Standalone on-device GGUF [LocalLlmEngine] backed by `llama.cpp` Android JNI with native
 * GBNF JSON Schema grammar sampling, live token streaming, and real per-token Shannon entropy
 * for `qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf`.
 */
class LlamaCppJniEngine(
    private val bridge: LlamaCppNativeBridge = RealLlamaCppNativeBridge(),
    private val clockNanos: () -> Long = System::nanoTime,
) : LocalLlmEngine {

    override val runtimeId: String = "llama_cpp_jni"

    private val _availability = MutableStateFlow<EngineState>(EngineState.Unloaded)
    override val availability: StateFlow<EngineState> = _availability.asStateFlow()

    private val lifecycleMutex = Mutex()
    private val closed = AtomicBoolean(false)
    private val nativeHandle = AtomicLong(0L)

    @Volatile
    private var loadedConfig: LocalModelConfig? = null

    override suspend fun loadModel(config: LocalModelConfig): Result<Unit> = lifecycleMutex.withLock {
        if (closed.get()) {
            return Result.failure(IllegalStateException("LlamaCppJniEngine is closed."))
        }
        runCatching { config.validate() }.onFailure { return Result.failure(it) }

        if (!bridge.isNativeLibraryLoaded()) {
            val err = UnsatisfiedLinkError(
                "libllama_offline_jni.so is not bundled in this build. " +
                    "Run ./scripts/setup_llama_cpp.sh and build with -PenableLlamaJni=true " +
                    "(see docs/OFFLINE_FIRST_ANDROID_GUIDE.md), or use llama-server (HTTP / ADB).",
            )
            _availability.value = EngineState.Error(
                message = err.message ?: "Native llama.cpp JNI library missing",
                modelId = config.modelId,
                recoverable = true,
            )
            return Result.failure(err)
        }

        val modelFile = File(config.modelPath)
        if (!modelFile.isFile) {
            val err = FileNotFoundException(
                "GGUF model file not found at ${config.modelPath}. " +
                    "Push it via `adb push` and register it under Settings -> Sideload.",
            )
            _availability.value = EngineState.Error(
                message = err.message ?: "GGUF not found",
                modelId = config.modelId,
                recoverable = true,
            )
            return Result.failure(err)
        }

        _availability.value = EngineState.Loading(
            modelId = config.modelId,
            backend = config.preferredBackend,
        )

        val previous = nativeHandle.getAndSet(0L)
        if (previous != 0L) {
            withContext(Dispatchers.IO) { runCatching { bridge.freeModel(previous) } }
        }

        val threads = config.cpuThreadCount ?: maxOf(4, Runtime.getRuntime().availableProcessors() / 2)
        val nGpuLayers = if (config.preferredBackend == LlmBackend.GPU) 99 else 0
        val handle = withContext(Dispatchers.IO) {
            bridge.loadModel(modelFile.absolutePath, config.maxNumTokens, threads, nGpuLayers)
        }
        if (handle == 0L) {
            val err = IllegalStateException("llama.cpp failed to initialize GGUF: ${modelFile.name}")
            _availability.value = EngineState.Error(
                message = err.message ?: "GGUF load failed",
                modelId = config.modelId,
                recoverable = true,
            )
            return Result.failure(err)
        }

        nativeHandle.set(handle)
        loadedConfig = config
        val gpuActive = runCatching { bridge.isUsingGpu(handle) }.getOrDefault(false)
        val fellBack = config.preferredBackend == LlmBackend.GPU && !gpuActive
        _availability.value = EngineState.Ready(
            runtime = runtimeId,
            modelId = config.modelId,
            activeBackend = if (gpuActive) LlmBackend.GPU else LlmBackend.CPU,
            fellBackFromGpu = fellBack,
            fallbackReason = if (fellBack) "Vulkan GPU unavailable; running on CPU" else null,
        )
        Result.success(Unit)
    }

    override fun generateStream(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
    ): Flow<LocalStreamEvent> = generateConstrainedStream(
        prompt = prompt,
        systemPrompt = systemPrompt,
        maxTokens = maxTokens,
        jsonSchema = null,
        disableThinking = true,
    )

    override fun generateConstrainedStream(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
        jsonSchema: String?,
        disableThinking: Boolean,
    ): Flow<LocalStreamEvent> = channelFlow {
        val handle = nativeHandle.get()
        val cfg = loadedConfig
        if (closed.get() || handle == 0L || cfg == null) {
            send(
                LocalStreamEvent.Error(
                    code = "ENGINE_NOT_LOADED",
                    message = "Load a GGUF model in Settings before generating.",
                    recoverable = true,
                ),
            )
            return@channelFlow
        }

        val startNanos = clockNanos()
        val firstTokenNanos = AtomicLong(0L)
        _availability.value = EngineState.Generating(
            runtime = runtimeId,
            modelId = cfg.modelId,
            activeBackend = cfg.preferredBackend,
        )

        try {
            val listener = LlamaCppTokenListener { piece, tokenIndex ->
                if (!isActive || closed.get()) {
                    false
                } else {
                    firstTokenNanos.compareAndSet(0L, clockNanos())
                    trySend(LocalStreamEvent.Token(text = piece, tokenIndex = tokenIndex))
                    true
                }
            }
            val result = bridge.generateStream(
                handle = handle,
                systemPrompt = systemPrompt.orEmpty(),
                userPrompt = prompt,
                maxTokens = maxTokens,
                temperature = if (jsonSchema != null) 0.0f else cfg.temperature.toFloat(),
                jsonSchema = jsonSchema,
                disableThinking = disableThinking,
                listener = listener,
            )
            val endNanos = clockNanos()
            val totalMs = ((endNanos - startNanos).coerceAtLeast(1L)) / 1_000_000.0
            val firstNanos = firstTokenNanos.get()
            val ttftMs = if (firstNanos > 0L) ((firstNanos - startNanos).coerceAtLeast(1L)) / 1_000_000.0 else totalMs
            val decodeMs = if (firstNanos > 0L) ((endNanos - firstNanos).coerceAtLeast(1L)) / 1_000_000.0 else totalMs
            val tokens = result.tokenCount.coerceAtLeast(1)
            send(
                LocalStreamEvent.Completed(
                    fullText = result.fullText,
                    tokenCount = result.tokenCount,
                    ttftMs = ttftMs,
                    totalLatencyMs = totalMs,
                    decodeTokensPerSec = tokens / (decodeMs / 1000.0),
                    meanTokenLogprob = result.meanTokenLogprob,
                    maxTokenEntropy = result.maxTokenEntropy,
                    prefix8TokenEntropy = result.prefix8TokenEntropy,
                    cancelled = result.cancelled,
                ),
            )
        } catch (ce: CancellationException) {
            runCatching { bridge.cancel(handle) }
            throw ce
        } catch (e: Exception) {
            send(
                LocalStreamEvent.Error(
                    code = "LLAMA_JNI_ERROR",
                    message = e.message ?: "On-device GGUF inference failed",
                    recoverable = true,
                ),
            )
        } finally {
            if (!closed.get() && nativeHandle.get() != 0L) {
                _availability.value = EngineState.Ready(
                    runtime = runtimeId,
                    modelId = cfg.modelId,
                    activeBackend = cfg.preferredBackend,
                )
            }
        }
    }.flowOn(Dispatchers.IO)

    override suspend fun cancelActiveGeneration() {
        val h = nativeHandle.get()
        if (h != 0L) runCatching { bridge.cancel(h) }
    }

    override suspend fun unload() = lifecycleMutex.withLock {
        val h = nativeHandle.getAndSet(0L)
        if (h != 0L) {
            withContext(Dispatchers.IO) { runCatching { bridge.freeModel(h) } }
        }
        loadedConfig = null
        _availability.value = EngineState.Unloaded
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        val h = nativeHandle.getAndSet(0L)
        if (h != 0L) runCatching { bridge.freeModel(h) }
        loadedConfig = null
        _availability.value = EngineState.Unloaded
    }
}
