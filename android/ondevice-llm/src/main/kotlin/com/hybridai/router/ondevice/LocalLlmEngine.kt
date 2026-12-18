package com.hybridai.router.ondevice

import com.hybridai.router.core.LocalEngineContext
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.serialization.Serializable
import java.io.Closeable

@Serializable
enum class LlmBackend {
    GPU,
    CPU,
    NPU,
}

@Serializable
data class LocalModelConfig(
    val modelId: String,
    val modelPath: String,
    val preferredBackend: LlmBackend = LlmBackend.GPU,
    val fallbackToCpu: Boolean = true,
    val cacheDir: String? = null,
    val maxNumTokens: Int = 2048,
    val topK: Int = 40,
    val topP: Double = 0.95,
    val temperature: Double = 0.7,
    val cpuThreadCount: Int? = null,
) {
    fun validate() {
        require(modelId.isNotBlank()) { "modelId must be non-blank." }
        require(maxNumTokens > 0) { "maxNumTokens must be > 0, got $maxNumTokens." }
        require(topK > 0) { "topK must be > 0, got $topK." }
        require(topP.isFinite() && topP in 0.0..1.0) {
            "topP must be finite and in 0.0..1.0, got $topP."
        }
        require(temperature.isFinite() && temperature >= 0.0) {
            "temperature must be finite and >= 0.0, got $temperature."
        }
        require(cpuThreadCount == null || cpuThreadCount > 0) {
            "cpuThreadCount must be null or > 0, got $cpuThreadCount."
        }
    }
}

sealed interface EngineState {
    data object Unloaded : EngineState

    data class Loading(
        val modelId: String,
        val backend: LlmBackend,
    ) : EngineState

    data class Ready(
        val runtime: String,
        val modelId: String,
        val activeBackend: LlmBackend,
        val fellBackFromGpu: Boolean = false,
        val fallbackReason: String? = null,
    ) : EngineState

    data class Generating(
        val runtime: String,
        val modelId: String,
        val activeBackend: LlmBackend,
        val fellBackFromGpu: Boolean = false,
    ) : EngineState

    data class Error(
        val message: String,
        val modelId: String? = null,
        val recoverable: Boolean = true,
    ) : EngineState
}

sealed interface LocalStreamEvent {
    data class Token(
        val text: String,
        val tokenIndex: Int,
    ) : LocalStreamEvent

    data class Completed(
        val fullText: String,
        val tokenCount: Int,
        val ttftMs: Double?,
        val totalLatencyMs: Double,
        val decodeTokensPerSec: Double?,
        val meanTokenLogprob: Double? = null,
        val maxTokenEntropy: Double? = null,
        val prefix8TokenEntropy: Double? = null,
        val cancelled: Boolean = false,
    ) : LocalStreamEvent

    data class Error(
        val code: String,
        val message: String,
        val recoverable: Boolean = true,
    ) : LocalStreamEvent
}

/**
 * Handle to a speculatively prefilled on-device KV-cache conversation session.
 * Callers MUST either consume via [completeAndStream] or explicitly [discard]/[close] (idempotent).
 */
interface PrefilledLocalSession : Closeable {
    val prefillLatencyMs: Double
    val prefilledTokenCount: Int?
    val isAlive: Boolean

    fun completeAndStream(
        followUpPrompt: String,
        maxTokens: Int = 512,
    ): Flow<LocalStreamEvent>

    suspend fun discard()
}

/**
 * Pluggable on-device LLM inference interface (F4 seam).
 *
 * Primary implementation is [LiteRtLmEngine] backed by Google AI Edge LiteRT-LM (`0.18.0`);
 * future `llama.cpp` JNI or ML Kit Gemini Nano runtimes can implement this exact interface
 * without changing `:router-core`, `:telemetry`, or `:app`.
 */
interface LocalLlmEngine : Closeable {
    val runtimeId: String
    val availability: StateFlow<EngineState>

    suspend fun loadModel(config: LocalModelConfig): Result<Unit>

    fun generateStream(
        prompt: String,
        systemPrompt: String? = null,
        maxTokens: Int = 512,
    ): Flow<LocalStreamEvent>

    /**
     * Optional constrained-decoding seam for structured contracts (such as `offline-first-llm`
     * GBNF JSON Schema decoding and Qwen3 thinking suppression). Engines that do not natively
     * enforce JSON grammars fall back to [generateStream].
     */
    fun generateConstrainedStream(
        prompt: String,
        systemPrompt: String? = null,
        maxTokens: Int = 512,
        jsonSchema: String? = null,
        disableThinking: Boolean = false,
    ): Flow<LocalStreamEvent> = generateStream(
        prompt = prompt,
        systemPrompt = systemPrompt,
        maxTokens = maxTokens,
    )

    suspend fun preparePrefilledSession(
        prefaceUserMessage: String,
        systemPrompt: String? = null,
        maxTokens: Int = 512,
    ): PrefilledLocalSession? = null

    suspend fun cancelActiveGeneration()

    suspend fun unload()
}

fun EngineState.toLocalEngineContext(defaultRuntime: String = "litert_lm"): LocalEngineContext =
    when (this) {
        is EngineState.Ready -> LocalEngineContext(
            runtime = runtime,
            modelId = modelId,
            backend = activeBackend.name,
            isLoaded = true,
        )
        is EngineState.Generating -> LocalEngineContext(
            runtime = runtime,
            modelId = modelId,
            backend = activeBackend.name,
            isLoaded = true,
        )
        else -> LocalEngineContext(
            runtime = defaultRuntime,
            modelId = null,
            backend = "NONE",
            isLoaded = false,
        )
    }
