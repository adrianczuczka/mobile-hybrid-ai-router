package com.hybridai.router.ondevice

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

enum class LocalEngineRuntimeKind(
    val wireValue: String,
    val displayLabel: String,
) {
    LITERT_LM("litert_lm", "LiteRT-LM (.litertlm)"),
    LLAMA_SERVER_HTTP("llama_server_http", "llama-server (HTTP / ADB)"),
    LLAMA_CPP_JNI("llama_cpp_jni", "llama.cpp JNI (.gguf)"),
    ;

    companion object {
        fun fromWireValue(raw: String?): LocalEngineRuntimeKind =
            entries.firstOrNull { it.wireValue == raw } ?: LITERT_LM
    }
}

/**
 * Delegating [LocalLlmEngine] allowing live switching between LiteRT-LM, `llama-server` HTTP (ADB/LAN),
 * and standalone `llama.cpp` JNI without changing `:router-core`, `:telemetry`, or [HybridQueryOrchestrator].
 */
class SwitchableLocalLlmEngine(
    private val engines: Map<LocalEngineRuntimeKind, LocalLlmEngine>,
    initialKind: LocalEngineRuntimeKind = LocalEngineRuntimeKind.LITERT_LM,
) : LocalLlmEngine {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val switchMutex = Mutex()

    private val _activeKind = MutableStateFlow(initialKind)
    val activeKind: StateFlow<LocalEngineRuntimeKind> = _activeKind.asStateFlow()

    private val _availability = MutableStateFlow<EngineState>(EngineState.Unloaded)
    override val availability: StateFlow<EngineState> = _availability.asStateFlow()

    private var mirrorJob: Job? = null

    init {
        require(initialKind in engines) { "Initial engine kind $initialKind missing from map." }
        attachMirror(initialKind)
    }

    private fun currentEngine(): LocalLlmEngine =
        engines[_activeKind.value] ?: error("Missing engine for ${_activeKind.value}")

    fun engineFor(kind: LocalEngineRuntimeKind): LocalLlmEngine? = engines[kind]

    override val runtimeId: String
        get() = currentEngine().runtimeId

    private fun attachMirror(kind: LocalEngineRuntimeKind) {
        mirrorJob?.cancel()
        val target = engines[kind] ?: return
        _availability.value = target.availability.value
        mirrorJob = scope.launch {
            target.availability.collect { state ->
                if (_activeKind.value == kind) {
                    _availability.value = state
                }
            }
        }
    }

    suspend fun selectRuntime(kind: LocalEngineRuntimeKind) = switchMutex.withLock {
        if (kind == _activeKind.value || kind !in engines) return
        runCatching { currentEngine().cancelActiveGeneration() }
        _activeKind.value = kind
        attachMirror(kind)
    }

    override suspend fun loadModel(config: LocalModelConfig): Result<Unit> =
        currentEngine().loadModel(config)

    override fun generateStream(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
    ): Flow<LocalStreamEvent> = currentEngine().generateStream(
        prompt = prompt,
        systemPrompt = systemPrompt,
        maxTokens = maxTokens,
    )

    override fun generateConstrainedStream(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
        jsonSchema: String?,
        disableThinking: Boolean,
    ): Flow<LocalStreamEvent> = currentEngine().generateConstrainedStream(
        prompt = prompt,
        systemPrompt = systemPrompt,
        maxTokens = maxTokens,
        jsonSchema = jsonSchema,
        disableThinking = disableThinking,
    )

    override suspend fun preparePrefilledSession(
        prefaceUserMessage: String,
        systemPrompt: String?,
        maxTokens: Int,
    ): PrefilledLocalSession? = currentEngine().preparePrefilledSession(
        prefaceUserMessage = prefaceUserMessage,
        systemPrompt = systemPrompt,
        maxTokens = maxTokens,
    )

    override suspend fun cancelActiveGeneration() = currentEngine().cancelActiveGeneration()

    override suspend fun unload() = currentEngine().unload()

    override fun close() {
        mirrorJob?.cancel()
        scope.cancel()
        engines.values.forEach { runCatching { it.close() } }
    }
}
