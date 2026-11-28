package com.hybridai.router.app.testutil

import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.LocalModelConfig
import com.hybridai.router.ondevice.LocalStreamEvent
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Deterministic test double for [LocalLlmEngine] (strictly under `src/test/`).
 */
class FakeLocalLlmEngine(
    initialState: EngineState = EngineState.Ready(
        runtime = "litert_lm",
        modelId = "qwen3-0.6b",
        activeBackend = LlmBackend.GPU,
    ),
    override val runtimeId: String = "litert_lm",
    private val onAdvanceMs: (Long) -> Unit = {},
) : LocalLlmEngine {

    private val _availability = MutableStateFlow(initialState)
    override val availability: StateFlow<EngineState> = _availability.asStateFlow()

    val recordedPrompts: MutableList<String> = CopyOnWriteArrayList()
    private val _loadCalls = AtomicInteger(0)
    private val _unloadCalls = AtomicInteger(0)
    private val _cancelCalls = AtomicInteger(0)
    private val _closeCalls = AtomicInteger(0)

    val loadCalls: Int get() = _loadCalls.get()
    val unloadCalls: Int get() = _unloadCalls.get()
    val cancelCalls: Int get() = _cancelCalls.get()
    val closeCalls: Int get() = _closeCalls.get()

    var loadResult: Result<Unit> = Result.success(Unit)
    var simulateGpuFallbackOnLoad: Boolean = false
    var streamGate: CompletableDeferred<Unit>? = null
    private val activeCancelled = AtomicBoolean(false)

    private val scriptedResponders = ArrayDeque<suspend (String, String?, Int) -> List<LocalStreamEvent>>()

    var defaultResponder: suspend (String, String?, Int) -> List<LocalStreamEvent> = { prompt, _, _ ->
        onAdvanceMs(35L)
        val reply = "Local summary response for: ${prompt.take(40)}"
        listOf(
            LocalStreamEvent.Token(text = "Local summary ", tokenIndex = 1),
            LocalStreamEvent.Token(text = "response for: ${prompt.take(40)}", tokenIndex = 2),
            LocalStreamEvent.Completed(
                fullText = reply,
                tokenCount = 8,
                ttftMs = 15.0,
                totalLatencyMs = 35.0,
                decodeTokensPerSec = 180.0,
                meanTokenLogprob = -0.25,
                cancelled = false,
            ),
        )
    }

    fun setEngineState(state: EngineState) {
        _availability.value = state
    }

    fun enqueueResponder(responder: suspend (String, String?, Int) -> List<LocalStreamEvent>) {
        scriptedResponders.addLast(responder)
    }

    fun enqueueTextResponse(
        text: String,
        ttftMs: Double = 15.0,
        totalLatencyMs: Double = 45.0,
        meanTokenLogprob: Double? = -0.3,
        cancelled: Boolean = false,
    ) {
        enqueueResponder { _, _, _ ->
            onAdvanceMs(totalLatencyMs.toLong().coerceAtLeast(1L))
            val parts = if (text.length > 10) {
                listOf(text.substring(0, text.length / 2), text.substring(text.length / 2))
            } else if (text.isNotEmpty()) {
                listOf(text)
            } else {
                emptyList()
            }
            buildList {
                parts.forEachIndexed { idx, chunk ->
                    add(LocalStreamEvent.Token(text = chunk, tokenIndex = idx + 1))
                }
                add(
                    LocalStreamEvent.Completed(
                        fullText = text,
                        tokenCount = parts.size.coerceAtLeast(1),
                        ttftMs = ttftMs,
                        totalLatencyMs = totalLatencyMs,
                        decodeTokensPerSec = 42.0,
                        meanTokenLogprob = meanTokenLogprob,
                        cancelled = cancelled,
                    ),
                )
            }
        }
    }

    override suspend fun loadModel(config: LocalModelConfig): Result<Unit> {
        _loadCalls.incrementAndGet()
        _availability.value = EngineState.Loading(config.modelId, config.preferredBackend)
        return loadResult.onSuccess {
            val activeBackend = if (simulateGpuFallbackOnLoad && config.preferredBackend == LlmBackend.GPU) {
                LlmBackend.CPU
            } else {
                config.preferredBackend
            }
            _availability.value = EngineState.Ready(
                runtime = runtimeId,
                modelId = config.modelId,
                activeBackend = activeBackend,
                fellBackFromGpu = simulateGpuFallbackOnLoad && config.preferredBackend == LlmBackend.GPU,
                fallbackReason = if (simulateGpuFallbackOnLoad) "Simulated GPU init failure" else null,
            )
        }.onFailure { err ->
            _availability.value = EngineState.Error(
                message = err.message ?: "Load failed",
                modelId = config.modelId,
            )
        }
    }

    override fun generateStream(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
    ): Flow<LocalStreamEvent> = flow {
        recordedPrompts.add(prompt)
        activeCancelled.set(false)
        val prevState = _availability.value
        val ready = prevState as? EngineState.Ready
        if (ready == null) {
            emit(
                LocalStreamEvent.Error(
                    code = "ENGINE_NOT_LOADED",
                    message = "Local model is not loaded.",
                    recoverable = true,
                ),
            )
            return@flow
        }

        _availability.value = EngineState.Generating(
            runtime = ready.runtime,
            modelId = ready.modelId,
            activeBackend = ready.activeBackend,
            fellBackFromGpu = ready.fellBackFromGpu,
        )
        try {
            streamGate?.await()
            val responder = if (scriptedResponders.isNotEmpty()) {
                scriptedResponders.removeFirst()
            } else {
                defaultResponder
            }
            val events = responder(prompt, systemPrompt, maxTokens)
            for (event in events) {
                if (activeCancelled.get() && event is LocalStreamEvent.Completed) {
                    emit(event.copy(cancelled = true))
                } else {
                    emit(event)
                }
            }
        } finally {
            if (_availability.value is EngineState.Generating) {
                _availability.value = ready
            }
        }
    }

    override suspend fun cancelActiveGeneration() {
        _cancelCalls.incrementAndGet()
        activeCancelled.set(true)
        streamGate?.complete(Unit)
    }

    override suspend fun unload() {
        _unloadCalls.incrementAndGet()
        _availability.value = EngineState.Unloaded
    }

    override fun close() {
        _closeCalls.incrementAndGet()
        _availability.value = EngineState.Unloaded
    }
}
