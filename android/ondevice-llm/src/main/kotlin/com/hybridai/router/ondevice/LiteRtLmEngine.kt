package com.hybridai.router.ondevice

import android.os.SystemClock
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File
import java.io.FileNotFoundException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * Production on-device LLM engine powered by Google AI Edge LiteRT-LM (`0.18.0`).
 *
 * Concurrency & native safety invariants:
 * - All native `Engine` / `Conversation` calls execute strictly on a dedicated single-thread
 *   executor (`litert-lm-engine`) bridged directly via [CompletableDeferred] (preventing coroutine
 *   hangs on `shutdownNow()` and caller `Job` poisoning on rejection).
 * - A lightweight non-blocking `stateLock` governs `engineClosed`, native handle/generation
 *   ownership, teardown accounting, pending task drains, and every write to `_availability`
 *   (monotonic `EngineState.Unloaded` after `close()`).
 * - `lifecycleMutex` coordinates lifecycle transitions and is NEVER held while awaiting streaming
 *   callbacks or acquired by `close()` (acyclic wait-for DAG -> deadlock-free).
 * - On cancellation, unload, or `close()`, enforces `cancelProcess() -> settled -> conversation.close() -> engine.close()`
 *   with strictly-once native closes on `litert-lm-engine`.
 * - Automatic `GPU -> CPU` fallback when OpenCL/GPU initialization fails (never closing a failed
 *   uninitialized GPU handle, and never falling back when cancelled or closed).
 */
class LiteRtLmEngine(
    private val runtimeAdapter: LiteRtRuntimeAdapter = RealLiteRtRuntimeAdapter(),
    private val clockNanos: () -> Long = SystemClock::elapsedRealtimeNanos,
    private val cancelSettleTimeoutMs: Long = DEFAULT_CANCEL_SETTLE_TIMEOUT_MS,
) : LocalLlmEngine {

    private class EngineShutdownException :
        IllegalStateException("LiteRtLmEngine has already been closed.")

    private class ActiveGeneration(
        val conversation: LiteRtConversationHandle,
        val closeChannel: () -> Unit,
        val settled: CompletableDeferred<Unit> = CompletableDeferred(),
        val settledLatch: CountDownLatch = CountDownLatch(1),
        val cancelRequested: AtomicBoolean = AtomicBoolean(false),
        val terminalEmitted: AtomicBoolean = AtomicBoolean(false),
        private val cancelProcessInvoked: AtomicBoolean = AtomicBoolean(false),
        private val conversationClosed: AtomicBoolean = AtomicBoolean(false),
    ) {
        val isCancelProcessInvoked: Boolean
            get() = cancelProcessInvoked.get()

        val isConversationClosed: Boolean
            get() = conversationClosed.get()

        fun markSettled() {
            settled.complete(Unit)
            settledLatch.countDown()
        }

        /** Must run strictly on `litert-lm-engine`. Guarantees native `cancelProcess()` runs at most once. */
        fun invokeCancelProcessOnceOnEngineThread() {
            if (!settled.isCompleted && cancelProcessInvoked.compareAndSet(false, true)) {
                runCatching { conversation.cancelProcess() }
            }
        }

        /** Guarantees native `conversation.close()` runs at most once. */
        fun closeConversationOnce() {
            if (conversationClosed.compareAndSet(false, true)) {
                runCatching { conversation.close() }
            }
        }
    }

    private class GenerationStartException(
        val code: String,
        message: String,
        cause: Throwable? = null,
    ) : RuntimeException(message, cause)

    private data class StartSnapshot(
        val handle: LiteRtEngineHandle,
        val config: LocalModelConfig,
        val backend: LlmBackend,
        val fellBackFromGpu: Boolean,
    )

    private data class CloseSnapshot(
        val gen: ActiveGeneration?,
        val prefill: ActivePrefilledSession?,
        val handle: LiteRtEngineHandle?,
        val needsTeardownBarrier: Boolean,
    )

    private inner class ActivePrefilledSession(
        val conversation: LiteRtConversationHandle,
        val ownerEngineHandle: LiteRtEngineHandle,
        override val prefillLatencyMs: Double,
        override val prefilledTokenCount: Int?,
        val conversationClosed: AtomicBoolean = AtomicBoolean(false),
    ) : PrefilledLocalSession {
        private val sessionState = AtomicInteger(PREFILL_STATE_OPEN)
        private val streamCallerReserved = AtomicBoolean(false)

        override val isAlive: Boolean
            get() = !isEngineClosed() &&
                sessionState.get() == PREFILL_STATE_OPEN &&
                !conversationClosed.get() &&
                conversation.isAlive

        fun isAlreadyClaimedOrClosed(): Boolean =
            sessionState.get() != PREFILL_STATE_OPEN || conversationClosed.get()

        fun tryReserveStreamCaller(): Boolean =
            !isAlreadyClaimedOrClosed() && streamCallerReserved.compareAndSet(false, true)

        fun tryClaimForGeneration(): Boolean =
            sessionState.compareAndSet(PREFILL_STATE_OPEN, PREFILL_STATE_CLAIMED)

        fun tryMarkClosedFromOpen(): Boolean =
            sessionState.compareAndSet(PREFILL_STATE_OPEN, PREFILL_STATE_CLOSED)

        /** Must run strictly on `litert-lm-engine`. Guarantees native `conversation.close()` runs at most once. */
        fun closeConversationOnce() {
            if (conversationClosed.compareAndSet(false, true)) {
                runCatching { conversation.close() }
            }
        }

        override fun completeAndStream(
            followUpPrompt: String,
            maxTokens: Int,
        ): Flow<LocalStreamEvent> = streamFromPrefilledSession(
            session = this,
            followUpPrompt = followUpPrompt,
            maxTokens = maxTokens,
        )

        override suspend fun discard() {
            discardPrefilledSession(this)
        }

        override fun close() {
            closePrefilledSessionBlocking(this)
        }
    }

    override val runtimeId: String = RUNTIME_ID

    private val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "litert-lm-engine").apply {
            isDaemon = true
            engineThread = this
        }
    }

    @Volatile
    private var engineThread: Thread? = null

    private val lifecycleMutex = Mutex()
    private val stateLock = Any()

    private val _availability = MutableStateFlow<EngineState>(EngineState.Unloaded)
    override val availability: StateFlow<EngineState> = _availability.asStateFlow()

    // --- ALL mutable state below is guarded STRICTLY by synchronized(stateLock) ---
    private var engineClosed: Boolean = false
    private var engineHandle: LiteRtEngineHandle? = null
    private var loadedConfig: LocalModelConfig? = null
    private var activeBackend: LlmBackend? = null
    private var fellBackFromGpu: Boolean = false
    private var fallbackReason: String? = null
    private var activeGeneration: ActiveGeneration? = null
    private var activePrefilledSession: ActivePrefilledSession? = null
    private var inFlightTeardowns: Int = 0
    private val pendingEngineTasks: MutableSet<() -> Unit> = LinkedHashSet()

    private fun isEngineClosed(): Boolean = synchronized(stateLock) { engineClosed }

    private fun hasLoadedEngine(): Boolean = synchronized(stateLock) { engineHandle != null }

    /** Must only be called while holding [stateLock]. */
    private fun clearLoadedStateInsideLock() {
        engineHandle = null
        loadedConfig = null
        activeBackend = null
        fellBackFromGpu = false
        fallbackReason = null
    }

    /** Must only be called while holding [stateLock]. */
    private fun restoreReadyStateInsideLock() {
        val h = engineHandle
        val cfg = loadedConfig
        val backend = activeBackend
        if (!engineClosed && h != null && cfg != null && backend != null) {
            _availability.value = EngineState.Ready(
                runtime = runtimeId,
                modelId = cfg.modelId,
                activeBackend = backend,
                fellBackFromGpu = fellBackFromGpu,
                fallbackReason = fallbackReason,
            )
        }
    }

    /**
     * Executes [block] strictly on the single-thread `litert-lm-engine` executor.
     *
     * - Never cancels or corrupts the caller's coroutine Job when [close] shuts down `executor`
     *   (throws [EngineShutdownException] instead of `ExecutorCoroutineDispatcherImpl`'s
     *   `CancellationException("The task was rejected")`).
     * - Never hangs if `executor.shutdownNow()` drains queued tasks (`close()` invokes all
     *   remaining [pendingEngineTasks] callbacks).
     * - If the caller cancels BEFORE [block] starts, [block] is skipped immediately.
     * - If the caller cancels AFTER [block] starts, waits non-cancellably for [block] to finish
     *   and invokes [onCancelledAfterSuccess] if [block] returned a value before observing cancellation.
     */
    private suspend fun <T> runOnEngineThread(
        onCancelledAfterSuccess: (suspend (T) -> Unit)? = null,
        block: (callerCancelled: AtomicBoolean) -> T,
    ): T {
        currentCoroutineContext().ensureActive()

        val taskState = AtomicInteger(TASK_PENDING)
        val callerCancelled = AtomicBoolean(false)
        val completed = CompletableDeferred<Result<T>>()

        val abortOnShutdown: () -> Unit = {
            if (taskState.compareAndSet(TASK_PENDING, TASK_ABORTED)) {
                completed.complete(Result.failure(EngineShutdownException()))
            }
        }

        val accepted = synchronized(stateLock) {
            if (engineClosed) {
                false
            } else {
                pendingEngineTasks.add(abortOnShutdown)
                true
            }
        }
        if (!accepted) {
            throw EngineShutdownException()
        }

        val runnable = Runnable {
            synchronized(stateLock) {
                pendingEngineTasks.remove(abortOnShutdown)
            }
            if (!taskState.compareAndSet(TASK_PENDING, TASK_RUNNING)) {
                return@Runnable
            }
            val result: Result<T> = try {
                Result.success(block(callerCancelled))
            } catch (t: Throwable) {
                Result.failure(t)
            }
            completed.complete(result)
        }

        try {
            executor.execute(runnable)
        } catch (_: RejectedExecutionException) {
            synchronized(stateLock) {
                pendingEngineTasks.remove(abortOnShutdown)
            }
            abortOnShutdown()
        }

        val result: Result<T> = try {
            completed.await()
        } catch (ce: CancellationException) {
            callerCancelled.set(true)
            if (taskState.compareAndSet(TASK_PENDING, TASK_ABORTED)) {
                synchronized(stateLock) {
                    pendingEngineTasks.remove(abortOnShutdown)
                }
                completed.complete(Result.failure(ce))
                throw ce
            }
            val finishedResult = withContext(NonCancellable) {
                completed.await()
            }
            if (finishedResult.isSuccess && onCancelledAfterSuccess != null) {
                withContext(NonCancellable) {
                    onCancelledAfterSuccess(finishedResult.getOrThrow())
                }
            }
            throw ce
        }

        return result.getOrElse { throw it }
    }

    /**
     * Executes a non-cancellable action on `litert-lm-engine` if the engine is not yet closed.
     * Returns `true` iff [block] actually ran on `litert-lm-engine`; `false` if skipped due to
     * shutdown/rejection/drain. Never throws `CancellationException`, never hangs on `shutdownNow()`.
     */
    private suspend fun runNonCancellableOnEngineThreadIfOpen(
        trackAsTeardown: Boolean = false,
        block: () -> Unit,
    ): Boolean = withContext(NonCancellable) {
        val taskStarted = AtomicBoolean(false)
        val done = CompletableDeferred<Boolean>()
        val onShutdownDrop: () -> Unit = {
            if (taskStarted.compareAndSet(false, true)) {
                if (trackAsTeardown) {
                    synchronized(stateLock) { inFlightTeardowns-- }
                }
                done.complete(false)
            }
        }

        val accepted = synchronized(stateLock) {
            if (engineClosed) {
                false
            } else {
                pendingEngineTasks.add(onShutdownDrop)
                if (trackAsTeardown) {
                    inFlightTeardowns++
                }
                true
            }
        }
        if (!accepted) {
            return@withContext false
        }

        try {
            executor.execute {
                synchronized(stateLock) {
                    pendingEngineTasks.remove(onShutdownDrop)
                }
                if (!taskStarted.compareAndSet(false, true)) {
                    return@execute
                }
                try {
                    runCatching { block() }
                } finally {
                    if (trackAsTeardown) {
                        synchronized(stateLock) { inFlightTeardowns-- }
                    }
                    done.complete(true)
                }
            }
        } catch (_: RejectedExecutionException) {
            synchronized(stateLock) {
                pendingEngineTasks.remove(onShutdownDrop)
            }
            onShutdownDrop()
        }

        done.await()
    }

    /**
     * Closes an orphan native resource strictly ONCE: prefers `litert-lm-engine` via
     * [withContext]`(NonCancellable)` even inside an already-cancelled coroutine, and falls back
     * directly ONLY if `executor` rejected or drained the task before the lambda ever entered.
     */
    private suspend fun closeOrphanResource(closeAction: () -> Unit) {
        val closedOnce = AtomicBoolean(false)
        val ranOnEngineThread = runNonCancellableOnEngineThreadIfOpen(trackAsTeardown = true) {
            if (closedOnce.compareAndSet(false, true)) {
                runCatching { closeAction() }
            }
        }
        if (!ranOnEngineThread && closedOnce.compareAndSet(false, true)) {
            runCatching { closeAction() }
        }
    }

    override suspend fun loadModel(config: LocalModelConfig): Result<Unit> {
        if (isEngineClosed()) {
            return Result.failure(IllegalStateException("LiteRtLmEngine has already been closed."))
        }

        // Validate config and model file BEFORE touching any existing loaded engineHandle
        val configError = runCatching { config.validate() }.exceptionOrNull()
        if (configError != null) {
            lifecycleMutex.withLock {
                synchronized(stateLock) {
                    if (!engineClosed && engineHandle == null) {
                        _availability.value = EngineState.Error(
                            message = configError.message ?: "Invalid LocalModelConfig",
                            modelId = config.modelId.ifBlank { null },
                            recoverable = true,
                        )
                    }
                }
            }
            return Result.failure(configError)
        }

        val modelFile = File(config.modelPath)
        if (!modelFile.isFile) {
            val err = FileNotFoundException(
                "Model file does not exist or is not a regular file: ${config.modelPath}",
            )
            lifecycleMutex.withLock {
                synchronized(stateLock) {
                    if (!engineClosed && engineHandle == null) {
                        _availability.value = EngineState.Error(
                            message = err.message ?: "Missing model file",
                            modelId = config.modelId,
                            recoverable = true,
                        )
                    }
                }
            }
            return Result.failure(err)
        }

        return lifecycleMutex.withLock {
            if (isEngineClosed()) {
                return@withLock Result.failure(IllegalStateException("LiteRtLmEngine has already been closed."))
            }

            val hasExisting = synchronized(stateLock) {
                activeGeneration != null || activePrefilledSession != null || engineHandle != null
            }
            if (hasExisting) {
                unloadLocked()
            }
            currentCoroutineContext().ensureActive()

            val enteredLoading = synchronized(stateLock) {
                if (engineClosed) {
                    false
                } else {
                    _availability.value = EngineState.Loading(config.modelId, config.preferredBackend)
                    true
                }
            }
            if (!enteredLoading) {
                return@withLock Result.failure(IllegalStateException("LiteRtLmEngine has already been closed."))
            }

            try {
                try {
                    initAndPublishBackendLocked(
                        config = config,
                        backend = config.preferredBackend,
                        fellBackFromGpu = false,
                        fallbackReason = null,
                    )
                    return@withLock Result.success(Unit)
                } catch (ce: CancellationException) {
                    throw ce
                } catch (_: EngineShutdownException) {
                    return@withLock Result.failure(IllegalStateException("LiteRtLmEngine has already been closed."))
                } catch (primaryErr: Throwable) {
                    // External caller cancellation never falls back to CPU
                    currentCoroutineContext().ensureActive()
                    // Engine closed mid-init (e.g., shutdownNow interrupted GPU init): never fall back to CPU!
                    if (isEngineClosed()) {
                        return@withLock Result.failure(IllegalStateException("LiteRtLmEngine has already been closed."))
                    }

                    if (config.preferredBackend == LlmBackend.GPU && config.fallbackToCpu) {
                        val enteredCpuLoading = synchronized(stateLock) {
                            if (engineClosed) {
                                false
                            } else {
                                _availability.value = EngineState.Loading(config.modelId, LlmBackend.CPU)
                                true
                            }
                        }
                        if (!enteredCpuLoading) {
                            return@withLock Result.failure(
                                IllegalStateException("LiteRtLmEngine has already been closed."),
                            )
                        }

                        val reason = primaryErr.message ?: primaryErr::class.java.simpleName
                        try {
                            initAndPublishBackendLocked(
                                config = config,
                                backend = LlmBackend.CPU,
                                fellBackFromGpu = true,
                                fallbackReason = reason,
                            )
                            return@withLock Result.success(Unit)
                        } catch (ce: CancellationException) {
                            throw ce
                        } catch (_: EngineShutdownException) {
                            return@withLock Result.failure(
                                IllegalStateException("LiteRtLmEngine has already been closed."),
                            )
                        } catch (cpuErr: Throwable) {
                            currentCoroutineContext().ensureActive()
                            if (isEngineClosed()) {
                                return@withLock Result.failure(
                                    IllegalStateException("LiteRtLmEngine has already been closed."),
                                )
                            }
                            synchronized(stateLock) {
                                if (!engineClosed) {
                                    _availability.value = EngineState.Error(
                                        message = "GPU init failed (${primaryErr.message}); CPU fallback also failed (${cpuErr.message})",
                                        modelId = config.modelId,
                                        recoverable = true,
                                    )
                                }
                            }
                            return@withLock Result.failure(cpuErr)
                        }
                    }

                    synchronized(stateLock) {
                        if (!engineClosed) {
                            _availability.value = EngineState.Error(
                                message = primaryErr.message ?: "Failed to initialize LiteRT-LM engine",
                                modelId = config.modelId,
                                recoverable = true,
                            )
                        }
                    }
                    return@withLock Result.failure(primaryErr)
                }
            } catch (ce: CancellationException) {
                synchronized(stateLock) {
                    if (!engineClosed && engineHandle == null) {
                        _availability.value = EngineState.Unloaded
                    }
                }
                throw ce
            } catch (_: EngineShutdownException) {
                Result.failure(IllegalStateException("LiteRtLmEngine has already been closed."))
            } catch (t: Throwable) {
                if (isEngineClosed()) {
                    return@withLock Result.failure(IllegalStateException("LiteRtLmEngine has already been closed."))
                }
                synchronized(stateLock) {
                    if (!engineClosed) {
                        _availability.value = EngineState.Error(
                            message = t.message ?: "Unexpected error loading model",
                            modelId = config.modelId,
                            recoverable = true,
                        )
                    }
                }
                Result.failure(t)
            }
        }
    }

    private suspend fun initAndPublishBackendLocked(
        config: LocalModelConfig,
        backend: LlmBackend,
        fellBackFromGpu: Boolean,
        fallbackReason: String?,
    ) {
        runOnEngineThread<LiteRtEngineHandle>(
            onCancelledAfterSuccess = { publishedHandle ->
                // Caller cancelled in the 1-ns window AFTER block() published engineHandle.
                // Reclaim atomically inside litert-lm-engine if close() has not already claimed it!
                closeOrphanResource {
                    val owned = synchronized(stateLock) {
                        if (engineHandle === publishedHandle) {
                            clearLoadedStateInsideLock()
                            if (!engineClosed) {
                                _availability.value = EngineState.Unloaded
                            }
                            true
                        } else {
                            false
                        }
                    }
                    if (owned) {
                        publishedHandle.close()
                    }
                }
            },
        ) { callerCancelled ->
            // Running strictly on litert-lm-engine!
            if (isEngineClosed()) {
                throw EngineShutdownException()
            }
            if (callerCancelled.get()) {
                throw CancellationException("Model load cancelled before initialization")
            }

            val handle = runtimeAdapter.createAndInitializeEngine(config, backend)

            // Atomically check engineClosed & callerCancelled AND publish under stateLock!
            val abortReason: Throwable? = synchronized(stateLock) {
                when {
                    engineClosed -> EngineShutdownException()
                    callerCancelled.get() -> CancellationException("Model load cancelled during initialization")
                    else -> {
                        engineHandle = handle
                        loadedConfig = config
                        activeBackend = backend
                        this.fellBackFromGpu = fellBackFromGpu
                        this.fallbackReason = fallbackReason
                        _availability.value = EngineState.Ready(
                            runtime = runtimeId,
                            modelId = config.modelId,
                            activeBackend = backend,
                            fellBackFromGpu = fellBackFromGpu,
                            fallbackReason = fallbackReason,
                        )
                        null
                    }
                }
            }
            if (abortReason != null) {
                // Close orphan directly on litert-lm-engine — strictly ONCE, 100% single-thread affinity!
                runCatching { handle.close() }
                throw abortReason
            }
            handle
        }
    }

    override fun generateStream(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
    ): Flow<LocalStreamEvent> = callbackFlow {
        if (maxTokens <= 0) {
            trySend(
                LocalStreamEvent.Error(
                    code = "INVALID_MAX_TOKENS",
                    message = "maxTokens must be > 0, got $maxTokens.",
                    recoverable = true,
                ),
            )
            close()
            return@callbackFlow
        }

        val startNanos = clockNanos()
        val firstTokenNanos = AtomicLong(-1L)
        val tokenCounter = AtomicInteger(0)
        val fullText = StringBuilder()

        val generation: ActiveGeneration = try {
            startGeneration(
                prompt = prompt,
                systemPrompt = systemPrompt,
                maxTokens = maxTokens,
                startNanos = startNanos,
                firstTokenNanos = firstTokenNanos,
                tokenCounter = tokenCounter,
                fullText = fullText,
                emitEvent = { event -> trySend(event) },
                closeChannel = { close() },
            )
        } catch (ce: CancellationException) {
            throw ce
        } catch (exc: GenerationStartException) {
            trySend(
                LocalStreamEvent.Error(
                    code = exc.code,
                    message = exc.message ?: "Cannot start generation",
                    recoverable = true,
                ),
            )
            close()
            return@callbackFlow
        } catch (exc: Throwable) {
            trySend(
                LocalStreamEvent.Error(
                    code = if (isEngineClosed() || !hasLoadedEngine()) "ENGINE_NOT_LOADED" else "CONVERSATION_INIT_FAILED",
                    message = exc.message ?: "Cannot start generation",
                    recoverable = true,
                ),
            )
            close()
            return@callbackFlow
        }

        try {
            awaitClose {
                // Downstream collector cancelled: non-blocking cancelProcess dispatch onto litert-lm-engine
                if (!generation.settled.isCompleted) {
                    generation.cancelRequested.set(true)
                    if (!generation.isCancelProcessInvoked && !isEngineClosed()) {
                        runCatching {
                            executor.execute {
                                generation.invokeCancelProcessOnceOnEngineThread()
                            }
                        }
                    }
                }
            }
        } finally {
            withContext(NonCancellable) {
                settleAndCloseGeneration(generation)
            }
        }
    }.buffer(Channel.UNLIMITED)

    private suspend fun startGeneration(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
        startNanos: Long,
        firstTokenNanos: AtomicLong,
        tokenCounter: AtomicInteger,
        fullText: StringBuilder,
        emitEvent: (LocalStreamEvent) -> Unit,
        closeChannel: () -> Unit,
    ): ActiveGeneration {
        // Cancel any previously active generation outside lifecycleMutex first to minimize lock hold time
        cancelActiveGeneration()

        return lifecycleMutex.withLock {
            val staleGen = synchronized(stateLock) {
                if (engineClosed) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "LiteRtLmEngine has already been closed.")
                }
                if (engineHandle == null || loadedConfig == null || activeBackend == null) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "Local LLM engine is not loaded.")
                }
                activeGeneration
            }
            if (staleGen != null) {
                cancelAndSettleLocked(staleGen)
            }
            evictActivePrefilledSessionIfAny()

            // Re-snapshot under stateLock after settling staleGen (close() may have raced during settle!)
            val snap = synchronized(stateLock) {
                if (engineClosed) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "LiteRtLmEngine has already been closed.")
                }
                val h = engineHandle
                val c = loadedConfig
                val b = activeBackend
                if (h == null || c == null || b == null) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "Local LLM engine is not loaded.")
                }
                StartSnapshot(h, c, b, fellBackFromGpu)
            }

            // SINGLE ATOMIC litert-lm-engine block:
            // Step 1 (verify open/initialized) -> Step 2 (createConversation)
            // -> Step 3 (atomic stateLock publish) -> Step 4 (re-check + sendMessageAsync)
            // Eliminates BOTH Window A (createConversation + close) AND Window B (cancelProcess before sendMessageAsync)!
            try {
                runOnEngineThread<ActiveGeneration>(
                    onCancelledAfterSuccess = { startedGen ->
                        // Collector cancelled in the 1-ns window after sendMessageAsync() succeeded:
                        // must cancelProcess -> settle -> closeConversation -> restore Ready (lifecycleMutex already held!)
                        cancelAndSettleLocked(startedGen)
                    },
                ) { callerCancelled ->
                    // Step 1: Verify open & initialized on litert-lm-engine
                    val currentHandle = synchronized(stateLock) {
                        if (engineClosed) {
                            throw EngineShutdownException()
                        }
                        val h = engineHandle
                        if (h == null || h !== snap.handle) {
                            throw GenerationStartException("ENGINE_NOT_LOADED", "Local LLM engine is not loaded.")
                        }
                        h
                    }
                    if (callerCancelled.get()) {
                        throw CancellationException("Generation cancelled before conversation creation")
                    }
                    if (!currentHandle.isInitialized) {
                        throw GenerationStartException("ENGINE_NOT_LOADED", "Local LLM engine is not loaded.")
                    }

                    // Step 2: Create native conversation on litert-lm-engine
                    val conversation = try {
                        currentHandle.createConversation(
                            systemPrompt = systemPrompt,
                            samplerTopK = snap.config.topK,
                            samplerTopP = snap.config.topP,
                            samplerTemperature = snap.config.temperature,
                            maxOutputTokens = maxTokens,
                        )
                    } catch (t: Throwable) {
                        if (isEngineClosed()) {
                            throw EngineShutdownException()
                        }
                        throw GenerationStartException(
                            code = "CONVERSATION_INIT_FAILED",
                            message = t.message ?: "Failed to create conversation",
                            cause = t,
                        )
                    }

                    // Step 3: Atomically check closed/cancelled/handle AND publish activeGeneration + Generating
                    val activeGen = ActiveGeneration(
                        conversation = conversation,
                        closeChannel = closeChannel,
                    )
                    val publishAbort: Throwable? = synchronized(stateLock) {
                        when {
                            engineClosed -> EngineShutdownException()
                            callerCancelled.get() -> CancellationException(
                                "Generation cancelled during conversation creation",
                            )
                            engineHandle !== currentHandle -> GenerationStartException(
                                "ENGINE_NOT_LOADED",
                                "Local LLM engine is not loaded.",
                            )
                            else -> {
                                activeGeneration = activeGen
                                _availability.value = EngineState.Generating(
                                    runtime = runtimeId,
                                    modelId = snap.config.modelId,
                                    activeBackend = snap.backend,
                                    fellBackFromGpu = snap.fellBackFromGpu,
                                )
                                null
                            }
                        }
                    }
                    if (publishAbort != null) {
                        // Close orphan conversation right here on litert-lm-engine — strictly BEFORE any queued handle.close()!
                        activeGen.markSettled()
                        activeGen.closeConversationOnce()
                        throw publishAbort
                    }

                    // Step 4: Guard Window B — check if close() or cancelActiveGeneration() arrived
                    // in the nanosecond between Step 3 publication and sendMessageAsync().
                    if (isEngineClosed() || activeGen.cancelRequested.get() || callerCancelled.get()) {
                        activeGen.markSettled() // Immediately unblocks close()'s settledLatch.await()!
                        synchronized(stateLock) {
                            if (activeGeneration === activeGen) {
                                activeGeneration = null
                                restoreReadyStateInsideLock()
                            }
                        }
                        activeGen.closeConversationOnce()
                        when {
                            isEngineClosed() -> throw EngineShutdownException()
                            else -> throw CancellationException("Generation cancelled before prompt dispatch")
                        }
                    }

                    dispatchMessageOnEngineThread(
                        activeGen = activeGen,
                        prompt = prompt,
                        maxTokens = maxTokens,
                        startNanos = startNanos,
                        firstTokenNanos = firstTokenNanos,
                        tokenCounter = tokenCounter,
                        fullText = fullText,
                        emitEvent = emitEvent,
                    )
                    activeGen
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (se: EngineShutdownException) {
                throw GenerationStartException(
                    "ENGINE_NOT_LOADED",
                    se.message ?: "LiteRtLmEngine has already been closed.",
                    se,
                )
            } catch (gse: GenerationStartException) {
                throw gse
            } catch (t: Throwable) {
                if (isEngineClosed()) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "LiteRtLmEngine has already been closed.", t)
                }
                throw GenerationStartException(
                    code = "CONVERSATION_INIT_FAILED",
                    message = t.message ?: "Cannot start generation",
                    cause = t,
                )
            }
        }
    }

    override suspend fun preparePrefilledSession(
        prefaceUserMessage: String,
        systemPrompt: String?,
        maxTokens: Int,
    ): PrefilledLocalSession? {
        if (prefaceUserMessage.isBlank() || maxTokens <= 0 || isEngineClosed()) {
            return null
        }

        return lifecycleMutex.withLock {
            val canStart = synchronized(stateLock) {
                !engineClosed &&
                    engineHandle != null &&
                    loadedConfig != null &&
                    activeBackend != null &&
                    activeGeneration == null
            }
            if (!canStart) {
                return@withLock null
            }

            evictActivePrefilledSessionIfAny()

            val snap = synchronized(stateLock) {
                if (engineClosed || activeGeneration != null) {
                    return@withLock null
                }
                val h = engineHandle
                val c = loadedConfig
                val b = activeBackend
                if (h == null || c == null || b == null) {
                    return@withLock null
                }
                StartSnapshot(h, c, b, fellBackFromGpu)
            }

            try {
                runOnEngineThread<ActivePrefilledSession?>(
                    onCancelledAfterSuccess = { orphanSession ->
                        if (orphanSession != null) {
                            discardPrefilledSession(orphanSession)
                        }
                    },
                ) { callerCancelled ->
                    val currentHandle = synchronized(stateLock) {
                        if (engineClosed) {
                            throw EngineShutdownException()
                        }
                        val h = engineHandle
                        if (h == null || h !== snap.handle || activeGeneration != null) {
                            return@runOnEngineThread null
                        }
                        h
                    }
                    if (callerCancelled.get()) {
                        throw CancellationException("Speculative prefill cancelled before conversation creation")
                    }
                    if (!currentHandle.isInitialized) {
                        return@runOnEngineThread null
                    }

                    val prefillStartNanos = clockNanos()
                    val conversation = currentHandle.createConversation(
                        systemPrompt = systemPrompt,
                        samplerTopK = snap.config.topK,
                        samplerTopP = snap.config.topP,
                        samplerTemperature = snap.config.temperature,
                        maxOutputTokens = maxTokens,
                        initialMessages = listOf(prefaceUserMessage),
                        prefillPrefaceOnInit = true,
                    )
                    val prefillEndNanos = clockNanos()
                    val prefillLatencyMs = ((prefillEndNanos - prefillStartNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
                    val tokenCount = runCatching { conversation.tokenCount }.getOrNull()

                    val session = ActivePrefilledSession(
                        conversation = conversation,
                        ownerEngineHandle = currentHandle,
                        prefillLatencyMs = prefillLatencyMs,
                        prefilledTokenCount = tokenCount,
                    )

                    var prevPrefill: ActivePrefilledSession? = null
                    var cancelledDuringCreate = false
                    val published = synchronized(stateLock) {
                        when {
                            engineClosed -> false
                            callerCancelled.get() -> {
                                cancelledDuringCreate = true
                                false
                            }
                            engineHandle !== currentHandle || activeGeneration != null -> false
                            else -> {
                                prevPrefill = activePrefilledSession
                                activePrefilledSession = session
                                true
                            }
                        }
                    }

                    val prev = prevPrefill
                    if (prev != null && prev.tryMarkClosedFromOpen()) {
                        prev.closeConversationOnce()
                    }
                    if (!published) {
                        session.tryMarkClosedFromOpen()
                        session.closeConversationOnce()
                        if (cancelledDuringCreate) {
                            throw CancellationException("Speculative prefill cancelled during conversation creation")
                        }
                        return@runOnEngineThread null
                    }
                    session
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
                null
            }
        }
    }

    private fun streamFromPrefilledSession(
        session: ActivePrefilledSession,
        followUpPrompt: String,
        maxTokens: Int,
    ): Flow<LocalStreamEvent> = callbackFlow {
        if (maxTokens <= 0) {
            trySend(
                LocalStreamEvent.Error(
                    code = "INVALID_MAX_TOKENS",
                    message = "maxTokens must be > 0, got $maxTokens.",
                    recoverable = true,
                ),
            )
            close()
            return@callbackFlow
        }

        if (!session.tryReserveStreamCaller()) {
            trySend(
                LocalStreamEvent.Error(
                    code = "SESSION_ALREADY_CONSUMED",
                    message = "Prefilled local session has already been consumed or discarded.",
                    recoverable = true,
                ),
            )
            close()
            return@callbackFlow
        }

        val startNanos = clockNanos()
        val firstTokenNanos = AtomicLong(-1L)
        val tokenCounter = AtomicInteger(0)
        val fullText = StringBuilder()

        val generation: ActiveGeneration = try {
            startPrefilledGeneration(
                session = session,
                followUpPrompt = followUpPrompt,
                maxTokens = maxTokens,
                startNanos = startNanos,
                firstTokenNanos = firstTokenNanos,
                tokenCounter = tokenCounter,
                fullText = fullText,
                emitEvent = { event -> trySend(event) },
                closeChannel = { close() },
            )
        } catch (ce: CancellationException) {
            throw ce
        } catch (exc: GenerationStartException) {
            trySend(
                LocalStreamEvent.Error(
                    code = exc.code,
                    message = exc.message ?: "Cannot start generation on prefilled session",
                    recoverable = true,
                ),
            )
            close()
            return@callbackFlow
        } catch (exc: Throwable) {
            trySend(
                LocalStreamEvent.Error(
                    code = if (isEngineClosed() || !hasLoadedEngine()) "ENGINE_NOT_LOADED" else "SESSION_ALREADY_CONSUMED",
                    message = exc.message ?: "Cannot start generation on prefilled session",
                    recoverable = true,
                ),
            )
            close()
            return@callbackFlow
        }

        try {
            awaitClose {
                if (!generation.settled.isCompleted) {
                    generation.cancelRequested.set(true)
                    if (!generation.isCancelProcessInvoked && !isEngineClosed()) {
                        runCatching {
                            executor.execute {
                                generation.invokeCancelProcessOnceOnEngineThread()
                            }
                        }
                    }
                }
            }
        } finally {
            withContext(NonCancellable) {
                settleAndCloseGeneration(generation)
            }
        }
    }.buffer(Channel.UNLIMITED)

    private suspend fun startPrefilledGeneration(
        session: ActivePrefilledSession,
        followUpPrompt: String,
        maxTokens: Int,
        startNanos: Long,
        firstTokenNanos: AtomicLong,
        tokenCounter: AtomicInteger,
        fullText: StringBuilder,
        emitEvent: (LocalStreamEvent) -> Unit,
        closeChannel: () -> Unit,
    ): ActiveGeneration {
        cancelActiveGeneration()

        return lifecycleMutex.withLock {
            val staleGen = synchronized(stateLock) {
                if (engineClosed) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "LiteRtLmEngine has already been closed.")
                }
                if (session.isAlreadyClaimedOrClosed()) {
                    throw GenerationStartException(
                        "SESSION_ALREADY_CONSUMED",
                        "Prefilled local session has already been consumed or discarded.",
                    )
                }
                if (engineHandle == null || engineHandle !== session.ownerEngineHandle || loadedConfig == null || activeBackend == null) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "Local LLM engine is not loaded.")
                }
                activeGeneration
            }
            if (staleGen != null) {
                cancelAndSettleLocked(staleGen)
            }

            val snap = synchronized(stateLock) {
                if (engineClosed) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "LiteRtLmEngine has already been closed.")
                }
                if (session.isAlreadyClaimedOrClosed()) {
                    throw GenerationStartException(
                        "SESSION_ALREADY_CONSUMED",
                        "Prefilled local session has already been consumed or discarded.",
                    )
                }
                val h = engineHandle
                val c = loadedConfig
                val b = activeBackend
                if (h == null || h !== session.ownerEngineHandle || c == null || b == null) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "Local LLM engine is not loaded.")
                }
                StartSnapshot(h, c, b, fellBackFromGpu)
            }

            try {
                runOnEngineThread<ActiveGeneration>(
                    onCancelledAfterSuccess = { startedGen ->
                        cancelAndSettleLocked(startedGen)
                    },
                ) { callerCancelled ->
                    val activeGen = ActiveGeneration(
                        conversation = session.conversation,
                        closeChannel = closeChannel,
                        conversationClosed = session.conversationClosed,
                    )
                    var closeCancelledPrefill = false
                    val claimAbort: Throwable? = synchronized(stateLock) {
                        when {
                            engineClosed -> EngineShutdownException()
                            callerCancelled.get() -> {
                                if (activePrefilledSession === session && session.tryMarkClosedFromOpen()) {
                                    activePrefilledSession = null
                                    closeCancelledPrefill = true
                                }
                                CancellationException("Prefilled generation cancelled before prompt dispatch")
                            }
                            engineHandle !== snap.handle || engineHandle !== session.ownerEngineHandle ->
                                GenerationStartException("ENGINE_NOT_LOADED", "Local LLM engine is not loaded.")
                            activePrefilledSession !== session || !session.tryClaimForGeneration() ->
                                GenerationStartException(
                                    "SESSION_ALREADY_CONSUMED",
                                    "Prefilled local session has already been consumed or discarded.",
                                )
                            else -> {
                                activePrefilledSession = null
                                activeGeneration = activeGen
                                _availability.value = EngineState.Generating(
                                    runtime = runtimeId,
                                    modelId = snap.config.modelId,
                                    activeBackend = snap.backend,
                                    fellBackFromGpu = snap.fellBackFromGpu,
                                )
                                null
                            }
                        }
                    }
                    if (closeCancelledPrefill) {
                        session.closeConversationOnce()
                    }
                    if (claimAbort != null) {
                        throw claimAbort
                    }

                    if (!session.conversation.isAlive) {
                        activeGen.markSettled()
                        synchronized(stateLock) {
                            if (activeGeneration === activeGen) {
                                activeGeneration = null
                                restoreReadyStateInsideLock()
                            }
                        }
                        activeGen.closeConversationOnce()
                        throw GenerationStartException(
                            "SESSION_ALREADY_CONSUMED",
                            "Prefilled local session is no longer alive.",
                        )
                    }

                    if (isEngineClosed() || activeGen.cancelRequested.get() || callerCancelled.get()) {
                        activeGen.markSettled()
                        synchronized(stateLock) {
                            if (activeGeneration === activeGen) {
                                activeGeneration = null
                                restoreReadyStateInsideLock()
                            }
                        }
                        activeGen.closeConversationOnce()
                        when {
                            isEngineClosed() -> throw EngineShutdownException()
                            else -> throw CancellationException("Prefilled generation cancelled before prompt dispatch")
                        }
                    }

                    dispatchMessageOnEngineThread(
                        activeGen = activeGen,
                        prompt = followUpPrompt,
                        maxTokens = maxTokens,
                        startNanos = startNanos,
                        firstTokenNanos = firstTokenNanos,
                        tokenCounter = tokenCounter,
                        fullText = fullText,
                        emitEvent = emitEvent,
                    )
                    activeGen
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (se: EngineShutdownException) {
                throw GenerationStartException(
                    "ENGINE_NOT_LOADED",
                    se.message ?: "LiteRtLmEngine has already been closed.",
                    se,
                )
            } catch (gse: GenerationStartException) {
                throw gse
            } catch (t: Throwable) {
                if (isEngineClosed()) {
                    throw GenerationStartException("ENGINE_NOT_LOADED", "LiteRtLmEngine has already been closed.", t)
                }
                throw GenerationStartException(
                    code = "SEND_MESSAGE_FAILED",
                    message = t.message ?: "Cannot start generation on prefilled session",
                    cause = t,
                )
            }
        }
    }

    /** Must run strictly on `litert-lm-engine` after [activeGen] has been published under [stateLock]. */
    private fun dispatchMessageOnEngineThread(
        activeGen: ActiveGeneration,
        prompt: String,
        maxTokens: Int,
        startNanos: Long,
        firstTokenNanos: AtomicLong,
        tokenCounter: AtomicInteger,
        fullText: StringBuilder,
        emitEvent: (LocalStreamEvent) -> Unit,
    ) {
        try {
            activeGen.conversation.sendMessageAsync(
                prompt = prompt,
                maxOutputTokens = maxTokens,
                onChunk = { chunk ->
                    if (chunk.isNotEmpty() && !activeGen.terminalEmitted.get() && !activeGen.settled.isCompleted) {
                        firstTokenNanos.compareAndSet(-1L, clockNanos())
                        val idx = tokenCounter.incrementAndGet()
                        synchronized(fullText) {
                            fullText.append(chunk)
                        }
                        emitEvent(LocalStreamEvent.Token(text = chunk, tokenIndex = idx))
                    }
                },
                onDone = {
                    if (activeGen.terminalEmitted.compareAndSet(false, true)) {
                        val endNanos = clockNanos()
                        val count = tokenCounter.get()
                        val firstNs = firstTokenNanos.get().takeIf { it >= 0L }
                        val totalMs = ((endNanos - startNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
                        val ttftMs = firstNs?.let { ((it - startNanos) / NANOS_PER_MS).coerceAtLeast(0.0) }
                        val decodeTps = computeDecodeTps(count, startNanos, firstNs, endNanos)
                        val textSnapshot = synchronized(fullText) { fullText.toString() }
                        emitEvent(
                            LocalStreamEvent.Completed(
                                fullText = textSnapshot,
                                tokenCount = count,
                                ttftMs = ttftMs,
                                totalLatencyMs = totalMs,
                                decodeTokensPerSec = decodeTps,
                                cancelled = activeGen.cancelRequested.get(),
                            ),
                        )
                        activeGen.markSettled()
                        activeGen.closeChannel()
                    }
                },
                onError = { throwable ->
                    if (activeGen.terminalEmitted.compareAndSet(false, true)) {
                        val endNanos = clockNanos()
                        val count = tokenCounter.get()
                        val firstNs = firstTokenNanos.get().takeIf { it >= 0L }
                        val totalMs = ((endNanos - startNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
                        val ttftMs = firstNs?.let { ((it - startNanos) / NANOS_PER_MS).coerceAtLeast(0.0) }
                        val decodeTps = computeDecodeTps(count, startNanos, firstNs, endNanos)
                        val textSnapshot = synchronized(fullText) { fullText.toString() }
                        if (activeGen.cancelRequested.get()) {
                            emitEvent(
                                LocalStreamEvent.Completed(
                                    fullText = textSnapshot,
                                    tokenCount = count,
                                    ttftMs = ttftMs,
                                    totalLatencyMs = totalMs,
                                    decodeTokensPerSec = decodeTps,
                                    cancelled = true,
                                ),
                            )
                        } else {
                            emitEvent(
                                LocalStreamEvent.Error(
                                    code = "GENERATION_FAILED",
                                    message = throwable.message ?: throwable::class.java.simpleName,
                                    recoverable = true,
                                ),
                            )
                        }
                        activeGen.markSettled()
                        activeGen.closeChannel()
                    }
                },
            )
        } catch (exc: Throwable) {
            activeGen.markSettled()
            synchronized(stateLock) {
                if (activeGeneration === activeGen) {
                    activeGeneration = null
                    restoreReadyStateInsideLock()
                }
            }
            activeGen.closeConversationOnce()
            if (isEngineClosed()) {
                throw EngineShutdownException()
            }
            throw GenerationStartException(
                code = "SEND_MESSAGE_FAILED",
                message = exc.message ?: "Failed to dispatch prompt",
                cause = exc,
            )
        }
    }

    private suspend fun evictActivePrefilledSessionIfAny() {
        val hasPrefill = synchronized(stateLock) { activePrefilledSession != null }
        if (!hasPrefill) return
        runNonCancellableOnEngineThreadIfOpen(trackAsTeardown = true) {
            val stale = synchronized(stateLock) {
                val s = activePrefilledSession
                activePrefilledSession = null
                s
            }
            if (stale != null && stale.tryMarkClosedFromOpen()) {
                stale.closeConversationOnce()
            }
        }
    }

    private suspend fun discardPrefilledSession(session: ActivePrefilledSession) {
        if (session.isAlreadyClaimedOrClosed()) return
        val ran = runNonCancellableOnEngineThreadIfOpen(trackAsTeardown = true) {
            val won = synchronized(stateLock) {
                if (activePrefilledSession === session) {
                    activePrefilledSession = null
                }
                session.tryMarkClosedFromOpen()
            }
            if (won) {
                session.closeConversationOnce()
            }
        }
        if (!ran) {
            session.tryMarkClosedFromOpen()
        }
    }

    private fun closePrefilledSessionBlocking(session: ActivePrefilledSession) {
        if (session.isAlreadyClaimedOrClosed()) return
        val onEngineThread = Thread.currentThread() === engineThread
        val closeOnEngine: () -> Unit = {
            val won = synchronized(stateLock) {
                if (activePrefilledSession === session) {
                    activePrefilledSession = null
                }
                session.tryMarkClosedFromOpen()
            }
            if (won) {
                session.closeConversationOnce()
            }
        }
        if (onEngineThread) {
            closeOnEngine()
            return
        }
        val accepted = synchronized(stateLock) {
            if (engineClosed) {
                false
            } else {
                inFlightTeardowns++
                true
            }
        }
        if (!accepted) {
            session.tryMarkClosedFromOpen()
            return
        }
        try {
            val future = executor.submit {
                try {
                    closeOnEngine()
                } finally {
                    synchronized(stateLock) { inFlightTeardowns-- }
                }
            }
            runCatching {
                future.get(cancelSettleTimeoutMs.coerceAtLeast(1_000L), TimeUnit.MILLISECONDS)
            }
        } catch (_: RejectedExecutionException) {
            synchronized(stateLock) { inFlightTeardowns-- }
            session.tryMarkClosedFromOpen()
        }
    }

    private suspend fun cancelAndAwaitSettlement(
        gen: ActiveGeneration,
        markSettledOnTimeout: Boolean = true,
    ) {
        withContext(NonCancellable) {
            if (!gen.settled.isCompleted) {
                gen.cancelRequested.set(true)
                if (!gen.isCancelProcessInvoked) {
                    runNonCancellableOnEngineThreadIfOpen {
                        gen.invokeCancelProcessOnceOnEngineThread()
                    }
                }
                withTimeoutOrNull(cancelSettleTimeoutMs) {
                    gen.settled.await()
                }
                if (markSettledOnTimeout) {
                    gen.markSettled()
                }
            }
        }
    }

    private suspend fun cancelAndSettleLocked(gen: ActiveGeneration) {
        withContext(NonCancellable) {
            cancelAndAwaitSettlement(gen, markSettledOnTimeout = true)
            runCatching { gen.closeChannel() }
            closeGenerationConversationAndClearLocked(gen)
        }
    }

    private suspend fun settleAndCloseGeneration(generation: ActiveGeneration) {
        cancelAndAwaitSettlement(generation, markSettledOnTimeout = true)
        lifecycleMutex.withLock {
            closeGenerationConversationAndClearLocked(generation)
        }
    }

    private suspend fun closeGenerationConversationAndClearLocked(generation: ActiveGeneration) {
        if (generation.isConversationClosed) {
            clearActiveGenerationAndRestoreReady(generation)
            return
        }
        val ran = runNonCancellableOnEngineThreadIfOpen(trackAsTeardown = true) {
            generation.closeConversationOnce()
            synchronized(stateLock) {
                if (activeGeneration === generation) {
                    activeGeneration = null
                    restoreReadyStateInsideLock()
                }
            }
        }
        if (!ran) {
            // Engine closed before this teardown task ran: close() already owns activeGeneration
            // and closes conversation strictly before engine.close(). Still clear if somehow pointing.
            clearActiveGenerationAndRestoreReady(generation)
        }
    }

    private fun clearActiveGenerationAndRestoreReady(generation: ActiveGeneration) {
        synchronized(stateLock) {
            if (activeGeneration === generation) {
                activeGeneration = null
                restoreReadyStateInsideLock()
            }
        }
    }

    override suspend fun cancelActiveGeneration() {
        val current = synchronized(stateLock) { activeGeneration }
        if (current == null) return
        if (!current.settled.isCompleted) {
            current.cancelRequested.set(true)
            if (!current.isCancelProcessInvoked) {
                runNonCancellableOnEngineThreadIfOpen {
                    current.invokeCancelProcessOnceOnEngineThread()
                }
            }
            currentCoroutineContext().ensureActive()
            withTimeoutOrNull(cancelSettleTimeoutMs) {
                current.settled.await()
            }
        }
    }

    override suspend fun unload() {
        cancelActiveGeneration()
        lifecycleMutex.withLock {
            unloadLocked()
        }
        currentCoroutineContext().ensureActive()
    }

    private suspend fun unloadLocked() {
        // Keep activeGeneration visible under stateLock until settlement completes so concurrent
        // close() NEVER skips cancelProcess/settledLatch.await or closes engineHandle prematurely!
        val gen = synchronized(stateLock) { activeGeneration }
        if (gen != null) {
            cancelAndAwaitSettlement(gen, markSettledOnTimeout = true)
            runCatching { gen.closeChannel() }
        }

        // Atomically clear activeGeneration + activePrefilledSession + claim engineHandle + close in strict order
        // inside litert-lm-engine with trackAsTeardown = true (inFlightTeardowns++). Zero gap with concurrent close()!
        val ranOnEngine = runNonCancellableOnEngineThreadIfOpen(trackAsTeardown = true) {
            val snapshot = synchronized(stateLock) {
                val g = if (gen != null && activeGeneration === gen) {
                    activeGeneration = null
                    gen
                } else {
                    null
                }
                val p = activePrefilledSession
                activePrefilledSession = null
                val h = engineHandle
                clearLoadedStateInsideLock()
                _availability.value = EngineState.Unloaded
                CloseSnapshot(gen = g, prefill = p, handle = h, needsTeardownBarrier = false)
            }
            snapshot.gen?.closeConversationOnce()
            val prefillToClose = snapshot.prefill
            if (prefillToClose != null && prefillToClose.tryMarkClosedFromOpen()) {
                prefillToClose.closeConversationOnce()
            }
            if (snapshot.handle != null) {
                runCatching { snapshot.handle.close() }
            }
        }
        if (!ranOnEngine) {
            // close() already set engineClosed = true, took activeGeneration + activePrefilledSession + engineHandle
            // under stateLock, closed them in strict order on litert-lm-engine, and set _availability = Unloaded.
            synchronized(stateLock) {
                if (!engineClosed) {
                    _availability.value = EngineState.Unloaded
                }
            }
        }
    }

    override fun close() {
        val (gen, prefill, handle, needsTeardownBarrier) = synchronized(stateLock) {
            if (engineClosed) {
                return
            }
            engineClosed = true
            val g = activeGeneration
            activeGeneration = null
            val p = activePrefilledSession
            activePrefilledSession = null
            val h = engineHandle
            clearLoadedStateInsideLock()
            _availability.value = EngineState.Unloaded
            CloseSnapshot(gen = g, prefill = p, handle = h, needsTeardownBarrier = inFlightTeardowns > 0)
        }

        val executorWaitMs = cancelSettleTimeoutMs.coerceAtLeast(1_000L)
        val onEngineThread = Thread.currentThread() === engineThread

        try {
            if (gen != null) {
                if (!gen.settled.isCompleted) {
                    gen.cancelRequested.set(true)
                    if (!gen.isCancelProcessInvoked) {
                        if (onEngineThread) {
                            gen.invokeCancelProcessOnceOnEngineThread()
                        } else {
                            runCatching {
                                executor.submit {
                                    gen.invokeCancelProcessOnceOnEngineThread()
                                }.get(executorWaitMs, TimeUnit.MILLISECONDS)
                            }
                        }
                    }
                    // Await native callback settlement OUTSIDE executor so executor is never blocked
                    // and conversation.close() / engine.close() strictly execute AFTER settlement!
                    runCatching {
                        gen.settledLatch.await(cancelSettleTimeoutMs, TimeUnit.MILLISECONDS)
                    }
                    gen.markSettled()
                }
                // Always close the callbackFlow channel so active collectors terminate cleanly.
                runCatching { gen.closeChannel() }
            }

            if (gen != null || prefill != null || handle != null || needsTeardownBarrier) {
                val closeResources: () -> Unit = {
                    if (gen != null) {
                        gen.closeConversationOnce()
                    }
                    if (prefill != null && prefill.tryMarkClosedFromOpen()) {
                        prefill.closeConversationOnce()
                    }
                    if (handle != null) {
                        runCatching { handle.close() }
                    }
                }
                if (onEngineThread) {
                    closeResources()
                } else {
                    runCatching {
                        executor.submit(closeResources).get(executorWaitMs, TimeUnit.MILLISECONDS)
                    }
                }
            }
        } finally {
            runCatching { executor.shutdownNow() }
            val dropped: List<() -> Unit> = synchronized(stateLock) {
                _availability.value = EngineState.Unloaded
                val copy = pendingEngineTasks.toList()
                pendingEngineTasks.clear()
                copy
            }
            for (abortTask in dropped) {
                runCatching { abortTask() }
            }
        }
    }

    private fun computeDecodeTps(
        tokenCount: Int,
        startNanos: Long,
        firstTokenNanos: Long?,
        endNanos: Long,
    ): Double? = when {
        tokenCount > 1 && firstTokenNanos != null && endNanos > firstTokenNanos -> {
            val sec = (endNanos - firstTokenNanos) / NANOS_PER_SEC
            ((tokenCount - 1).toDouble() / sec).takeIf { it.isFinite() && it >= 0.0 }
        }
        tokenCount >= 1 && endNanos > startNanos -> {
            val sec = (endNanos - startNanos) / NANOS_PER_SEC
            (tokenCount.toDouble() / sec).takeIf { it.isFinite() && it >= 0.0 }
        }
        else -> null
    }

    companion object {
        const val RUNTIME_ID: String = "litert_lm"
        const val DEFAULT_CANCEL_SETTLE_TIMEOUT_MS: Long = 5_000L
        private const val TASK_PENDING: Int = 0
        private const val TASK_RUNNING: Int = 1
        private const val TASK_ABORTED: Int = 2
        private const val PREFILL_STATE_OPEN: Int = 0
        private const val PREFILL_STATE_CLAIMED: Int = 1
        private const val PREFILL_STATE_CLOSED: Int = 2
        private const val NANOS_PER_MS: Double = 1_000_000.0
        private const val NANOS_PER_SEC: Double = 1_000_000_000.0
    }
}
