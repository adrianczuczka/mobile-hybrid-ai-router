package com.hybridai.router.ondevice

import com.google.ai.edge.litertlm.LiteRtLmJniException
import java.util.Collections
import java.util.concurrent.CancellationException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Test-only runtime double strictly inside `src/test/` for verifying [LiteRtLmEngine] lifecycle,
 * single-thread affinity, GPU->CPU fallback, close-once safety, and mid-stream cancellation order.
 */
class FakeLiteRtRuntimeAdapter(
    var failGpuWith: Throwable? = null,
    var failCpuWith: Throwable? = null,
    var chunksToEmit: List<String> = listOf("Hello", ", ", "on-device", " world!"),
    var blockAfterChunkIndex: Int? = null,
    var onEachChunkEmitted: (() -> Unit)? = null,
    var cancelSettleDelayMs: Long = 0L,
    var onBeforeInit: ((LlmBackend) -> Unit)? = null,
    var onConversationBlocked: ((Int) -> Unit)? = null,
    var raceDoneAndError: Boolean = false,
    var onBeforeCreateConversation: (() -> Unit)? = null,
    var onAfterCreateConversation: (() -> Unit)? = null,
    var onBeforeEngineClose: (() -> Unit)? = null,
    var tokenCountProvider: (List<String>) -> Int? = { msgs ->
        if (msgs.isEmpty()) 0 else msgs.sumOf { (it.length + 3) / 4 }.coerceAtLeast(1)
    },
) : LiteRtRuntimeAdapter {

    val events: MutableList<String> = Collections.synchronizedList(ArrayList())
    val adapterThreadNames: MutableSet<String> = Collections.synchronizedSet(LinkedHashSet())
    val adapterThreadIds: MutableSet<Long> = Collections.synchronizedSet(LinkedHashSet())
    val engineCreateCount = AtomicInteger(0)
    val engineCloseCount = AtomicInteger(0)
    val conversationCreateCount = AtomicInteger(0)
    val conversationCloseCount = AtomicInteger(0)
    val cancelProcessCount = AtomicInteger(0)
    val doubleCloseViolations = AtomicInteger(0)
    val sendMessageCount = AtomicInteger(0)
    val closedConversationAccessViolations = AtomicInteger(0)

    val lastCreateSystemPrompt = AtomicReference<String?>(null)
    val lastCreateInitialMessages = AtomicReference<List<String>>(emptyList())
    val lastCreatePrefillPrefaceOnInit = AtomicBoolean(false)
    val lastSentPrompt = AtomicReference<String?>(null)
    val lastSentConversationId = AtomicInteger(0)

    val streamStartedLatch = CountDownLatch(1)
    val streamBlockedLatch = CountDownLatch(1)
    private val streamWorker = Executors.newCachedThreadPool { r ->
        Thread(r, "fake-litert-native-stream").apply { isDaemon = true }
    }

    private fun recordThread() {
        val t = Thread.currentThread()
        adapterThreadNames.add(t.name)
        @Suppress("DEPRECATION")
        adapterThreadIds.add(t.id)
    }

    override fun createAndInitializeEngine(
        config: LocalModelConfig,
        backend: LlmBackend,
    ): LiteRtEngineHandle {
        recordThread()
        events.add("init(${backend.name})")
        onBeforeInit?.invoke(backend)
        if (backend == LlmBackend.GPU && failGpuWith != null) {
            throw failGpuWith!!
        }
        if (backend == LlmBackend.CPU && failCpuWith != null) {
            throw failCpuWith!!
        }
        engineCreateCount.incrementAndGet()
        return FakeEngineHandle(backend)
    }

    fun shutdown() {
        streamWorker.shutdownNow()
    }

    private inner class FakeEngineHandle(
        private val backend: LlmBackend,
    ) : LiteRtEngineHandle {
        private val closed = AtomicBoolean(false)

        override val isInitialized: Boolean
            get() = !closed.get()

        override fun createConversation(
            systemPrompt: String?,
            samplerTopK: Int,
            samplerTopP: Double,
            samplerTemperature: Double,
            maxOutputTokens: Int?,
            initialMessages: List<String>,
            prefillPrefaceOnInit: Boolean,
        ): LiteRtConversationHandle {
            recordThread()
            onBeforeCreateConversation?.invoke()
            lastCreateSystemPrompt.set(systemPrompt)
            lastCreateInitialMessages.set(initialMessages.toList())
            lastCreatePrefillPrefaceOnInit.set(prefillPrefaceOnInit)
            val convId = conversationCreateCount.incrementAndGet()
            events.add("createConversation(${backend.name})")
            onAfterCreateConversation?.invoke()
            return FakeConversationHandle(
                convId = convId,
                prefilledTokenEstimate = tokenCountProvider(initialMessages),
            )
        }

        override fun close() {
            recordThread()
            onBeforeEngineClose?.invoke()
            if (!closed.compareAndSet(false, true)) {
                doubleCloseViolations.incrementAndGet()
                throw IllegalStateException("Engine double-closed!")
            }
            engineCloseCount.incrementAndGet()
            events.add("engine.close(${backend.name})")
        }
    }

    private inner class FakeConversationHandle(
        private val convId: Int,
        private val prefilledTokenEstimate: Int?,
    ) : LiteRtConversationHandle {
        private val closed = AtomicBoolean(false)
        private val cancelled = AtomicBoolean(false)
        private val cancelSignal = CountDownLatch(1)

        override val isAlive: Boolean
            get() = !closed.get()

        override val tokenCount: Int?
            get() {
                recordThread()
                return if (closed.get()) null else prefilledTokenEstimate
            }

        override fun sendMessageAsync(
            prompt: String,
            maxOutputTokens: Int?,
            onChunk: (String) -> Unit,
            onDone: () -> Unit,
            onError: (Throwable) -> Unit,
        ) {
            recordThread()
            if (closed.get()) {
                closedConversationAccessViolations.incrementAndGet()
                throw IllegalStateException("Attempted sendMessageAsync on closed conversation #$convId")
            }
            sendMessageCount.incrementAndGet()
            lastSentPrompt.set(prompt)
            lastSentConversationId.set(convId)
            events.add("sendMessageAsync")
            if (raceDoneAndError) {
                val barrier = CyclicBarrier(2)
                streamWorker.submit {
                    onChunk("race-token")
                    barrier.await(5, TimeUnit.SECONDS)
                    onDone()
                }
                streamWorker.submit {
                    barrier.await(5, TimeUnit.SECONDS)
                    onError(RuntimeException("Simulated racing native error"))
                }
                return
            }

            streamWorker.submit {
                streamStartedLatch.countDown()
                try {
                    for (i in chunksToEmit.indices) {
                        if (cancelled.get()) {
                            if (cancelSettleDelayMs > 0L) {
                                Thread.sleep(cancelSettleDelayMs)
                            }
                            events.add("stream.settled.cancelled")
                            onError(CancellationException("Cancelled"))
                            return@submit
                        }
                        onChunk(chunksToEmit[i])
                        onEachChunkEmitted?.invoke()
                        if (blockAfterChunkIndex != null && i == blockAfterChunkIndex) {
                            streamBlockedLatch.countDown()
                            onConversationBlocked?.invoke(convId)
                            cancelSignal.await(5, TimeUnit.SECONDS)
                            if (cancelled.get()) {
                                if (cancelSettleDelayMs > 0L) {
                                    Thread.sleep(cancelSettleDelayMs)
                                }
                                events.add("stream.settled.cancelled")
                                onError(CancellationException("Cancelled"))
                                return@submit
                            }
                        }
                    }
                    events.add("stream.settled.done")
                    onDone()
                } catch (t: Throwable) {
                    events.add("stream.settled.error")
                    onError(t)
                }
            }
        }

        override fun cancelProcess() {
            recordThread()
            cancelled.set(true)
            cancelProcessCount.incrementAndGet()
            events.add("cancelProcess")
            cancelSignal.countDown()
        }

        override fun close() {
            recordThread()
            if (!closed.compareAndSet(false, true)) {
                doubleCloseViolations.incrementAndGet()
                throw IllegalStateException("Conversation double-closed!")
            }
            conversationCloseCount.incrementAndGet()
            events.add("conversation.close")
        }
    }

    companion object {
        fun openClMissingException(): LiteRtLmJniException =
            LiteRtLmJniException("Can not find OpenCL library")
    }
}
