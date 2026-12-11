package com.hybridai.router.ondevice

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.take
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class LiteRtLmSpeculativePrefillTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun createDummyModelFile(): File =
        File(tempFolder.root, "qwen3-0.6b.litertlm").apply {
            writeBytes("dummy-model-weights-for-speculative-prefill-test".toByteArray())
        }

    @Test
    fun preparePrefilledSessionPrefillsPrefaceReusesSameConversationAndClosesOnceOnCompletion() = runBlocking {
        val modelFile = createDummyModelFile()
        val nowNanos = AtomicLong(10_000_000_000L)
        val preface = "Hold private invoice INV-2026-991 and client IBAN DE89 3704 0044 0532 0130 00 strictly on-device."
        val systemPrompt = "Private grounded synthesis assistant."
        val followUp = "Live ECB deposit facility rate is 2.25%. Complete the draft."

        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("Warm ", "grounded ", "reply."),
            onBeforeCreateConversation = {
                // Simulate 85ms native KV-cache preface prefill
                nowNanos.addAndGet(85_000_000L)
            },
            onEachChunkEmitted = {
                nowNanos.addAndGet(10_000_000L)
            },
            tokenCountProvider = { msgs -> if (msgs.isEmpty()) 0 else 48 },
        )
        val engine = LiteRtLmEngine(
            runtimeAdapter = adapter,
            clockNanos = { nowNanos.get() },
        )

        try {
            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)

            val session = engine.preparePrefilledSession(
                prefaceUserMessage = preface,
                systemPrompt = systemPrompt,
                maxTokens = 256,
            )
            assertNotNull("Expected warm PrefilledLocalSession when engine is Ready", session)
            val prefilled = session!!

            assertTrue("Expected prefillPrefaceOnInit = true", adapter.lastCreatePrefillPrefaceOnInit.get())
            assertEquals(listOf(preface), adapter.lastCreateInitialMessages.get())
            assertEquals(systemPrompt, adapter.lastCreateSystemPrompt.get())
            assertEquals(85.0, prefilled.prefillLatencyMs, 0.001)
            assertEquals(48, prefilled.prefilledTokenCount)
            assertTrue(prefilled.isAlive)
            assertEquals(1, adapter.conversationCreateCount.get())
            assertEquals(0, adapter.conversationCloseCount.get())

            // Consume warm session via completeAndStream — MUST reuse conversation #1 without creating #2
            val events = prefilled.completeAndStream(followUpPrompt = followUp, maxTokens = 256).toList()
            val tokens = events.filterIsInstance<LocalStreamEvent.Token>()
            val completed = events.filterIsInstance<LocalStreamEvent.Completed>().single()

            assertEquals(3, tokens.size)
            assertEquals("Warm grounded reply.", completed.fullText)
            assertEquals(3, completed.tokenCount)
            assertFalse(completed.cancelled)
            assertEquals(followUp, adapter.lastSentPrompt.get())
            assertEquals(1, adapter.lastSentConversationId.get())
            assertEquals("Must create strictly 1 conversation total", 1, adapter.conversationCreateCount.get())
            assertEquals("Must close warm conversation strictly once on completion", 1, adapter.conversationCloseCount.get())
            assertEquals(0, adapter.doubleCloseViolations.get())
            assertEquals(0, adapter.closedConversationAccessViolations.get())
            assertFalse(prefilled.isAlive)
            assertTrue(engine.availability.value is EngineState.Ready)

            // Single-use contract: calling completeAndStream a second time emits SESSION_ALREADY_CONSUMED
            val secondAttempt = prefilled.completeAndStream(followUpPrompt = "Second call").toList()
            val err = secondAttempt.filterIsInstance<LocalStreamEvent.Error>().single()
            assertEquals("SESSION_ALREADY_CONSUMED", err.code)
            assertEquals("Second call must not touch native conversation", 1, adapter.sendMessageCount.get())
            assertEquals(1, adapter.conversationCreateCount.get())
            assertEquals(1, adapter.conversationCloseCount.get())
            assertEquals(0, adapter.closedConversationAccessViolations.get())

            // Single-thread native affinity preserved across init + prefill + tokenCount + sendMessageAsync + close
            assertEquals(
                "Expected strictly 1 executor thread ID: ${adapter.adapterThreadNames}",
                1,
                adapter.adapterThreadIds.size,
            )
            assertTrue(
                "Expected all native calls on litert-lm-engine: ${adapter.adapterThreadNames}",
                adapter.adapterThreadNames.all { it.startsWith("litert-lm-engine") },
            )
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun discardClosesPrefilledConversationIdempotentlyAndBlocksSubsequentCompleteAndStream() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter()
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)
            val session = engine.preparePrefilledSession(
                prefaceUserMessage = "Private context to be discarded cleanly.",
                systemPrompt = "System",
            )
            assertNotNull(session)
            val prefilled = session!!
            assertTrue(prefilled.isAlive)
            assertEquals(1, adapter.conversationCreateCount.get())
            assertEquals(0, adapter.conversationCloseCount.get())

            // Idempotent discard() + close()
            prefilled.discard()
            prefilled.discard()
            prefilled.close()

            assertFalse(prefilled.isAlive)
            assertEquals(1, adapter.conversationCloseCount.get())
            assertEquals(0, adapter.doubleCloseViolations.get())

            // Calling completeAndStream after discard emits Error without touching closed native handle
            val events = prefilled.completeAndStream("Follow-up after discard").toList()
            val err = events.filterIsInstance<LocalStreamEvent.Error>().single()
            assertEquals("SESSION_ALREADY_CONSUMED", err.code)
            assertEquals(0, adapter.sendMessageCount.get())
            assertEquals(0, adapter.closedConversationAccessViolations.get())
            assertEquals(1, adapter.adapterThreadIds.size)
            assertTrue(engine.availability.value is EngineState.Ready)
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun unloadAndCloseWhilePrefilledSessionOpenClosesConversationStrictlyBeforeEngineClose() = runBlocking {
        val modelFile = createDummyModelFile()

        // Sub-case 1: unload() while PrefilledLocalSession is open
        run {
            val adapter = FakeLiteRtRuntimeAdapter()
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)
            try {
                assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)
                val session = engine.preparePrefilledSession("Private context before unload.")
                assertNotNull(session)

                engine.unload()

                val convCloseIdx = adapter.events.indexOf("conversation.close")
                val engCloseIdx = adapter.events.indexOf("engine.close(GPU)")
                assertTrue("Expected conversation.close: ${adapter.events}", convCloseIdx >= 0)
                assertTrue("Expected engine.close(GPU): ${adapter.events}", engCloseIdx >= 0)
                assertTrue(
                    "conversation.close must strictly precede engine.close: ${adapter.events}",
                    convCloseIdx < engCloseIdx,
                )
                assertEquals(1, adapter.conversationCloseCount.get())
                assertEquals(1, adapter.engineCloseCount.get())
                assertEquals(0, adapter.doubleCloseViolations.get())
                assertFalse(session!!.isAlive)
                assertEquals(EngineState.Unloaded, engine.availability.value)

                // Subsequent discard after unload is a safe idempotent no-op
                session.discard()
                assertEquals(1, adapter.conversationCloseCount.get())
                assertEquals(0, adapter.doubleCloseViolations.get())
            } finally {
                engine.close()
                adapter.shutdown()
            }
        }

        // Sub-case 2: close() while PrefilledLocalSession is open
        run {
            val adapter = FakeLiteRtRuntimeAdapter()
            val engine = LiteRtLmEngine(runtimeAdapter = adapter)
            try {
                assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)
                val session = engine.preparePrefilledSession("Private context before engine.close().")
                assertNotNull(session)

                engine.close()

                val convCloseIdx = adapter.events.indexOf("conversation.close")
                val engCloseIdx = adapter.events.indexOf("engine.close(GPU)")
                assertTrue("Expected conversation.close: ${adapter.events}", convCloseIdx >= 0)
                assertTrue("Expected engine.close(GPU): ${adapter.events}", engCloseIdx >= 0)
                assertTrue(
                    "conversation.close must strictly precede engine.close: ${adapter.events}",
                    convCloseIdx < engCloseIdx,
                )
                assertEquals(1, adapter.conversationCloseCount.get())
                assertEquals(1, adapter.engineCloseCount.get())
                assertEquals(0, adapter.doubleCloseViolations.get())
                assertFalse(session!!.isAlive)
                assertEquals(EngineState.Unloaded, engine.availability.value)
                assertEquals(1, adapter.adapterThreadIds.size)
            } finally {
                engine.close()
                adapter.shutdown()
            }
        }
    }

    @Test
    fun cancellingMidCompleteAndStreamOrdersCancelSettleCloseAndRestoresReady() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("tok1", "tok2", "tok3", "tok4"),
            blockAfterChunkIndex = 1,
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)
            val session = engine.preparePrefilledSession("Private context for cancel mid-stream test.")
            assertNotNull(session)

            val collected = session!!.completeAndStream("Injected cloud fact").take(2).toList()
            assertEquals(2, collected.size)

            val cancelIdx = adapter.events.indexOf("cancelProcess")
            val settledIdx = adapter.events.indexOf("stream.settled.cancelled")
            val closeConvIdx = adapter.events.indexOf("conversation.close")

            assertTrue("Expected cancelProcess: ${adapter.events}", cancelIdx >= 0)
            assertTrue("Expected stream.settled.cancelled after cancelProcess: ${adapter.events}", settledIdx > cancelIdx)
            assertTrue("Expected conversation.close strictly after settle: ${adapter.events}", closeConvIdx > settledIdx)
            assertEquals(1, adapter.conversationCreateCount.get())
            assertEquals(1, adapter.conversationCloseCount.get())
            assertEquals(0, adapter.doubleCloseViolations.get())
            assertEquals(1, adapter.adapterThreadIds.size)
            assertTrue(engine.availability.value is EngineState.Ready)
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }

    @Test
    fun preparePrefilledSessionReturnsNullSafelyWhenUnloadedBlankOrBusyAndEvictsStalePrefill() = runBlocking {
        val modelFile = createDummyModelFile()
        val adapter = FakeLiteRtRuntimeAdapter(
            chunksToEmit = listOf("a", "b"),
            blockAfterChunkIndex = 0,
        )
        val engine = LiteRtLmEngine(runtimeAdapter = adapter)

        try {
            // 1. Unloaded engine -> returns null safely without touching adapter
            assertNull(engine.preparePrefilledSession("Some private preface"))
            assertEquals(0, adapter.conversationCreateCount.get())

            assertTrue(engine.loadModel(LocalModelConfig("qwen3-0.6b", modelFile.absolutePath)).isSuccess)

            // 2. Blank preface -> returns null safely
            assertNull(engine.preparePrefilledSession("   \n\t  "))
            assertEquals(0, adapter.conversationCreateCount.get())

            // 3. Second preparePrefilledSession evicts the first cleanly before creating the second
            val first = engine.preparePrefilledSession("First private context")
            assertNotNull(first)
            val second = engine.preparePrefilledSession("Second private context")
            assertNotNull(second)
            assertFalse("First session must be closed when replaced", first!!.isAlive)
            assertTrue("Second session must be alive", second!!.isAlive)
            assertEquals(2, adapter.conversationCreateCount.get())
            assertEquals(1, adapter.conversationCloseCount.get())

            // 4. generateStream while a prefilled session is open evicts the unconsumed prefill first,
            //    and preparePrefilledSession while Generating returns null safely!
            val streamJob = async(Dispatchers.Default) {
                engine.generateStream("Regular stream prompt").toList()
            }
            assertTrue("Stream did not reach blocked point", adapter.streamBlockedLatch.await(5, TimeUnit.SECONDS))
            assertFalse("Second prefilled session must be evicted by generateStream", second.isAlive)
            assertEquals(2, adapter.conversationCloseCount.get())

            assertNull(
                "preparePrefilledSession must return null while another generation is active",
                engine.preparePrefilledSession("Blocked while busy"),
            )

            engine.cancelActiveGeneration()
            withTimeout(5_000L) { streamJob.await() }
            assertEquals(3, adapter.conversationCreateCount.get())
            assertEquals(3, adapter.conversationCloseCount.get())
            assertEquals(0, adapter.doubleCloseViolations.get())
            assertEquals(1, adapter.adapterThreadIds.size)
            assertTrue(engine.availability.value is EngineState.Ready)
        } finally {
            engine.close()
            adapter.shutdown()
        }
    }
}
