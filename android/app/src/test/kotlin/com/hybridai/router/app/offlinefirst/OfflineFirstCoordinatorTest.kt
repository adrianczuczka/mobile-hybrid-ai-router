package com.hybridai.router.app.offlinefirst

import com.hybridai.router.app.testutil.FakeMonotonicClock
import com.hybridai.router.offlinefirst.DiffLineKind
import com.hybridai.router.offlinefirst.OfflineUncertaintyCalibrator
import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.LocalModelConfig
import com.hybridai.router.ondevice.LocalStreamEvent
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.test.runTest
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.concurrent.TimeUnit

class OfflineFirstCoordinatorTest {

    private class ScriptedConstrainedEngine(
        private val responses: ArrayDeque<String>,
    ) : LocalLlmEngine {
        override val runtimeId: String = "llama_cpp_jni"
        override val availability: StateFlow<EngineState> = MutableStateFlow(
            EngineState.Ready("llama_cpp_jni", "offline-first-qwen3-4b-v12-q4km", LlmBackend.GPU),
        )
        val seenSchemas = mutableListOf<String?>()
        val seenDisableThinking = mutableListOf<Boolean>()

        override suspend fun loadModel(config: LocalModelConfig): Result<Unit> = Result.success(Unit)
        override fun generateStream(prompt: String, systemPrompt: String?, maxTokens: Int): Flow<LocalStreamEvent> =
            generateConstrainedStream(prompt, systemPrompt, maxTokens, null, false)
        override suspend fun cancelActiveGeneration() = Unit
        override suspend fun unload() = Unit
        override fun close() = Unit

        override fun generateConstrainedStream(
            prompt: String,
            systemPrompt: String?,
            maxTokens: Int,
            jsonSchema: String?,
            disableThinking: Boolean,
        ): Flow<LocalStreamEvent> = flow {
            seenSchemas.add(jsonSchema)
            seenDisableThinking.add(disableThinking)
            val text = responses.removeFirst()
            emit(LocalStreamEvent.Token(text = text, tokenIndex = 0))
            emit(
                LocalStreamEvent.Completed(
                    fullText = text,
                    tokenCount = 40,
                    ttftMs = 15.0,
                    totalLatencyMs = 80.0,
                    decodeTokensPerSec = 500.0,
                    meanTokenLogprob = -0.12,
                    cancelled = false,
                ),
            )
        }
    }

    private fun loadBundledCalibrator(): OfflineUncertaintyCalibrator {
        val candidates = listOf(
            File("../shared/offline_first/v12_grpo_q4km_calibrator.json"),
            File("../../shared/offline_first/v12_grpo_q4km_calibrator.json"),
            File("shared/offline_first/v12_grpo_q4km_calibrator.json"),
        )
        val file = candidates.firstOrNull { it.isFile }
            ?: error("Could not locate shared/offline_first/v12_grpo_q4km_calibrator.json")
        return OfflineUncertaintyCalibrator.fromJsonText(file.readText())
    }

    @Test
    fun draftOfflineBlocksPiiChecksAndReconcilesOnlyAllowedPublicQueries() = runTest {
        val draftJson = """
            {
              "schema_version": "1.0",
              "draft_markdown": "Hi Sarah, confirming our Q3 budget. The current ECB deposit rate is {{check:c1}} and internal status is {{check:c2}}.",
              "answer_grounding": "deferred_to_checks",
              "offline_uncertainty": 0.88,
              "pending_checks": [
                {"id": "c1", "query": "European Central Bank deposit facility rate", "check_type": "live_fact", "invalidation_scope": "slot_fill", "model_uncertainty": 0.92},
                {"id": "c2", "query": "Sarah Chen IBAN DE89 3704 0044 0532 0130 00", "check_type": "live_fact", "invalidation_scope": "slot_fill", "model_uncertainty": 0.80}
              ]
            }
        """.trimIndent()
        val recJson = """
            {
              "schema_version": "1.0",
              "status": "partially_resolved",
              "updated_markdown": "Hi Sarah, confirming our Q3 budget. The current ECB deposit rate is 2.25% (internal status {{check:c2}} kept private).",
              "changes": [
                {"check_id": "c1", "outcome": "filled", "summary": "Inserted current ECB deposit facility rate (2.25%).", "source_urls": ["https://www.ecb.europa.eu/stats/policy_and_exchange_rates/key_ecb_interest_rates/"]}
              ],
              "unresolved_check_ids": ["c2"]
            }
        """.trimIndent()

        val engine = ScriptedConstrainedEngine(ArrayDeque(listOf(draftJson, recJson)))
        val store = InMemoryOfflineDraftQueueStore()
        val clock = FakeMonotonicClock(initialNanos = 1_000_000L)
        val queried = mutableListOf<String>()
        val searchClient = object : OfflineCheckSearchClient {
            override suspend fun searchPublicFact(query: String, maxResults: Int): List<PublicSearchSnippet> {
                queried.add(query)
                return listOf(
                    PublicSearchSnippet(
                        title = "ECB key interest rates",
                        snippet = "The ECB deposit facility rate is 2.25%.",
                        sourceUrl = "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/key_ecb_interest_rates/",
                    ),
                )
            }
        }
        val calibrator = loadBundledCalibrator()
        val coordinator = OfflineFirstCoordinator(
            localLlmEngine = engine,
            queueRepository = store,
            searchClient = searchClient,
            calibratorProvider = { calibrator },
            clock = clock,
        )

        val draftRes = coordinator.draftOffline(
            turnId = "turn-1",
            userPrompt = "Draft a reply to Sarah Chen with IBAN DE89 3704 0044 0532 0130 00 quoting the ECB deposit rate.",
        )
        assertTrue("Expected draft success: ${draftRes.exceptionOrNull()}", draftRes.isSuccess)
        val drafted = draftRes.getOrThrow()
        assertEquals(OfflineDraftStatus.DRAFT_NEEDS_CHECK, drafted.record.status)
        assertEquals(2, drafted.record.checks.size)
        assertTrue(drafted.record.checks[0].allowedByPrivacyGate)
        assertFalse("PII check c2 must be blocked by privacy gate", drafted.record.checks[1].allowedByPrivacyGate)
        assertTrue(engine.seenDisableThinking.first())
        assertNotNull(engine.seenSchemas.first())

        val syncRes = coordinator.syncAndReconcile(turnId = "turn-1", isOnline = true)
        assertTrue("Expected reconcile success: ${syncRes.exceptionOrNull()}", syncRes.isSuccess)
        val reconciled = syncRes.getOrThrow()
        assertEquals(listOf("European Central Bank deposit facility rate"), queried)
        assertEquals(OfflineDraftStatus.RECONCILED_SLOTS, reconciled.record.status)
        assertTrue(reconciled.diffLines.any { it.kind == DiffLineKind.REMOVED })
        assertTrue(reconciled.diffLines.any { it.kind == DiffLineKind.ADDED })
    }

    @Test
    fun manualOverrideTriggersPremiseFlipRewriteEvenWhileOffline() = runTest {
        val draftJson = """
            {
              "schema_version": "1.0",
              "draft_markdown": "Python 3.14 removed the GIL completely by default. Verify details: {{check:c1}}.",
              "answer_grounding": "deferred_to_checks",
              "offline_uncertainty": 0.90,
              "pending_checks": [
                {"id": "c1", "query": "Python 3.14 GIL default status", "check_type": "live_fact", "invalidation_scope": "premise_critical", "model_uncertainty": 0.91}
              ]
            }
        """.trimIndent()
        val recJson = """
            {
              "schema_version": "1.0",
              "status": "rewritten_premise_changed",
              "updated_markdown": "Correction: Python 3.14 keeps the GIL enabled by default; free-threaded mode remains opt-in.",
              "changes": [
                {"check_id": "c1", "outcome": "premise_invalidated", "summary": "Core premise contradicted; rewrote update to reflect opt-in free-threading.", "source_urls": []}
              ],
              "unresolved_check_ids": []
            }
        """.trimIndent()

        val engine = ScriptedConstrainedEngine(ArrayDeque(listOf(draftJson, recJson)))
        val store = InMemoryOfflineDraftQueueStore()
        val clock = FakeMonotonicClock(initialNanos = 1_000_000L)
        val noNetSearch = object : OfflineCheckSearchClient {
            override suspend fun searchPublicFact(query: String, maxResults: Int): List<PublicSearchSnippet> {
                error("Network search must not run when manual override covers all checks offline")
            }
        }
        val coordinator = OfflineFirstCoordinator(
            localLlmEngine = engine,
            queueRepository = store,
            searchClient = noNetSearch,
            calibratorProvider = { null },
            clock = clock,
        )

        coordinator.draftOffline(turnId = "turn-flip", userPrompt = "Explain Python 3.14 GIL removal").getOrThrow()
        val flipRes = coordinator.syncAndReconcile(
            turnId = "turn-flip",
            isOnline = false,
            manualFactOverrides = mapOf("c1" to "Python 3.14 keeps the GIL enabled by default; free-threaded builds are opt-in."),
        ).getOrThrow()

        assertEquals(OfflineDraftStatus.RECONCILED_PREMISE_FLIP, flipRes.record.status)
        assertEquals("rewritten_premise_changed", flipRes.record.reconciliation?.status)
        assertTrue(flipRes.record.reconciliation?.updatedMarkdown?.contains("keeps the GIL") == true)
    }

    @Test
    fun liveSearchGatewayParsesDuckDuckGoAndFallsBackToWikipedia() = runTest {
        val server = MockWebServer()
        server.start()
        val client = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .build()
        try {
            server.enqueue(MockResponse().setResponseCode(200).setBody("<html><body></body></html>"))
            server.enqueue(MockResponse().setResponseCode(200).setBody("""{"Heading":"","AbstractText":"","RelatedTopics":[]}"""))
            server.enqueue(
                MockResponse().setResponseCode(200).setBody(
                    """
                    {
                      "query": {
                        "search": [{
                          "title": "European Central Bank",
                          "snippet": "The <span class=\"searchmatch\">ECB</span> sets the deposit facility rate."
                        }]
                      }
                    }
                    """.trimIndent(),
                ),
            )
            val gateway = LiveOfflineCheckSearchGateway(
                okHttpClient = client,
                duckDuckGoBaseUrl = server.url("/ddg").toString(),
                wikipediaApiBaseUrl = server.url("/wiki").toString(),
                duckDuckGoHtmlBaseUrl = server.url("/ddg-html").toString(),
            )
            val snippets = gateway.searchPublicFact("ECB deposit facility rate", maxResults = 2)
            assertEquals(1, snippets.size)
            assertEquals("European Central Bank", snippets[0].title)
            assertEquals("The ECB sets the deposit facility rate.", snippets[0].snippet)
            assertTrue(snippets[0].sourceUrl.contains("wikipedia.org"))
        } finally {
            server.shutdown()
            client.dispatcher.executorService.shutdown()
            client.connectionPool.evictAll()
        }
    }

    @Test
    fun liveSearchGatewayPrioritizesBackendExtractAndParsesDuckDuckGoHtml() = runTest {
        val server = MockWebServer()
        server.start()
        val client = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .build()
        try {
            server.enqueue(
                MockResponse().setResponseCode(200).setBody(
                    """
                    {
                      "query": "React Native latest stable release",
                      "results": [
                        {
                          "title": "React Native 0.88 released",
                          "url": "https://reactnative.dev/blog/2026/08/react-native-0-88",
                          "snippet": "React Native 0.88 is now the latest stable release."
                        }
                      ]
                    }
                    """.trimIndent(),
                ),
            )
            val backendGateway = LiveOfflineCheckSearchGateway(
                okHttpClient = client,
                duckDuckGoBaseUrl = server.url("/ddg").toString(),
                wikipediaApiBaseUrl = server.url("/wiki").toString(),
                backendBaseUrlProvider = { server.url("/").toString().trimEnd('/') },
                duckDuckGoHtmlBaseUrl = server.url("/ddg-html").toString(),
            )
            val backendSnippets = backendGateway.searchPublicFact("React Native latest stable release", maxResults = 2)
            assertEquals(1, backendSnippets.size)
            assertEquals("React Native 0.88 released", backendSnippets[0].title)
            assertEquals("https://reactnative.dev/blog/2026/08/react-native-0-88", backendSnippets[0].sourceUrl)

            server.enqueue(
                MockResponse().setResponseCode(200).setBody(
                    """
                    <html><body>
                      <a class="result__a" href="https://duckduckgo.com/l/?uddg=https%3A%2F%2Freactnative.dev%2Fversions">React Native Versions</a>
                      <a class="result__snippet">Latest <b>stable</b> release is 0.88.2 &amp; supported.</a>
                    </body></html>
                    """.trimIndent(),
                ),
            )
            val htmlGateway = LiveOfflineCheckSearchGateway(
                okHttpClient = client,
                duckDuckGoBaseUrl = server.url("/ddg").toString(),
                wikipediaApiBaseUrl = server.url("/wiki").toString(),
                duckDuckGoHtmlBaseUrl = server.url("/ddg-html").toString(),
            )
            val htmlSnippets = htmlGateway.searchPublicFact("React Native versions", maxResults = 1)
            assertEquals(1, htmlSnippets.size)
            assertEquals("React Native Versions", htmlSnippets[0].title)
            assertEquals("https://reactnative.dev/versions", htmlSnippets[0].sourceUrl)
            assertEquals("Latest stable release is 0.88.2 & supported.", htmlSnippets[0].snippet)
        } finally {
            server.shutdown()
            client.dispatcher.executorService.shutdown()
            client.connectionPool.evictAll()
        }
    }

    @Test
    fun extractPartialJsonStringFieldStreamsUnescapedMarkdownIncrementally() {
        assertEquals(null, OfflineFirstCoordinator.extractPartialJsonStringField("""{"schema_version":"1.0","draft""", "draft_markdown"))
        assertEquals(
            "Hi Sarah,\nRate: {{check:c1}}",
            OfflineFirstCoordinator.extractPartialJsonStringField(
                """{"schema_version": "1.0", "draft_markdown": "Hi Sarah,\nRate: {{check:c1}}""",
                "draft_markdown",
            ),
        )
        assertEquals(
            "Quoted \"ok\"\\",
            OfflineFirstCoordinator.extractPartialJsonStringField(
                """{"draft_markdown":"Quoted \"ok\"\\""",
                "draft_markdown",
            ),
        )
    }

    @Test
    fun emptyChecksWithHighCalibratedUncertaintyProducesLocalUnverifiedStatus() = runTest {
        val draftJson = """
            {
              "schema_version": "1.0",
              "draft_markdown": "I think the current ECB rate might be around 3%, though I am not sure.",
              "answer_grounding": "unverified_memory",
              "offline_uncertainty": 0.85,
              "pending_checks": []
            }
        """.trimIndent()
        val engine = ScriptedConstrainedEngine(ArrayDeque(listOf(draftJson)))
        val store = InMemoryOfflineDraftQueueStore()
        val coordinator = OfflineFirstCoordinator(
            localLlmEngine = engine,
            queueRepository = store,
            searchClient = object : OfflineCheckSearchClient {
                override suspend fun searchPublicFact(query: String, maxResults: Int) = emptyList<PublicSearchSnippet>()
            },
            calibratorProvider = { loadBundledCalibrator() },
            clock = FakeMonotonicClock(initialNanos = 1_000_000L),
        )

        val result = coordinator.draftOffline(
            turnId = "turn-unverified",
            userPrompt = "What is the current ECB deposit rate today?",
        ).getOrThrow()

        assertEquals(OfflineDraftStatus.LOCAL_UNVERIFIED, result.record.status)
        assertTrue(
            "Expected elevated uncertainty warning, got: ${result.warnings}",
            result.warnings.any { it.contains("unverified", ignoreCase = true) },
        )
    }

    @Test
    fun allPrivacyBlockedSyncSettlesGracefullyWithoutThrowing() = runTest {
        val draftJson = """
            {
              "schema_version": "1.0",
              "draft_markdown": "Checking Sarah's account {{check:c1}}.",
              "answer_grounding": "deferred_to_checks",
              "offline_uncertainty": 0.90,
              "pending_checks": [
                {"id": "c1", "query": "Sarah Chen IBAN DE89 3704 0044 0532 0130 00", "check_type": "live_fact", "invalidation_scope": "slot_fill", "model_uncertainty": 0.90}
              ]
            }
        """.trimIndent()
        val engine = ScriptedConstrainedEngine(ArrayDeque(listOf(draftJson)))
        val store = InMemoryOfflineDraftQueueStore()
        var searchCalls = 0
        val coordinator = OfflineFirstCoordinator(
            localLlmEngine = engine,
            queueRepository = store,
            searchClient = object : OfflineCheckSearchClient {
                override suspend fun searchPublicFact(query: String, maxResults: Int): List<PublicSearchSnippet> {
                    searchCalls += 1
                    return emptyList()
                }
            },
            calibratorProvider = { loadBundledCalibrator() },
            clock = FakeMonotonicClock(initialNanos = 1_000_000L),
        )

        val drafted = coordinator.draftOffline(
            turnId = "turn-blocked",
            userPrompt = "Check Sarah Chen IBAN DE89 3704 0044 0532 0130 00 status.",
        ).getOrThrow()
        // Without entropy, fallback_no_entropy must still yield high deferred probability (no -84 std collapse!)
        assertTrue(
            "Expected fallback_no_entropy to keep deferred probability high, got ${drafted.record.calibratedProbability}",
            drafted.record.calibratedProbability > 0.70,
        )

        val syncRes = coordinator.syncAndReconcile(turnId = "turn-blocked", isOnline = true)
        assertTrue("All-blocked sync should return graceful Result.success, got ${syncRes.exceptionOrNull()}", syncRes.isSuccess)
        val settled = syncRes.getOrThrow()
        assertEquals(0, searchCalls)
        assertEquals(null, settled.record.reconciliation)
        assertEquals("blocked_privacy", settled.record.checks.single().status)
        assertTrue(settled.warnings.any { it.contains("Privacy Firewall", ignoreCase = true) })
    }
}
