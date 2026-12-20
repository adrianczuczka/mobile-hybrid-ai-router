package com.hybridai.router.app.offlinefirst

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import androidx.work.ListenableWorker
import androidx.work.NetworkType
import androidx.work.testing.TestListenableWorkerBuilder
import com.hybridai.router.app.AppSettingsStore
import com.hybridai.router.offlinefirst.OfflineDraftResponse
import com.hybridai.router.offlinefirst.PendingCheck
import kotlinx.coroutines.test.runTest
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class OfflineSyncWorkerTest {

    private lateinit var context: Context
    private lateinit var store: SqliteOfflineDraftQueueStore
    private lateinit var server: MockWebServer

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
        context.deleteDatabase("test_offline_sync_worker.db")
        store = SqliteOfflineDraftQueueStore(context, dbName = "test_offline_sync_worker.db")
        server = MockWebServer().apply { start() }
        AppSettingsStore(context).updateReviewChecksBeforeSend(false)
        AppSettingsStore(context).updateBackendBaseUrl(server.url("/").toString())
    }

    @After
    fun tearDown() {
        OfflineSyncWorker.testQueueRepositoryOverride = null
        OfflineSyncWorker.testSearchClientOverride = null
        runCatching { store.close() }
        runCatching { server.shutdown() }
    }

    @Test
    fun workerFetchesCleanExtractViaBackendAndPersistsAcrossProcessRecreation() = runTest {
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "application/json")
                .setBody(
                    """
                    {
                      "request_id": "req_test",
                      "query": "European Central Bank deposit facility rate",
                      "sanitized_query": "European Central Bank deposit facility rate",
                      "results": [
                        {
                          "index": 1,
                          "title": "ECB Key Interest Rates",
                          "url": "https://www.ecb.europa.eu/stats/rates",
                          "domain": "ecb.europa.eu",
                          "snippet": "The ECB deposit facility rate is 2.75 percent.",
                          "provider": "wikipedia",
                          "score": 0.95,
                          "fetched": true
                        }
                      ],
                      "search_status": "ok",
                      "providers_used": ["wikipedia"],
                      "search_ms": 12.0,
                      "fetch_ms": 20.0,
                      "total_ms": 35.0,
                      "llm_cost_usd": 0.0
                    }
                    """.trimIndent(),
                ),
        )

        val draft = OfflineDraftResponse(
            answerGrounding = "user_text_only",
            draftMarkdown = "ECB rate is {{check:c1}}.",
            offlineUncertainty = 0.85,
            pendingChecks = listOf(
                PendingCheck(
                    id = "c1",
                    query = "European Central Bank deposit facility rate",
                    checkType = "live_fact",
                    invalidationScope = "slot_only",
                    modelUncertainty = 0.9,
                ),
                PendingCheck(
                    id = "c2",
                    query = "alice@example.com account balance",
                    checkType = "live_fact",
                    invalidationScope = "slot_only",
                    modelUncertainty = 0.9,
                ),
            ),
        )
        store.saveDraft(
            OfflineDraftRecord(
                turnId = "turn_wm_1",
                userPrompt = "Reply to alice@example.com quoting the current ECB deposit rate.",
                createdAtMs = 1_700_000_000_000L,
                status = OfflineDraftStatus.DRAFT_NEEDS_CHECK,
                draft = draft,
                calibratedProbability = 0.88,
                calibratorAction = "defer_to_checks",
                calibratorLatencyMs = 0.2,
                checks = listOf(
                    StoredCheckState(
                        id = "c1",
                        query = "European Central Bank deposit facility rate",
                        checkType = "live_fact",
                        invalidationScope = "slot_only",
                        modelUncertainty = 0.9,
                        allowedByPrivacyGate = true,
                        status = "pending",
                    ),
                    StoredCheckState(
                        id = "c2",
                        query = "alice@example.com account balance",
                        checkType = "live_fact",
                        invalidationScope = "slot_only",
                        modelUncertainty = 0.9,
                        allowedByPrivacyGate = false,
                        status = "blocked_privacy",
                    ),
                ),
            ),
        )

        OfflineSyncWorker.testQueueRepositoryOverride = store
        OfflineSyncWorker.testSearchClientOverride = LiveOfflineCheckSearchGateway(
            okHttpClient = OkHttpClient(),
            duckDuckGoBaseUrl = "http://127.0.0.1:1/",
            wikipediaApiBaseUrl = "http://127.0.0.1:1/",
            backendBaseUrlProvider = { server.url("/").toString() },
        )

        val worker = TestListenableWorkerBuilder<OfflineSyncWorker>(context).build()
        val result = worker.doWork()
        assertEquals(ListenableWorker.Result.success(), result)
        assertEquals(1, server.requestCount)
        val recorded = server.takeRequest()
        assertEquals("/v1/search/extract", recorded.path)
        assertEquals("POST", recorded.method)

        // Simulate app process recreation by opening a fresh SQLite handle.
        val reopenedStore = SqliteOfflineDraftQueueStore(context, dbName = "test_offline_sync_worker.db")
        try {
            val reloaded = reopenedStore.getDraft("turn_wm_1")!!
            val c1 = reloaded.checks.first { it.id == "c1" }
            val c2 = reloaded.checks.first { it.id == "c2" }
            assertEquals("fetched", c1.status)
            assertEquals(1, c1.evidence.size)
            assertTrue(c1.evidence.first().snippet.contains("2.75 percent"))
            assertFalse(c2.allowedByPrivacyGate)
            assertEquals("blocked_privacy", c2.status)
        } finally {
            reopenedStore.close()
        }
    }

    @Test
    fun workerRespectsReviewBeforeSendAndMakesZeroNetworkRequests() = runTest {
        AppSettingsStore(context).updateReviewChecksBeforeSend(true)
        var calls = 0
        OfflineSyncWorker.testQueueRepositoryOverride = store
        OfflineSyncWorker.testSearchClientOverride = object : OfflineCheckSearchClient {
            override suspend fun searchPublicFact(query: String, maxResults: Int): List<PublicSearchSnippet> {
                calls += 1
                return emptyList()
            }
        }

        val worker = TestListenableWorkerBuilder<OfflineSyncWorker>(context).build()
        val result = worker.doWork()
        assertEquals(ListenableWorker.Result.success(), result)
        assertEquals(0, calls)
    }

    @Test
    fun schedulerConfiguresConnectedNetworkAndBatteryNotLowConstraints() {
        val req = OfflineSyncScheduler.buildWorkRequest()
        assertEquals(NetworkType.CONNECTED, req.workSpec.constraints.requiredNetworkType)
        assertTrue(req.workSpec.constraints.requiresBatteryNotLow())
    }
}
