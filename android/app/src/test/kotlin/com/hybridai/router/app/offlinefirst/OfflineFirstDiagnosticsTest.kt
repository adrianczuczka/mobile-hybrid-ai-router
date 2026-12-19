package com.hybridai.router.app.offlinefirst

import kotlinx.coroutines.test.runTest
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.TimeUnit

class OfflineFirstDiagnosticsTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun diagnosticsStorePersistsTrimmedJsonlRingBuffer() {
        val file = File(tempFolder.root, "diag/events.jsonl")
        val store = OfflineFirstDiagnosticsStore(file = file, maxEvents = 3)

        repeat(5) { idx ->
            store.record(
                OfflineFirstDiagnosticEvent(
                    eventType = "draft_turn",
                    modelId = "offline-first-qwen3-4b-v12-q4km",
                    activeBackend = "GPU",
                    ttftMs = 800.0 + idx,
                    tokens = 40 + idx,
                    tokPerSec = 14.2,
                ),
            )
        }

        assertEquals(3, store.count())
        val lines = store.readJsonl().lines()
        assertEquals(3, lines.size)
        assertTrue(lines.first().contains("\"tokens\":42"))
        assertTrue(lines.last().contains("\"tokens\":44"))

        store.clear()
        assertEquals(0, store.count())
        assertEquals("", store.readJsonl())
    }

    @Test
    fun gistUploaderCreatesPatchesAndRecreatesOn404PrivateGist() = runTest {
        val server = MockWebServer()
        server.start()
        val client = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .build()
        try {
            val uploader = GitHubGistDiagnosticsUploader(
                okHttpClient = client,
                tokenProvider = { "ghp_test_token_123" },
                apiBaseUrl = server.url("/").toString(),
            )

            // 1. Initial upload -> POST /gists with public=false
            server.enqueue(
                MockResponse().setResponseCode(201).setBody(
                    """{"id":"gist_abc123","html_url":"https://gist.github.com/u/gist_abc123"}""",
                ),
            )
            val created = uploader.uploadJsonl("""{"event_type":"model_load"}""", existingRemoteId = null).getOrThrow()
            assertEquals("gist_abc123", created.remoteId)
            assertEquals(1, created.uploadedLines)
            val req1 = server.takeRequest()
            assertEquals("POST", req1.method)
            assertEquals("/gists", req1.path)
            assertEquals("Bearer ghp_test_token_123", req1.getHeader("Authorization"))
            val body1 = req1.body.readUtf8()
            assertTrue(body1.contains("\"public\":false"))
            assertTrue(body1.contains(GitHubGistDiagnosticsUploader.DEFAULT_GIST_FILENAME))

            // 2. Subsequent upload -> PATCH /gists/gist_abc123
            server.enqueue(
                MockResponse().setResponseCode(200).setBody(
                    """{"id":"gist_abc123","html_url":"https://gist.github.com/u/gist_abc123"}""",
                ),
            )
            val updated = uploader.uploadJsonl(
                "{\"event_type\":\"model_load\"}\n{\"event_type\":\"draft_turn\"}",
                existingRemoteId = "gist_abc123",
            ).getOrThrow()
            assertEquals(2, updated.uploadedLines)
            val req2 = server.takeRequest()
            assertEquals("PATCH", req2.method)
            assertEquals("/gists/gist_abc123", req2.path)
            assertFalse(req2.body.readUtf8().contains("\"public\""))

            // 3. Deleted gist (404) -> falls back to POST /gists
            server.enqueue(MockResponse().setResponseCode(404).setBody("""{"message":"Not Found"}"""))
            server.enqueue(
                MockResponse().setResponseCode(201).setBody(
                    """{"id":"gist_new999","html_url":"https://gist.github.com/u/gist_new999"}""",
                ),
            )
            val recreated = uploader.uploadJsonl("""{"event_type":"draft_turn"}""", existingRemoteId = "gist_abc123").getOrThrow()
            assertEquals("gist_new999", recreated.remoteId)
            assertEquals("PATCH", server.takeRequest().method)
            assertEquals("POST", server.takeRequest().method)
        } finally {
            server.shutdown()
            client.dispatcher.executorService.shutdown()
            client.connectionPool.evictAll()
        }
    }
}
