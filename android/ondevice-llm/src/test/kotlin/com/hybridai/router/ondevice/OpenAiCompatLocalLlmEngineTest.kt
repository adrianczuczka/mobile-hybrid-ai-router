package com.hybridai.router.ondevice

import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.TimeUnit

class OpenAiCompatLocalLlmEngineTest {

    private lateinit var server: MockWebServer
    private lateinit var client: OkHttpClient
    private lateinit var engine: OpenAiCompatLocalLlmEngine

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        client = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .writeTimeout(5, TimeUnit.SECONDS)
            .build()
        engine = OpenAiCompatLocalLlmEngine(okHttpClient = client)
    }

    @After
    fun tearDown() {
        engine.close()
        server.shutdown()
        client.dispatcher.executorService.shutdown()
        client.connectionPool.evictAll()
    }

    @Test
    fun loadModelProbesHealthAndGeneratesWithJsonSchemaAndThinkingDisabled() = runTest {
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"status":"ok"}"""))
        val draftJson = """{"schema_version":"1.0","draft_markdown":"Hi {{check:c1}}","answer_grounding":"deferred_to_checks","offline_uncertainty":0.85,"pending_checks":[{"id":"c1","query":"ECB deposit rate","check_type":"live_fact","invalidation_scope":"slot_fill","model_uncertainty":0.9}]}"""
        val openAiResp = """
            {
              "choices": [{
                "message": {"role": "assistant", "content": ${kotlinx.serialization.json.JsonPrimitive(draftJson)}},
                "logprobs": {"content": [{"token": "{", "logprob": -0.05}, {"token": "}", "logprob": -0.15}]}
              }],
              "usage": {"completion_tokens": 42}
            }
        """.trimIndent()
        server.enqueue(MockResponse().setResponseCode(200).setBody(openAiResp))

        val baseUrl = server.url("/").toString().trimEnd('/')
        val loadRes = engine.loadModel(
            LocalModelConfig(
                modelId = "offline-first-qwen3-4b-v12-q4km",
                modelPath = baseUrl,
                preferredBackend = LlmBackend.GPU,
            ),
        )
        assertTrue("Expected loadModel success: ${loadRes.exceptionOrNull()}", loadRes.isSuccess)
        assertTrue(engine.availability.value is EngineState.Ready)

        val schema = """{"type":"object","properties":{"draft_markdown":{"type":"string"}}}"""
        val events = engine.generateConstrainedStream(
            prompt = "Draft email with ECB rate",
            systemPrompt = "Return strict JSON",
            maxTokens = 512,
            jsonSchema = schema,
            disableThinking = true,
        ).toList()

        val completed = events.filterIsInstance<LocalStreamEvent.Completed>().single()
        assertEquals(draftJson, completed.fullText)
        assertEquals(42, completed.tokenCount)
        assertNotNull(completed.meanTokenLogprob)
        assertEquals(-0.10, completed.meanTokenLogprob!!, 1e-6)

        val healthReq = server.takeRequest()
        assertEquals("/health", healthReq.path)
        val chatReq = server.takeRequest()
        assertEquals("/v1/chat/completions", chatReq.path)
        val reqBody = chatReq.body.readUtf8()
        assertTrue("Expected enable_thinking=false in request: $reqBody", reqBody.contains("\"enable_thinking\":false"))
        assertTrue("Expected json_schema response_format in request: $reqBody", reqBody.contains("\"type\":\"json_schema\""))
        assertTrue("Expected logprobs=true in request: $reqBody", reqBody.contains("\"logprobs\":true"))
    }

    @Test
    fun fallsBackToJsonObjectWhenServerReturns400OnJsonSchema() = runTest {
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"status":"ok"}"""))
        server.enqueue(MockResponse().setResponseCode(400).setBody("""{"error":"json_schema unsupported"}"""))
        server.enqueue(
            MockResponse().setResponseCode(200).setBody(
                """{"choices":[{"message":{"role":"assistant","content":"{\"ok\":true}"}}],"usage":{"completion_tokens":5}}""",
            ),
        )

        val loadRes = engine.loadModel(
            LocalModelConfig(
                modelId = "test-model",
                modelPath = server.url("/v1").toString(),
            ),
        )
        assertTrue(loadRes.isSuccess)

        val events = engine.generateConstrainedStream(
            prompt = "Hello",
            jsonSchema = """{"type":"object"}""",
            disableThinking = true,
        ).toList()

        val completed = events.filterIsInstance<LocalStreamEvent.Completed>().single()
        assertEquals("""{"ok":true}""", completed.fullText)

        server.takeRequest() // /health
        val req1 = server.takeRequest().body.readUtf8()
        val req2 = server.takeRequest().body.readUtf8()
        assertTrue(req1.contains("\"type\":\"json_schema\""))
        assertTrue("Fallback request should send json_object: $req2", req2.contains("\"type\":\"json_object\""))
    }

    @Test
    fun extractsTop5RenormalizedEntropyFromTopLogprobsArrayAndObject() = runTest {
        server.enqueue(MockResponse().setResponseCode(200).setBody("""{"status":"ok"}"""))
        // Token 0: uniform over 2 candidates -> entropy = ln(2) = 0.69314718056
        // Token 1: single certain candidate -> entropy = 0.0
        val openAiResp = """
            {
              "choices": [{
                "message": {"role": "assistant", "content": "{\"ok\":true}"},
                "logprobs": {
                  "content": [
                    {
                      "token": "{",
                      "logprob": -0.69314718056,
                      "top_logprobs": [
                        {"token": "{", "logprob": -0.69314718056},
                        {"token": "[", "logprob": -0.69314718056}
                      ]
                    },
                    {
                      "token": "}",
                      "logprob": 0.0,
                      "top_logprobs": {"}": 0.0}
                    }
                  ]
                }
              }],
              "usage": {"completion_tokens": 2}
            }
        """.trimIndent()
        server.enqueue(MockResponse().setResponseCode(200).setBody(openAiResp))

        val loadRes = engine.loadModel(
            LocalModelConfig(
                modelId = "offline-first-qwen3-4b-v12-q4km",
                modelPath = server.url("/").toString().trimEnd('/'),
            ),
        )
        assertTrue(loadRes.isSuccess)

        val events = engine.generateConstrainedStream(prompt = "test", disableThinking = true).toList()
        val completed = events.filterIsInstance<LocalStreamEvent.Completed>().single()
        assertNotNull(completed.maxTokenEntropy)
        assertNotNull(completed.prefix8TokenEntropy)
        assertEquals(kotlin.math.ln(2.0), completed.maxTokenEntropy!!, 1e-6)
        assertEquals(kotlin.math.ln(2.0) / 2.0, completed.prefix8TokenEntropy!!, 1e-6)
    }

    @Test
    fun returnsErrorWhenUnloaded() = runTest {
        val events = engine.generateConstrainedStream(prompt = "Hello").toList()
        val err = events.filterIsInstance<LocalStreamEvent.Error>().single()
        assertEquals("ENGINE_NOT_LOADED", err.code)
    }
}
