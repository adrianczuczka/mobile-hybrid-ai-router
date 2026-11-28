package com.hybridai.router.app.network

import com.hybridai.router.app.testutil.FakeMonotonicClock
import com.hybridai.router.core.BatteryContext
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.LocalEngineContext
import com.hybridai.router.core.MemoryContext
import com.hybridai.router.core.NetworkContext
import com.hybridai.router.core.NetworkTransport
import com.hybridai.router.core.PiiCategory
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.core.ReasonCode
import com.hybridai.router.core.RoutingTarget
import com.hybridai.router.core.ThermalContext
import com.hybridai.router.core.ThermalStatus
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.SocketPolicy
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.TimeUnit

class CloudResearchClientTest {

    private lateinit var server: MockWebServer
    private lateinit var okHttp: OkHttpClient

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        okHttp = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .writeTimeout(5, TimeUnit.SECONDS)
            .build()
    }

    @After
    fun tearDown() {
        server.shutdown()
        okHttp.dispatcher.executorService.shutdown()
        okHttp.connectionPool.evictAll()
    }

    private fun newClient(
        baseUrl: String = server.url("/").toString(),
        authToken: String? = null,
        clock: FakeMonotonicClock = FakeMonotonicClock(),
        sseReadTimeoutMs: Long? = 5_000L,
    ): CloudResearchClient = CloudResearchClient(
        configProvider = { CloudBackendConfig(baseUrl = baseUrl, authToken = authToken) },
        okHttpClient = okHttp,
        sseReadTimeoutMs = sseReadTimeoutMs,
        clock = clock,
    )

    @Test
    fun checkHealthParsesOkAndDegradedResponsesAndNormalizesTrailingSlashes() = runBlocking {
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(
                    """
                    {
                      "status": "ok",
                      "version": "0.1.0",
                      "llm_provider": "openrouter",
                      "llm_configured": true,
                      "llm_model": "openai/gpt-4o-mini",
                      "search_providers": ["tavily", "duckduckgo"],
                      "router_model_id": "hybrid-router-multinomial-v1"
                    }
                    """.trimIndent(),
                ),
        )
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(
                    """
                    {
                      "status": "degraded",
                      "version": "0.1.0",
                      "llm_provider": "none",
                      "llm_configured": false,
                      "llm_model": null,
                      "search_providers": ["duckduckgo"],
                      "router_model_id": "hybrid-router-multinomial-v1"
                    }
                    """.trimIndent(),
                ),
        )

        val client = newClient(baseUrl = "${server.url("/").toString().trimEnd('/')}///")

        val okRes = client.checkHealth(requestId = "req_health_1").getOrThrow()
        assertEquals("ok", okRes.status)
        assertTrue(okRes.llmConfigured)
        assertEquals("openai/gpt-4o-mini", okRes.llmModel)
        assertEquals(listOf("tavily", "duckduckgo"), okRes.searchProviders)

        val degradedRes = client.checkHealth(requestId = "req_health_2").getOrThrow()
        assertEquals("degraded", degradedRes.status)
        assertFalse(degradedRes.llmConfigured)
        assertNull(degradedRes.llmModel)

        val req1 = server.takeRequest()
        assertEquals("GET", req1.method)
        assertEquals("/v1/health", req1.path)
        assertEquals("req_health_1", req1.getHeader("X-Request-ID"))
        assertNull(req1.getHeader("Authorization"))
    }

    @Test
    fun listModelsDecodesPricingCatalog() = runBlocking {
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(
                    """
                    {
                      "pricing_version": "2026-04-v1",
                      "currency": "USD",
                      "default_cloud_model": "openai/gpt-4o-mini",
                      "llm_models": [
                        {
                          "model_id": "openai/gpt-4o-mini",
                          "provider": "openrouter",
                          "deployment": "cloud",
                          "input_per_1m_usd": 0.15,
                          "output_per_1m_usd": 0.60,
                          "context_window_tokens": 128000,
                          "notes": "Default fast cloud model"
                        }
                      ],
                      "search_providers": [
                        {
                          "provider_id": "tavily",
                          "cost_per_query_usd": 0.008,
                          "requires_api_key": true,
                          "notes": "Tavily API"
                        }
                      ]
                    }
                    """.trimIndent(),
                ),
        )

        val models = newClient().listModels().getOrThrow()
        assertEquals("USD", models.currency)
        assertEquals("openai/gpt-4o-mini", models.defaultCloudModel)
        assertEquals(1, models.llmModels.size)
        assertEquals(1, models.searchProviders.size)
        assertEquals("/v1/models", server.takeRequest().path)
    }

    @Test
    fun explainRouteSendsStrictDraft202012DeviceContextAndAuthHeader() = runBlocking {
        val sampleDecisionJson = """
            {
              "request_id": "req_explain_1",
              "target": "CLOUD",
              "primary_reason": "CLOUD_COMPLEX_RESEARCH",
              "reason_codes": ["CLOUD_COMPLEX_RESEARCH"],
              "warnings": [],
              "explanation": "Complex synthesis query routed to cloud.",
              "policy_level_triggered": "L6_ML_DECISION",
              "privacy_mode": "strict_local",
              "cloud_allowed": true,
              "outbound_query": "Compare Spanner and CockroachDB",
              "sanitized_query": "Compare Spanner and CockroachDB",
              "estimated_input_tokens": 8,
              "effective_tau_low": 0.35,
              "effective_tau_high": 0.65,
              "effective_binary_tau": 0.50,
              "ml_prediction": null,
              "top_features": [],
              "pii_scan": {
                "has_pii": false,
                "has_high_risk": false,
                "has_medium_risk": false,
                "categories_detected": [],
                "spans": [],
                "redacted_prompt": "Compare Spanner and CockroachDB"
              },
              "cost_estimate": {
                "local_estimated_cost_usd": 0.0,
                "cloud_estimated_cost_usd": 0.009,
                "expected_cost_usd": 0.009,
                "pricing_model_id": "openai/gpt-4o-mini"
              },
              "router_latency_ms": 0.9,
              "cascade_result": null
            }
        """.trimIndent()
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(sampleDecisionJson),
        )

        val nullableCtx = DeviceContext(
            platform = "android",
            osApiLevel = null,
            deviceModel = "Pixel 9",
            battery = BatteryContext(levelPct = 75, isCharging = false, temperatureC = null, powerSaveMode = false),
            thermal = ThermalContext(status = ThermalStatus.NONE, headroom = Double.NaN, effectiveStatus = null),
            memory = MemoryContext(availMemMb = 3072, totalMemMb = 8192, lowMemory = false, processPssMb = null),
            network = NetworkContext(
                isConnected = true,
                isValidated = true,
                isMetered = false,
                transport = NetworkTransport.WIFI,
                downstreamKbps = null,
            ),
            localEngine = LocalEngineContext(
                runtime = "litert_lm",
                modelId = null,
                backend = "NONE",
                isLoaded = false,
            ),
        )

        val client = newClient(authToken = "secret-bearer-token")
        val decision = client.explainRoute(
            RouteExplainRequestDto(
                query = "Compare Spanner and CockroachDB",
                privacyMode = PrivacyMode.STRICT_LOCAL,
                deviceContext = nullableCtx,
            ),
            requestId = "req_explain_1",
        ).getOrThrow()

        assertEquals(RoutingTarget.CLOUD, decision.target)
        assertEquals(ReasonCode.CLOUD_COMPLEX_RESEARCH, decision.primaryReason)

        val recorded = server.takeRequest()
        assertEquals("POST", recorded.method)
        assertEquals("/v1/route/explain", recorded.path)
        assertEquals("Bearer secret-bearer-token", recorded.getHeader("Authorization"))
        val root = Json.parseToJsonElement(recorded.body.readUtf8()).jsonObject
        val dc = root["device_context"]!!.jsonObject
        assertEquals(JsonNull, dc["os_api_level"])
        assertEquals(JsonNull, dc["battery"]!!.jsonObject["temperature_c"])
        assertEquals(JsonNull, dc["thermal"]!!.jsonObject["headroom"])
        assertEquals("NONE", dc["thermal"]!!.jsonObject["effective_status"]!!.jsonPrimitive.content)
        assertEquals(JsonNull, dc["memory"]!!.jsonObject["process_pss_mb"])
        assertEquals(JsonNull, dc["network"]!!.jsonObject["downstream_kbps"])
        assertEquals(JsonNull, dc["local_engine"]!!.jsonObject["model_id"])
    }

    @Test
    fun researchNonStreamingSerializesRouteContextAndDecodesResponse() = runBlocking {
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(sampleDonePayload("req_sync_1", "Verified report [1].")),
        )

        val resp = newClient().research(
            ResearchRequestDto(
                requestId = "req_sync_1",
                query = "Summarize redacted [REDACTED_EMAIL_1] report",
                privacyMode = PrivacyMode.REDACT_THEN_CLOUD,
                piiRedacted = true,
                redactedCategories = listOf(PiiCategory.EMAIL),
                routeContext = RouteContextDto(pCloud = 0.94, routeSource = RouteSourceDto.ML_CLOUD),
            ),
        ).getOrThrow()

        assertEquals("Verified report [1].", resp.answer)
        assertEquals(1, resp.citations.size)
        val recorded = server.takeRequest()
        assertEquals("/v1/research", recorded.path)
        assertNull(recorded.getHeader("Authorization"))
        val bodyObj = Json.parseToJsonElement(recorded.body.readUtf8()).jsonObject
        assertEquals("ML_CLOUD", bodyObj["route_context"]!!.jsonObject["route_source"]!!.jsonPrimitive.content)
        assertEquals("true", bodyObj["pii_redacted"]!!.jsonPrimitive.content)
    }

    @Test
    fun streamResearchHappyPathTracksTtftAndReconcilesDoneAnswer() = runBlocking {
        val clock = FakeMonotonicClock(initialNanos = 10_000_000_000L)
        val sseBody = buildString {
            append("event: status\n")
            append("""data: {"stage":"planning","detail":"Generating sub-queries","elapsed_ms":12.0}""")
            append("\n\n")
            append("event: sources\n")
            append(
                """data: {"sub_queries":["q1"],"citations":[{"index":1,"title":"Official Docs","url":"https://example.org/docs","snippet":"Verified snippet","domain":"example.org","score":0.95,"fetched":true}],"search_status":"ok","search_ms":110.0}""",
            )
            append("\n\n")
            // Empty delta before real token must be ignored and must not corrupt TTFT
            append("event: delta\n")
            append("""data: {"text":"","token_index":0}""")
            append("\n\n")
            append("event: delta\n")
            append("""data: {"text":"Draft [1] [99] ","token_index":1}""")
            append("\n\n")
            append("event: delta\n")
            append("""data: {"text":"details.","token_index":2}""")
            append("\n\n")
            append("event: done\n")
            append("data: ${sampleDonePayload("req_sse_1", "Draft [1] details.")}")
            append("\n\n")
        }

        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream; charset=utf-8")
                .addHeader("X-Request-ID", "req_sse_1")
                .setBody(sseBody),
        )

        val client = newClient(authToken = "tok-123", clock = clock)
        val events = mutableListOf<CloudStreamEvent>()
        client.streamResearch(
            ResearchRequestDto(
                requestId = "req_sse_1",
                query = "Compare Spanner and CockroachDB",
                routeContext = RouteContextDto(pCloud = 0.99, routeSource = RouteSourceDto.ML_CLOUD),
            ),
        ).collect { event ->
            if (event is CloudStreamEvent.Status) {
                clock.advanceMs(125L)
            } else if (event is CloudStreamEvent.Delta) {
                clock.advanceMs(30L)
            }
            events.add(event)
        }

        val req = server.takeRequest()
        assertEquals("POST", req.method)
        assertEquals("/v1/research/stream", req.path)
        assertEquals("text/event-stream", req.getHeader("Accept"))
        assertEquals("no-cache", req.getHeader("Cache-Control"))
        assertEquals("req_sse_1", req.getHeader("X-Request-ID"))
        assertEquals("Bearer tok-123", req.getHeader("Authorization"))

        assertTrue(events[0] is CloudStreamEvent.Status)
        assertTrue(events[1] is CloudStreamEvent.Sources)
        val deltas = events.filterIsInstance<CloudStreamEvent.Delta>()
        assertEquals(2, deltas.size)
        assertNotNull(deltas[0].clientTtftMs)
        assertNull(deltas[1].clientTtftMs)

        val done = events.last() as CloudStreamEvent.Done
        // Final done.answer strips hallucinated [99] from streamed draft
        assertEquals("Draft [1] details.", done.response.answer)
        assertEquals(1.0, done.response.citationCoverageRatio, 1e-6)
        assertNotNull(done.clientTtftMs)
        assertTrue(done.clientTotalMs >= done.clientTtftMs!!)
    }

    @Test
    fun preStreamWrappedHttpErrorsOnSseParsedCleanly() = runBlocking {
        val cases = listOf(
            Triple(503, CloudErrorCodes.LLM_PROVIDER_UNCONFIGURED, false),
            Triple(422, CloudErrorCodes.VALIDATION_ERROR, false),
            Triple(401, CloudErrorCodes.AUTH_ERROR, false),
        )
        for ((status, code, retryable) in cases) {
            server.enqueue(
                MockResponse()
                    .setResponseCode(status)
                    .addHeader("Content-Type", "application/json")
                    .addHeader("X-Request-ID", "req_err_$status")
                    .setBody(
                        """{"error":{"code":"$code","message":"Failure $status","retryable":$retryable,"request_id":"req_err_$status"}}""",
                    ),
            )
        }

        val client = newClient()
        for ((status, code, retryable) in cases) {
            val events = client.streamResearch(
                ResearchRequestDto(requestId = "req_err_$status", query = "Test query"),
            ).toList()
            assertEquals(1, events.size)
            val err = (events.single() as CloudStreamEvent.Error).error
            assertEquals(code, err.code)
            assertEquals("Failure $status", err.message)
            assertEquals(retryable, err.retryable)
            assertEquals("req_err_$status", err.requestId)
            assertEquals(status, err.httpStatus)
            assertFalse(err.isMidStream)
        }
    }

    @Test
    fun midStreamFlatSseErrorEventParsedCleanlyWithoutDuplicateTerminals() = runBlocking {
        val sseBody = buildString {
            append("event: status\n")
            append("""data: {"stage":"searching","detail":"Running search","elapsed_ms":20.0}""")
            append("\n\n")
            append("event: delta\n")
            append("""data: {"text":"Partial ","token_index":0}""")
            append("\n\n")
            // Flat ErrorDetailDto (NOT wrapped in {"error": ...})
            append("event: error\n")
            append("""data: {"code":"UPSTREAM_RATE_LIMIT","message":"Rate limited","retryable":true,"request_id":"req_mid"}""")
            append("\n\n")
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody(sseBody),
        )

        val events = newClient().streamResearch(
            ResearchRequestDto(requestId = "req_mid", query = "Query triggering mid-stream error"),
        ).toList()

        val errors = events.filterIsInstance<CloudStreamEvent.Error>()
        assertEquals(1, errors.size)
        val err = errors.single().error
        assertEquals(CloudErrorCodes.UPSTREAM_RATE_LIMIT, err.code)
        assertEquals("Rate limited", err.message)
        assertTrue(err.retryable)
        assertEquals("req_mid", err.requestId)
        assertTrue(err.isMidStream)
    }

    @Test
    fun malformedSseJsonPrematureEofAndWrongContentTypeEmitCleanErrors() = runBlocking {
        // 1. Malformed delta JSON
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream")
                .setBody("event: delta\ndata: {not valid json}\n\n"),
        )
        // 2. Premature EOF (no done / no error)
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream")
                .setBody("event: status\ndata: {\"stage\":\"planning\",\"detail\":\"hi\",\"elapsed_ms\":1.0}\n\n"),
        )
        // 3. HTTP 200 HTML captive portal / wrong content type
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/html")
                .setBody("<html><body>Sign in</body></html>"),
        )

        val client = newClient()
        val e1 = client.streamResearch(ResearchRequestDto(query = "q1")).toList().last() as CloudStreamEvent.Error
        assertEquals(CloudErrorCodes.INVALID_RESPONSE, e1.error.code)

        val e2 = client.streamResearch(ResearchRequestDto(query = "q2")).toList().last() as CloudStreamEvent.Error
        assertEquals(CloudErrorCodes.STREAM_CLOSED_PREMATURELY, e2.error.code)
        assertTrue(e2.error.retryable)

        val e3 = client.streamResearch(ResearchRequestDto(query = "q3")).toList().last() as CloudStreamEvent.Error
        assertEquals(CloudErrorCodes.INVALID_RESPONSE, e3.error.code)
    }

    @Test
    fun invalidBaseUrlsRejectWithZeroHttpRequests() = runBlocking {
        val invalidUrls = listOf("", "   ", "ftp://example.com", "http://10.0.2.2:8000?a=1", "not-a-url")
        for (bad in invalidUrls) {
            val client = newClient(baseUrl = bad)
            val health = client.checkHealth()
            assertTrue("Expected failure for '$bad'", health.isFailure)
            val apiErr = (health.exceptionOrNull() as CloudApiException).apiError
            assertEquals(CloudErrorCodes.INVALID_BACKEND_URL, apiErr.code)

            val sseEvents = client.streamResearch(ResearchRequestDto(query = "hello")).toList()
            assertEquals(1, sseEvents.size)
            assertEquals(CloudErrorCodes.INVALID_BACKEND_URL, (sseEvents.single() as CloudStreamEvent.Error).error.code)
        }
        assertEquals(0, server.requestCount)
    }

    @Test
    fun cancellingInFlightSseStreamAbortsPromptly() = runBlocking {
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream")
                .setSocketPolicy(SocketPolicy.NO_RESPONSE),
        )

        val client = newClient(sseReadTimeoutMs = 30_000L)
        withTimeout(3_000L) {
            val job = launch(kotlinx.coroutines.Dispatchers.IO) {
                client.streamResearch(ResearchRequestDto(query = "slow query")).collect {}
            }
            // Wait for request to reach MockWebServer on IO thread, then cancel promptly.
            val req = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
                server.takeRequest(2_000L, TimeUnit.MILLISECONDS)
            }
            assertNotNull(req)
            job.cancel("User cancelled")
            job.join()
        }
    }

    @Test
    fun strictDeviceContextSerializationAlwaysEmitsSixNullablesAndEffectiveThermal() {
        val ctx = DeviceContext(
            platform = "android",
            osApiLevel = null,
            deviceModel = "TestPhone",
            battery = BatteryContext(levelPct = 50, isCharging = false, temperatureC = null, powerSaveMode = false),
            thermal = ThermalContext(status = ThermalStatus.NONE, headroom = Double.NaN, effectiveStatus = null),
            memory = MemoryContext(availMemMb = 2048, totalMemMb = 4096, lowMemory = false, processPssMb = null),
            network = NetworkContext(
                isConnected = true,
                isValidated = true,
                isMetered = false,
                transport = NetworkTransport.WIFI,
                downstreamKbps = null,
            ),
            localEngine = LocalEngineContext(
                runtime = "litert_lm",
                modelId = null,
                backend = "NONE",
                isLoaded = false,
            ),
        )

        val encoded = WireRequestJson.encodeToString(DeviceContext.serializer(), ctx)
        val obj = Json.parseToJsonElement(encoded).jsonObject
        assertEquals(JsonNull, obj["os_api_level"])
        assertEquals(JsonNull, obj["battery"]!!.jsonObject["temperature_c"])
        assertEquals(JsonNull, obj["thermal"]!!.jsonObject["headroom"])
        assertEquals("NONE", obj["thermal"]!!.jsonObject["effective_status"]!!.jsonPrimitive.content)
        assertEquals(JsonNull, obj["memory"]!!.jsonObject["process_pss_mb"])
        assertEquals(JsonNull, obj["network"]!!.jsonObject["downstream_kbps"])
        assertEquals(JsonNull, obj["local_engine"]!!.jsonObject["model_id"])
    }

    @Test
    fun invalidBearerTokensRejectUpfrontWithAuthErrorAndZeroHttpRequests() = runBlocking {
        val badTokens = listOf(
            "tokén",
            "secret\u200Btoken",
            "secret\u00A0token",
            "secret-🔑",
            "bad\ntoken",
            "bad\r\nX-Injected: yes",
            "bad token",
        )
        for (token in badTokens) {
            val client = newClient(authToken = token)

            val explainRes = client.explainRoute(RouteExplainRequestDto(query = "hello"), requestId = "req_auth_1")
            assertTrue("explainRoute should fail for token=$token", explainRes.isFailure)
            val explainErr = (explainRes.exceptionOrNull() as CloudApiException).apiError
            assertEquals(CloudErrorCodes.AUTH_ERROR, explainErr.code)
            assertFalse(explainErr.retryable)
            assertNull(explainErr.httpStatus)
            assertFalse(explainErr.isMidStream)

            val syncRes = client.research(ResearchRequestDto(requestId = "req_auth_2", query = "hello"))
            assertTrue("research should fail for token=$token", syncRes.isFailure)
            val syncErr = (syncRes.exceptionOrNull() as CloudApiException).apiError
            assertEquals(CloudErrorCodes.AUTH_ERROR, syncErr.code)
            assertFalse(syncErr.retryable)
            assertNull(syncErr.httpStatus)
            assertFalse(syncErr.isMidStream)

            val sseEvents = client.streamResearch(ResearchRequestDto(requestId = "req_auth_3", query = "hello")).toList()
            assertEquals(1, sseEvents.size)
            val sseErr = (sseEvents.single() as CloudStreamEvent.Error).error
            assertEquals(CloudErrorCodes.AUTH_ERROR, sseErr.code)
            assertFalse(sseErr.retryable)
            assertNull(sseErr.httpStatus)
            assertFalse(sseErr.isMidStream)
        }
        assertEquals(0, server.requestCount)
    }

    @Test
    fun nonFiniteBatteryTemperatureSanitizedToNullAcrossAllPostEndpoints() = runBlocking {
        val sampleDecisionJson = """
            {
              "request_id": "req_nan_explain",
              "target": "CLOUD",
              "primary_reason": "CLOUD_COMPLEX_RESEARCH",
              "reason_codes": ["CLOUD_COMPLEX_RESEARCH"],
              "warnings": [],
              "explanation": "Complex query",
              "policy_level_triggered": "L6_ML_DECISION",
              "privacy_mode": "strict_local",
              "cloud_allowed": true,
              "outbound_query": "hello",
              "sanitized_query": "hello",
              "estimated_input_tokens": 2,
              "effective_tau_low": 0.35,
              "effective_tau_high": 0.65,
              "effective_binary_tau": 0.50,
              "ml_prediction": null,
              "top_features": [],
              "pii_scan": {
                "has_pii": false,
                "has_high_risk": false,
                "has_medium_risk": false,
                "categories_detected": [],
                "spans": [],
                "redacted_prompt": "hello"
              },
              "cost_estimate": {
                "local_estimated_cost_usd": 0.0,
                "cloud_estimated_cost_usd": 0.009,
                "expected_cost_usd": 0.009,
                "pricing_model_id": "openai/gpt-4o-mini"
              },
              "router_latency_ms": 0.5,
              "cascade_result": null
            }
        """.trimIndent()
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(sampleDecisionJson),
        )
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(sampleDonePayload("req_nan_sync", "Sync answer [1].")),
        )
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody("event: done\ndata: ${sampleDonePayload("req_nan_sse", "SSE answer [1].")}\n\n"),
        )

        val nanCtx = DeviceContext.defaultHealthy().copy(
            battery = BatteryContext(levelPct = 50, isCharging = false, temperatureC = Double.NaN, powerSaveMode = false),
        )
        val client = newClient()

        assertTrue(
            client.explainRoute(
                RouteExplainRequestDto(query = "hello", deviceContext = nanCtx),
                requestId = "req_nan_explain",
            ).isSuccess,
        )
        assertTrue(
            client.research(
                ResearchRequestDto(requestId = "req_nan_sync", query = "hello", deviceContext = nanCtx),
            ).isSuccess,
        )
        val sseEvents = client.streamResearch(
            ResearchRequestDto(requestId = "req_nan_sse", query = "hello", deviceContext = nanCtx),
        ).toList()
        assertTrue(sseEvents.last() is CloudStreamEvent.Done)

        repeat(3) {
            val body = Json.parseToJsonElement(server.takeRequest().body.readUtf8()).jsonObject
            assertEquals(JsonNull, body["device_context"]!!.jsonObject["battery"]!!.jsonObject["temperature_c"])
        }
    }

    @Test
    fun baseUrlsWithEmbeddedCredentialsRejectedWithZeroHttpRequests() = runBlocking {
        val credentialUrls = listOf(
            "http://user:pass@127.0.0.1:8000",
            "http://user@127.0.0.1:8000",
            "https://:secret@example.com",
        )
        for (badUrl in credentialUrls) {
            val client = newClient(baseUrl = badUrl)
            val health = client.checkHealth()
            assertTrue("Expected failure for $badUrl", health.isFailure)
            assertEquals(
                CloudErrorCodes.INVALID_BACKEND_URL,
                (health.exceptionOrNull() as CloudApiException).apiError.code,
            )

            val sseEvents = client.streamResearch(ResearchRequestDto(query = "hello")).toList()
            assertEquals(1, sseEvents.size)
            assertEquals(
                CloudErrorCodes.INVALID_BACKEND_URL,
                (sseEvents.single() as CloudStreamEvent.Error).error.code,
            )
        }
        assertEquals(0, server.requestCount)
    }

    @Test
    fun syncResearchSanitizesNegativeCostsTimingsAndCoverageParityWithSse() = runBlocking {
        val dirtyPayload = """{"request_id":"req_dirty","answer":"Answer [1].","citations":[],"sub_queries":[],"search_status":"ok","provider":{"llm_provider":"openrouter","llm_model":"openai/gpt-4o-mini","search_providers":[]},"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"search_queries_count":0,"llm_cost_usd":-1.0,"search_cost_usd":-2.0,"total_cost_usd":-3.0,"usage_estimated":false},"timing":{"plan_ms":-1.0,"search_ms":-2.0,"fetch_ms":-3.0,"llm_ttft_ms":-4.0,"e2e_ttft_ms":-5.0,"total_ms":-6.0},"citation_coverage_ratio":2.5,"finish_reason":"stop"}"""
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .addHeader("Content-Type", "application/json")
                .setBody(dirtyPayload),
        )
        val resp = newClient().research(ResearchRequestDto(requestId = "req_dirty", query = "hello")).getOrThrow()
        assertEquals(0.0, resp.usage.llmCostUsd, 1e-9)
        assertEquals(0.0, resp.usage.searchCostUsd, 1e-9)
        assertEquals(0.0, resp.usage.totalCostUsd, 1e-9)
        assertEquals(0.0, resp.timing.totalMs, 1e-9)
        assertEquals(1.0, resp.citationCoverageRatio, 1e-9)
    }

    private fun sampleDonePayload(requestId: String, answer: String): String =
        """{"request_id":"$requestId","answer":"$answer","citations":[{"index":1,"title":"Official Docs","url":"https://example.org/docs","snippet":"Verified snippet","domain":"example.org","score":0.95,"fetched":true}],"sub_queries":["q1"],"search_status":"ok","provider":{"llm_provider":"openrouter","llm_model":"openai/gpt-4o-mini","search_providers":["tavily"]},"usage":{"prompt_tokens":200,"completion_tokens":45,"total_tokens":245,"search_queries_count":1,"llm_cost_usd":0.000057,"search_cost_usd":0.008,"total_cost_usd":0.008057,"usage_estimated":false},"timing":{"plan_ms":10.0,"search_ms":110.0,"fetch_ms":50.0,"llm_ttft_ms":90.0,"e2e_ttft_ms":260.0,"total_ms":420.0},"citation_coverage_ratio":1.0,"finish_reason":"stop"}"""
}
