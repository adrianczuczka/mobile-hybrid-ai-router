package com.hybridai.router.app.network

import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.RouteDecision
import com.hybridai.router.telemetry.MonotonicClock
import com.hybridai.router.telemetry.SystemMonotonicClock
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.serialization.KSerializer
import okhttp3.Call
import okhttp3.Callback
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okhttp3.ResponseBody
import okhttp3.sse.EventSource
import okhttp3.sse.EventSourceListener
import okhttp3.sse.EventSources
import okio.Buffer
import java.io.IOException
import java.net.SocketTimeoutException
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

interface CloudResearchGateway {
    suspend fun checkHealth(requestId: String? = null): Result<HealthResponseDto>
    suspend fun listModels(requestId: String? = null): Result<ModelsResponseDto>
    suspend fun explainRoute(request: RouteExplainRequestDto, requestId: String? = null): Result<RouteDecision>
    suspend fun research(request: ResearchRequestDto): Result<ResearchResponseDto>
    fun streamResearch(request: ResearchRequestDto): Flow<CloudStreamEvent>
}

/**
 * Production OkHttp + `okhttp-sse` client for the FastAPI cloud research backend.
 *
 * Implements:
 * - `GET /v1/health`
 * - `GET /v1/models`
 * - `POST /v1/route/explain`
 * - `POST /v1/research`
 * - `POST /v1/research/stream` (SSE over POST with `Accept: text/event-stream` and `X-Request-ID`)
 */
class CloudResearchClient(
    private val configProvider: () -> CloudBackendConfig,
    private val okHttpClient: OkHttpClient = defaultOkHttpClient(),
    private val sseReadTimeoutMs: Long? = DEFAULT_SSE_READ_TIMEOUT_MS,
    private val clock: MonotonicClock = SystemMonotonicClock,
    private val requestIdGenerator: () -> String = { generateRequestId() },
) : CloudResearchGateway {

    private val sseClient: OkHttpClient = if (sseReadTimeoutMs != null) {
        okHttpClient.newBuilder()
            .readTimeout(sseReadTimeoutMs, TimeUnit.MILLISECONDS)
            .callTimeout(0L, TimeUnit.MILLISECONDS)
            .build()
    } else {
        okHttpClient.newBuilder()
            .callTimeout(0L, TimeUnit.MILLISECONDS)
            .build()
    }

    override suspend fun checkHealth(requestId: String?): Result<HealthResponseDto> {
        val reqId = sanitizeOrGenerateRequestId(requestId)
        val config = configProvider()
        val url = resolveEndpointUrl(config.baseUrl, PATH_HEALTH, reqId)
            .getOrElse { return Result.failure(it) }
        val request = buildGetRequest(url = url, requestId = reqId, validatedAuthToken = null)
        return executeJsonRequest(
            request = request,
            requestId = reqId,
            deserializer = HealthResponseDto.serializer(),
        )
    }

    override suspend fun listModels(requestId: String?): Result<ModelsResponseDto> {
        val reqId = sanitizeOrGenerateRequestId(requestId)
        val config = configProvider()
        val url = resolveEndpointUrl(config.baseUrl, PATH_MODELS, reqId)
            .getOrElse { return Result.failure(it) }
        val request = buildGetRequest(url = url, requestId = reqId, validatedAuthToken = null)
        return executeJsonRequest(
            request = request,
            requestId = reqId,
            deserializer = ModelsResponseDto.serializer(),
        )
    }

    override suspend fun explainRoute(
        request: RouteExplainRequestDto,
        requestId: String?,
    ): Result<RouteDecision> {
        val reqId = sanitizeOrGenerateRequestId(requestId)
        val config = configProvider()
        val url = resolveEndpointUrl(config.baseUrl, PATH_ROUTE_EXPLAIN, reqId)
            .getOrElse { return Result.failure(it) }
        val validatedToken = validateBearerToken(config.authToken, reqId)
            .getOrElse { return Result.failure(it) }
        val effectiveRequest = normalizeRouteExplainRequest(request)
        val bodyJson = encodeRequestBody(RouteExplainRequestDto.serializer(), effectiveRequest, reqId)
            .getOrElse { return Result.failure(it) }
        val httpRequest = buildPostRequest(
            url = url,
            jsonBody = bodyJson,
            requestId = reqId,
            validatedAuthToken = validatedToken,
            acceptHeader = APPLICATION_JSON,
            noCache = false,
        )
        return executeJsonRequest(
            request = httpRequest,
            requestId = reqId,
            deserializer = RouteDecision.serializer(),
        )
    }

    override suspend fun research(request: ResearchRequestDto): Result<ResearchResponseDto> {
        val reqId = sanitizeOrGenerateRequestId(request.requestId)
        val config = configProvider()
        val url = resolveEndpointUrl(config.baseUrl, PATH_RESEARCH, reqId)
            .getOrElse { return Result.failure(it) }
        val validatedToken = validateBearerToken(config.authToken, reqId)
            .getOrElse { return Result.failure(it) }
        if (request.query.isBlank()) {
            return Result.failure(
                CloudApiException(
                    CloudApiError(
                        code = CloudErrorCodes.VALIDATION_ERROR,
                        message = "Query must not be empty or whitespace-only.",
                        retryable = false,
                        requestId = reqId,
                    ),
                ),
            )
        }
        val effectiveRequest = normalizeResearchRequest(request, reqId)
        val bodyJson = encodeRequestBody(ResearchRequestDto.serializer(), effectiveRequest, reqId)
            .getOrElse { return Result.failure(it) }
        val httpRequest = buildPostRequest(
            url = url,
            jsonBody = bodyJson,
            requestId = reqId,
            validatedAuthToken = validatedToken,
            acceptHeader = APPLICATION_JSON,
            noCache = false,
        )
        return executeJsonRequest(
            request = httpRequest,
            requestId = reqId,
            deserializer = ResearchResponseDto.serializer(),
        ).map(::sanitizeResearchResponse)
    }

    override fun streamResearch(request: ResearchRequestDto): Flow<CloudStreamEvent> = callbackFlow {
        val reqId = sanitizeOrGenerateRequestId(request.requestId)
        val config = configProvider()
        val endpointUrl = resolveEndpointUrl(config.baseUrl, PATH_RESEARCH_STREAM, reqId)
            .getOrElse { exc ->
                val apiError = (exc as? CloudApiException)?.apiError ?: CloudApiError(
                    code = CloudErrorCodes.INVALID_BACKEND_URL,
                    message = exc.message ?: "Invalid backend URL.",
                    retryable = false,
                    requestId = reqId,
                )
                trySend(CloudStreamEvent.Error(error = apiError, clientTotalMs = 0.0))
                close()
                return@callbackFlow
            }

        val validatedToken = validateBearerToken(config.authToken, reqId)
            .getOrElse { exc ->
                val apiError = (exc as? CloudApiException)?.apiError ?: CloudApiError(
                    code = CloudErrorCodes.AUTH_ERROR,
                    message = exc.message ?: "API Bearer token contains invalid characters.",
                    retryable = false,
                    requestId = reqId,
                )
                trySend(CloudStreamEvent.Error(error = apiError, clientTotalMs = 0.0))
                close()
                return@callbackFlow
            }

        if (request.query.isBlank()) {
            trySend(
                CloudStreamEvent.Error(
                    error = CloudApiError(
                        code = CloudErrorCodes.VALIDATION_ERROR,
                        message = "Query must not be empty or whitespace-only.",
                        retryable = false,
                        requestId = reqId,
                    ),
                    clientTotalMs = 0.0,
                ),
            )
            close()
            return@callbackFlow
        }

        val effectiveRequest = normalizeResearchRequest(request, reqId)
        val bodyJson = encodeRequestBody(ResearchRequestDto.serializer(), effectiveRequest, reqId)
            .getOrElse { exc ->
                val apiError = (exc as? CloudApiException)?.apiError ?: CloudApiError(
                    code = CloudErrorCodes.VALIDATION_ERROR,
                    message = exc.message ?: "Failed to serialize request payload.",
                    retryable = false,
                    requestId = reqId,
                )
                trySend(CloudStreamEvent.Error(error = apiError, clientTotalMs = 0.0))
                close()
                return@callbackFlow
            }

        val httpRequest = buildPostRequest(
            url = endpointUrl,
            jsonBody = bodyJson,
            requestId = reqId,
            validatedAuthToken = validatedToken,
            acceptHeader = TEXT_EVENT_STREAM,
            noCache = true,
        )

        val startNanos = clock.elapsedRealtimeNanos()
        val firstDeltaNanos = AtomicLong(-1L)
        val terminalEmitted = AtomicBoolean(false)
        val activeRequestId = AtomicReference(reqId)

        fun elapsedMs(): Double =
            ((clock.elapsedRealtimeNanos() - startNanos) / NANOS_PER_MS).coerceAtLeast(0.0)

        fun measuredTtftMs(): Double? = firstDeltaNanos.get()
            .takeIf { it >= 0L }
            ?.let { ((it - startNanos) / NANOS_PER_MS).coerceAtLeast(0.0) }

        fun emitTerminalError(error: CloudApiError) {
            if (terminalEmitted.compareAndSet(false, true)) {
                trySend(CloudStreamEvent.Error(error = error, clientTotalMs = elapsedMs()))
                close()
            }
        }

        val listener = object : EventSourceListener() {
            override fun onOpen(eventSource: EventSource, response: Response) {
                response.header(HEADER_REQUEST_ID)
                    ?.trim()
                    ?.takeIf { it.isNotEmpty() }
                    ?.let { activeRequestId.set(it) }
            }

            override fun onEvent(eventSource: EventSource, id: String?, type: String?, data: String) {
                if (terminalEmitted.get()) return
                try {
                    when (type) {
                        "status" -> {
                            val dto = WireResponseJson.decodeFromString(SseStatusEventDto.serializer(), data)
                            trySend(
                                CloudStreamEvent.Status(
                                    stage = dto.stage,
                                    detail = dto.detail,
                                    elapsedMs = dto.elapsedMs,
                                ),
                            )
                        }

                        "sources" -> {
                            val dto = WireResponseJson.decodeFromString(SseSourcesEventDto.serializer(), data)
                            trySend(
                                CloudStreamEvent.Sources(
                                    subQueries = dto.subQueries,
                                    citations = dto.citations,
                                    searchStatus = dto.searchStatus,
                                    searchMs = dto.searchMs,
                                ),
                            )
                        }

                        "delta" -> {
                            val dto = WireResponseJson.decodeFromString(SseDeltaEventDto.serializer(), data)
                            if (dto.text.isEmpty()) return
                            var firstTtft: Double? = null
                            if (firstDeltaNanos.compareAndSet(-1L, clock.elapsedRealtimeNanos())) {
                                firstTtft = ((firstDeltaNanos.get() - startNanos) / NANOS_PER_MS)
                                    .coerceAtLeast(0.0)
                            }
                            trySend(
                                CloudStreamEvent.Delta(
                                    text = dto.text,
                                    tokenIndex = dto.tokenIndex,
                                    clientTtftMs = firstTtft,
                                ),
                            )
                        }

                        "done" -> {
                            val dto = WireResponseJson.decodeFromString(ResearchResponseDto.serializer(), data)
                            val sanitized = sanitizeResearchResponse(dto)
                            if (terminalEmitted.compareAndSet(false, true)) {
                                trySend(
                                    CloudStreamEvent.Done(
                                        response = sanitized,
                                        clientTtftMs = measuredTtftMs(),
                                        clientTotalMs = elapsedMs(),
                                    ),
                                )
                                close()
                            }
                        }

                        "error" -> {
                            val detail = parseSseErrorPayload(data, activeRequestId.get())
                            emitTerminalError(
                                CloudApiError(
                                    code = detail.code,
                                    message = detail.message,
                                    retryable = detail.retryable,
                                    requestId = detail.requestId.ifBlank { activeRequestId.get() },
                                    httpStatus = null,
                                    isMidStream = true,
                                ),
                            )
                            eventSource.cancel()
                        }

                        else -> Unit
                    }
                } catch (exc: Exception) {
                    emitTerminalError(
                        CloudApiError(
                            code = CloudErrorCodes.INVALID_RESPONSE,
                            message = "Failed to parse SSE '$type' event: ${exc.message ?: exc::class.java.simpleName}",
                            retryable = false,
                            requestId = activeRequestId.get(),
                            httpStatus = null,
                            isMidStream = true,
                        ),
                    )
                    eventSource.cancel()
                }
            }

            override fun onClosed(eventSource: EventSource) {
                emitTerminalError(
                    CloudApiError(
                        code = CloudErrorCodes.STREAM_CLOSED_PREMATURELY,
                        message = "Cloud research stream closed before completion.",
                        retryable = true,
                        requestId = activeRequestId.get(),
                        httpStatus = null,
                        isMidStream = true,
                    ),
                )
            }

            override fun onFailure(eventSource: EventSource, t: Throwable?, response: Response?) {
                if (terminalEmitted.get()) return
                val apiError = when {
                    response != null && !response.isSuccessful -> {
                        val headerReqId = response.header(HEADER_REQUEST_ID)
                            ?.trim()
                            ?.takeIf { it.isNotEmpty() }
                            ?: activeRequestId.get()
                        val bodyText = runCatching {
                            readBoundedUtf8(response.body, MAX_ERROR_BODY_BYTES, truncateOnLimit = true)
                        }.getOrDefault("")
                        parseHttpError(response.code, bodyText, headerReqId)
                    }

                    response != null && response.isSuccessful && t is IllegalStateException -> {
                        val headerReqId = response.header(HEADER_REQUEST_ID)
                            ?.trim()
                            ?.takeIf { it.isNotEmpty() }
                            ?: activeRequestId.get()
                        val bodyText = runCatching {
                            readBoundedUtf8(response.body, MAX_ERROR_BODY_BYTES, truncateOnLimit = true)
                        }.getOrDefault("")
                        parseErrorEnvelopeOrNull(bodyText, response.code, headerReqId)
                            ?: CloudApiError(
                                code = CloudErrorCodes.INVALID_RESPONSE,
                                message = t.message ?: "Server returned non-SSE content type.",
                                retryable = false,
                                requestId = headerReqId,
                                httpStatus = response.code,
                                isMidStream = false,
                            )
                    }

                    t is SocketTimeoutException -> CloudApiError(
                        code = CloudErrorCodes.TIMEOUT,
                        message = "Cloud research request timed out.",
                        retryable = true,
                        requestId = activeRequestId.get(),
                        httpStatus = response?.code,
                        isMidStream = response != null && response.isSuccessful,
                    )

                    else -> CloudApiError(
                        code = CloudErrorCodes.NETWORK_ERROR,
                        message = t?.message?.takeIf { it.isNotBlank() }
                            ?: "Unable to reach cloud research backend.",
                        retryable = true,
                        requestId = activeRequestId.get(),
                        httpStatus = response?.code,
                        isMidStream = response != null && response.isSuccessful,
                    )
                }
                emitTerminalError(apiError)
            }
        }

        val eventSource = EventSources.createFactory(sseClient).newEventSource(httpRequest, listener)
        awaitClose {
            terminalEmitted.set(true)
            eventSource.cancel()
        }
    }.buffer(Channel.UNLIMITED)

    private data class RawHttpResponse(
        val statusCode: Int,
        val isSuccessful: Boolean,
        val requestIdHeader: String?,
        val bodyText: String,
    )

    private suspend fun <T> executeJsonRequest(
        request: Request,
        requestId: String,
        deserializer: KSerializer<T>,
    ): Result<T> {
        val raw = try {
            executeRawRequest(request)
        } catch (ce: CancellationException) {
            throw ce
        } catch (ste: SocketTimeoutException) {
            return Result.failure(
                CloudApiException(
                    CloudApiError(
                        code = CloudErrorCodes.TIMEOUT,
                        message = "Request to cloud backend timed out.",
                        retryable = true,
                        requestId = requestId,
                    ),
                    ste,
                ),
            )
        } catch (ioe: IOException) {
            return Result.failure(
                CloudApiException(
                    CloudApiError(
                        code = CloudErrorCodes.NETWORK_ERROR,
                        message = ioe.message?.takeIf { it.isNotBlank() }
                            ?: "Network error contacting cloud backend.",
                        retryable = true,
                        requestId = requestId,
                    ),
                    ioe,
                ),
            )
        }

        val effectiveReqId = raw.requestIdHeader
            ?.trim()
            ?.takeIf { it.isNotEmpty() }
            ?: requestId

        if (!raw.isSuccessful) {
            return Result.failure(
                CloudApiException(parseHttpError(raw.statusCode, raw.bodyText, effectiveReqId)),
            )
        }

        return try {
            val decoded = WireResponseJson.decodeFromString(deserializer, raw.bodyText)
            Result.success(decoded)
        } catch (exc: Exception) {
            Result.failure(
                CloudApiException(
                    CloudApiError(
                        code = CloudErrorCodes.INVALID_RESPONSE,
                        message = "Invalid JSON response from backend: ${exc.message ?: exc::class.java.simpleName}",
                        retryable = false,
                        requestId = effectiveReqId,
                        httpStatus = raw.statusCode,
                    ),
                    exc,
                ),
            )
        }
    }

    private suspend fun executeRawRequest(
        request: Request,
        maxResponseBytes: Long = MAX_REST_RESPONSE_BYTES,
    ): RawHttpResponse = suspendCancellableCoroutine { cont ->
        val call = okHttpClient.newCall(request)
        cont.invokeOnCancellation { call.cancel() }
        call.enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                if (cont.isActive) {
                    cont.resumeWithException(e)
                }
            }

            override fun onResponse(call: Call, response: Response) {
                try {
                    val raw = response.use { res ->
                        val isOk = res.isSuccessful
                        val bodyText = readBoundedUtf8(
                            body = res.body,
                            maxBytes = if (isOk) maxResponseBytes else MAX_ERROR_BODY_BYTES,
                            truncateOnLimit = !isOk,
                        )
                        RawHttpResponse(
                            statusCode = res.code,
                            isSuccessful = isOk,
                            requestIdHeader = res.header(HEADER_REQUEST_ID),
                            bodyText = bodyText,
                        )
                    }
                    if (cont.isActive) {
                        cont.resume(raw)
                    }
                } catch (t: Throwable) {
                    if (cont.isActive) {
                        cont.resumeWithException(t)
                    }
                }
            }
        })
    }

    private fun resolveEndpointUrl(
        rawBaseUrl: String,
        endpointPath: String,
        requestId: String,
    ): Result<HttpUrl> {
        val base = normalizeBaseUrl(rawBaseUrl).getOrElse { exc ->
            return Result.failure(
                CloudApiException(
                    CloudApiError(
                        code = CloudErrorCodes.INVALID_BACKEND_URL,
                        message = exc.message ?: "Invalid backend URL.",
                        retryable = false,
                        requestId = requestId,
                    ),
                    exc,
                ),
            )
        }
        val cleanPath = endpointPath.trimStart('/')
        return Result.success(base.newBuilder().addPathSegments(cleanPath).build())
    }

    private fun buildGetRequest(
        url: HttpUrl,
        requestId: String,
        validatedAuthToken: String?,
    ): Request {
        val builder = Request.Builder()
            .url(url)
            .get()
            .header(HEADER_ACCEPT, APPLICATION_JSON)
            .header(HEADER_REQUEST_ID, requestId)
        if (validatedAuthToken != null) {
            builder.header(HEADER_AUTHORIZATION, "Bearer $validatedAuthToken")
        }
        return builder.build()
    }

    private fun buildPostRequest(
        url: HttpUrl,
        jsonBody: String,
        requestId: String,
        validatedAuthToken: String?,
        acceptHeader: String,
        noCache: Boolean,
    ): Request {
        val builder = Request.Builder()
            .url(url)
            .post(jsonBody.toRequestBody(JSON_MEDIA_TYPE))
            .header(HEADER_ACCEPT, acceptHeader)
            .header(HEADER_REQUEST_ID, requestId)
        if (noCache) {
            builder.header(HEADER_CACHE_CONTROL, "no-cache")
        }
        if (validatedAuthToken != null) {
            builder.header(HEADER_AUTHORIZATION, "Bearer $validatedAuthToken")
        }
        return builder.build()
    }

    private fun <T> encodeRequestBody(
        serializer: KSerializer<T>,
        value: T,
        requestId: String,
    ): Result<String> = runCatching {
        WireRequestJson.encodeToString(serializer, value)
    }.fold(
        onSuccess = { Result.success(it) },
        onFailure = { exc ->
            Result.failure(
                CloudApiException(
                    CloudApiError(
                        code = CloudErrorCodes.VALIDATION_ERROR,
                        message = "Failed to serialize request payload: ${exc.message ?: exc::class.java.simpleName}",
                        retryable = false,
                        requestId = requestId,
                        httpStatus = null,
                        isMidStream = false,
                    ),
                    exc,
                ),
            )
        },
    )

    private fun normalizeRouteExplainRequest(
        request: RouteExplainRequestDto,
    ): RouteExplainRequestDto = request.copy(
        deviceContext = sanitizeDeviceContext(request.deviceContext),
    )

    private fun normalizeResearchRequest(
        request: ResearchRequestDto,
        reqId: String,
    ): ResearchRequestDto = request.copy(
        requestId = reqId,
        maxSources = request.maxSources.coerceIn(1, 10),
        deviceContext = sanitizeDeviceContext(request.deviceContext),
        routeContext = request.routeContext?.let { rc ->
            rc.copy(pCloud = rc.pCloud?.takeIf { it.isFinite() }?.coerceIn(0.0, 1.0))
        },
        modelOverride = request.modelOverride?.trim()?.takeIf {
            it.isNotEmpty() && it.length <= 128 && it.none { ch -> ch.code < 0x20 || ch.code == 0x7F }
        },
    )

    private fun sanitizeDeviceContext(ctx: DeviceContext?): DeviceContext? {
        if (ctx == null) return null
        val safeTemp = ctx.battery.temperatureC?.takeIf { it.isFinite() && it in -40.0..120.0 }
        val safeHeadroom = ctx.thermal.headroom?.takeIf { it.isFinite() }
        return ctx.copy(
            battery = ctx.battery.copy(temperatureC = safeTemp),
            thermal = ctx.thermal.copy(headroom = safeHeadroom),
        )
    }

    private fun sanitizeResearchResponse(dto: ResearchResponseDto): ResearchResponseDto {
        val safeUsage = dto.usage.copy(
            llmCostUsd = dto.usage.llmCostUsd.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            searchCostUsd = dto.usage.searchCostUsd.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            totalCostUsd = dto.usage.totalCostUsd.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
        )
        val safeTiming = dto.timing.copy(
            planMs = dto.timing.planMs.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            searchMs = dto.timing.searchMs.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            fetchMs = dto.timing.fetchMs.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            llmTtftMs = dto.timing.llmTtftMs.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            e2eTtftMs = dto.timing.e2eTtftMs.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            totalMs = dto.timing.totalMs.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
        )
        return dto.copy(
            usage = safeUsage,
            timing = safeTiming,
            citationCoverageRatio = dto.citationCoverageRatio
                .takeIf { it.isFinite() }
                ?.coerceIn(0.0, 1.0)
                ?: 0.0,
        )
    }

    private fun sanitizeOrGenerateRequestId(raw: String?): String {
        val trimmed = raw?.trim()
        return if (!trimmed.isNullOrEmpty() && REQUEST_ID_REGEX.matches(trimmed)) {
            trimmed
        } else {
            requestIdGenerator()
        }
    }

    private fun validateBearerToken(raw: String?, requestId: String): Result<String?> {
        val trimmed = raw?.trim()
        if (trimmed.isNullOrEmpty()) return Result.success(null)
        if (trimmed.any { ch -> ch.code !in 0x21..0x7E }) {
            return Result.failure(
                CloudApiException(
                    CloudApiError(
                        code = CloudErrorCodes.AUTH_ERROR,
                        message = "API Bearer token contains invalid whitespace, control, or non-ASCII characters.",
                        retryable = false,
                        requestId = requestId,
                        httpStatus = null,
                        isMidStream = false,
                    ),
                ),
            )
        }
        return Result.success(trimmed)
    }

    private fun parseSseErrorPayload(data: String, fallbackRequestId: String): ErrorDetailDto {
        runCatching {
            WireResponseJson.decodeFromString(ErrorDetailDto.serializer(), data)
        }.getOrNull()?.let { return it }

        runCatching {
            WireResponseJson.decodeFromString(ErrorEnvelopeDto.serializer(), data).error
        }.getOrNull()?.let { return it }

        return ErrorDetailDto(
            code = CloudErrorCodes.UPSTREAM_ERROR,
            message = sanitizeBodyPreview(data).ifBlank { "Cloud research stream reported an error." },
            retryable = false,
            requestId = fallbackRequestId,
        )
    }

    private fun parseErrorEnvelopeOrNull(
        bodyText: String,
        httpStatus: Int,
        fallbackRequestId: String,
    ): CloudApiError? {
        if (bodyText.isBlank()) return null
        val detail = runCatching {
            WireResponseJson.decodeFromString(ErrorEnvelopeDto.serializer(), bodyText).error
        }.getOrNull() ?: runCatching {
            WireResponseJson.decodeFromString(ErrorDetailDto.serializer(), bodyText)
        }.getOrNull() ?: return null

        return CloudApiError(
            code = detail.code,
            message = detail.message,
            retryable = detail.retryable,
            requestId = detail.requestId.ifBlank { fallbackRequestId },
            httpStatus = httpStatus,
            isMidStream = false,
        )
    }

    private fun parseHttpError(
        statusCode: Int,
        bodyText: String,
        fallbackRequestId: String,
    ): CloudApiError {
        parseErrorEnvelopeOrNull(bodyText, statusCode, fallbackRequestId)?.let { return it }

        val (code, retryable) = when (statusCode) {
            401, 403 -> CloudErrorCodes.AUTH_ERROR to false
            422 -> CloudErrorCodes.VALIDATION_ERROR to false
            429 -> CloudErrorCodes.RATE_LIMITED to true
            502 -> CloudErrorCodes.UPSTREAM_ERROR to true
            503 -> CloudErrorCodes.SERVICE_UNAVAILABLE to true
            504 -> CloudErrorCodes.UPSTREAM_TIMEOUT to true
            else -> CloudErrorCodes.HTTP_ERROR to (statusCode >= 500)
        }
        val preview = sanitizeBodyPreview(bodyText)
        val msg = if (preview.isNotEmpty()) {
            "HTTP $statusCode: $preview"
        } else {
            "Cloud backend returned HTTP $statusCode."
        }
        return CloudApiError(
            code = code,
            message = msg,
            retryable = retryable,
            requestId = fallbackRequestId,
            httpStatus = statusCode,
            isMidStream = false,
        )
    }

    private fun sanitizeBodyPreview(raw: String): String =
        raw.replace(Regex("[\\x00-\\x1F\\x7F]+"), " ")
            .trim()
            .take(MAX_ERROR_PREVIEW_CHARS)

    private fun readBoundedUtf8(
        body: ResponseBody?,
        maxBytes: Long,
        truncateOnLimit: Boolean,
    ): String {
        if (body == null) return ""
        val source = body.source()
        val sink = Buffer()
        var totalRead = 0L
        while (totalRead < maxBytes) {
            val toRead = minOf(READ_CHUNK_BYTES, maxBytes - totalRead)
            val read = source.read(sink, toRead)
            if (read == -1L) {
                return sink.readUtf8()
            }
            totalRead += read
        }
        if (!truncateOnLimit) {
            val probe = Buffer()
            if (source.read(probe, 1L) != -1L) {
                throw IOException("Response body exceeded maximum allowed size of $maxBytes bytes.")
            }
        }
        return sink.readUtf8()
    }

    companion object {
        const val PATH_HEALTH: String = "/v1/health"
        const val PATH_MODELS: String = "/v1/models"
        const val PATH_ROUTE_EXPLAIN: String = "/v1/route/explain"
        const val PATH_RESEARCH: String = "/v1/research"
        const val PATH_RESEARCH_STREAM: String = "/v1/research/stream"

        const val DEFAULT_SSE_READ_TIMEOUT_MS: Long = 90_000L
        private const val MAX_ERROR_BODY_BYTES: Long = 65_536L
        private const val MAX_REST_RESPONSE_BYTES: Long = 2_000_000L
        private const val READ_CHUNK_BYTES: Long = 8_192L
        private const val MAX_ERROR_PREVIEW_CHARS: Int = 200
        private const val NANOS_PER_MS: Double = 1_000_000.0

        private const val HEADER_ACCEPT: String = "Accept"
        private const val HEADER_AUTHORIZATION: String = "Authorization"
        private const val HEADER_CACHE_CONTROL: String = "Cache-Control"
        private const val HEADER_REQUEST_ID: String = "X-Request-ID"
        private const val APPLICATION_JSON: String = "application/json"
        private const val TEXT_EVENT_STREAM: String = "text/event-stream"

        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
        private val REQUEST_ID_REGEX = Regex("^[A-Za-z0-9._:-]{1,128}$")

        fun defaultOkHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(15, TimeUnit.SECONDS)
            .writeTimeout(15, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            .callTimeout(75, TimeUnit.SECONDS)
            .retryOnConnectionFailure(true)
            .build()

        fun generateRequestId(): String =
            "android_${UUID.randomUUID().toString().replace("-", "").take(16)}"

        fun normalizeBaseUrl(raw: String): Result<HttpUrl> {
            val trimmed = raw.trim()
            if (trimmed.isEmpty()) {
                return Result.failure(IllegalArgumentException("Backend base URL must not be blank."))
            }
            if (trimmed.any { ch -> ch.code < 0x20 || ch.code == 0x7F }) {
                return Result.failure(
                    IllegalArgumentException("Backend base URL contains invalid control characters."),
                )
            }
            val stripped = trimmed.trimEnd('/')
            val parsed = stripped.toHttpUrlOrNull()
                ?: return Result.failure(IllegalArgumentException("Invalid backend URL: '$trimmed'"))
            if (parsed.scheme != "http" && parsed.scheme != "https") {
                return Result.failure(
                    IllegalArgumentException("Backend URL must use http or https scheme."),
                )
            }
            if (parsed.host.isBlank()) {
                return Result.failure(IllegalArgumentException("Backend URL must include a valid host."))
            }
            if (parsed.username.isNotEmpty() || parsed.password.isNotEmpty()) {
                return Result.failure(
                    IllegalArgumentException("Backend base URL must not contain embedded credentials."),
                )
            }
            if (parsed.query != null || parsed.fragment != null) {
                return Result.failure(
                    IllegalArgumentException(
                        "Backend base URL must not contain query parameters or fragments.",
                    ),
                )
            }
            return Result.success(parsed)
        }
    }
}
