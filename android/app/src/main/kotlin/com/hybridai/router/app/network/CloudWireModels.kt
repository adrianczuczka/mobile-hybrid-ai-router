package com.hybridai.router.app.network

import com.hybridai.router.app.BuildConfig
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.PiiCategory
import com.hybridai.router.core.PrivacyMode
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json

/**
 * Strict Draft 2020-12 JSON encoder for outbound `/v1` API requests.
 *
 * `encodeDefaults = true` and `explicitNulls = true` guarantee every required key in
 * `shared/schemas/device_context.schema.json` and `shared/schemas/research_api.schema.json`
 * is emitted verbatim on the wire, including explicit JSON `null` values for nullable fields.
 */
@OptIn(ExperimentalSerializationApi::class)
val WireRequestJson: Json = Json {
    encodeDefaults = true
    explicitNulls = true
    ignoreUnknownKeys = false
}

/**
 * Forward-compatible JSON decoder for backend `/v1` REST and SSE responses.
 */
val WireResponseJson: Json = Json {
    ignoreUnknownKeys = true
    isLenient = false
}

data class CloudBackendConfig(
    val baseUrl: String = BuildConfig.DEFAULT_BACKEND_URL,
    val authToken: String? = null,
) {
    companion object {
        const val DEFAULT_EMULATOR_BASE_URL: String = "http://10.0.2.2:8000"
        const val DEFAULT_ADB_REVERSE_URL: String = "http://127.0.0.1:8000"
    }
}

object CloudErrorCodes {
    const val VALIDATION_ERROR: String = "VALIDATION_ERROR"
    const val LLM_PROVIDER_UNCONFIGURED: String = "LLM_PROVIDER_UNCONFIGURED"
    const val AUTH_ERROR: String = "AUTH_ERROR"
    const val RATE_LIMITED: String = "RATE_LIMITED"
    const val UPSTREAM_RATE_LIMIT: String = "UPSTREAM_RATE_LIMIT"
    const val UPSTREAM_TIMEOUT: String = "UPSTREAM_TIMEOUT"
    const val UPSTREAM_ERROR: String = "UPSTREAM_ERROR"
    const val SERVICE_UNAVAILABLE: String = "SERVICE_UNAVAILABLE"
    const val INTERNAL_ERROR: String = "INTERNAL_ERROR"

    const val INVALID_BACKEND_URL: String = "INVALID_BACKEND_URL"
    const val NETWORK_ERROR: String = "NETWORK_ERROR"
    const val TIMEOUT: String = "TIMEOUT"
    const val INVALID_RESPONSE: String = "INVALID_RESPONSE"
    const val STREAM_CLOSED_PREMATURELY: String = "STREAM_CLOSED_PREMATURELY"
    const val HTTP_ERROR: String = "HTTP_ERROR"
}

data class CloudApiError(
    val code: String,
    val message: String,
    val retryable: Boolean,
    val requestId: String,
    val httpStatus: Int? = null,
    val isMidStream: Boolean = false,
)

class CloudApiException(
    val apiError: CloudApiError,
    cause: Throwable? = null,
) : RuntimeException("[${apiError.code}] ${apiError.message}", cause)

@Serializable
data class HealthResponseDto(
    val status: String,
    val version: String,
    @SerialName("llm_provider") val llmProvider: String,
    @SerialName("llm_configured") val llmConfigured: Boolean,
    @SerialName("llm_model") val llmModel: String? = null,
    @SerialName("search_providers") val searchProviders: List<String> = emptyList(),
    @SerialName("router_model_id") val routerModelId: String = "",
)

@Serializable
data class ModelProfileDto(
    @SerialName("model_id") val modelId: String,
    val provider: String,
    val deployment: String,
    @SerialName("input_per_1m_usd") val inputPer1mUsd: Double,
    @SerialName("output_per_1m_usd") val outputPer1mUsd: Double,
    @SerialName("context_window_tokens") val contextWindowTokens: Int,
    val notes: String = "",
)

@Serializable
data class SearchProviderPricingDto(
    @SerialName("provider_id") val providerId: String,
    @SerialName("cost_per_query_usd") val costPerQueryUsd: Double,
    @SerialName("requires_api_key") val requiresApiKey: Boolean,
    val notes: String = "",
)

@Serializable
data class ModelsResponseDto(
    @SerialName("pricing_version") val pricingVersion: String,
    val currency: String,
    @SerialName("default_cloud_model") val defaultCloudModel: String,
    @SerialName("llm_models") val llmModels: List<ModelProfileDto>,
    @SerialName("search_providers") val searchProviders: List<SearchProviderPricingDto>,
)

@Serializable
data class RouteExplainRequestDto(
    val query: String,
    @SerialName("privacy_mode") val privacyMode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
    @SerialName("device_context") val deviceContext: DeviceContext? = null,
    @SerialName("enable_cascade") val enableCascade: Boolean = true,
)

@Serializable
enum class RouteSourceDto {
    @SerialName("ML_CLOUD")
    ML_CLOUD,

    @SerialName("CASCADE_ESCALATED")
    CASCADE_ESCALATED,

    @SerialName("USER_DEEPENED")
    USER_DEEPENED,

    @SerialName("DEVICE_OFFLOAD")
    DEVICE_OFFLOAD,

    @SerialName("DIRECT_API")
    DIRECT_API,
}

@Serializable
data class RouteContextDto(
    @SerialName("p_cloud") val pCloud: Double? = null,
    @SerialName("route_source") val routeSource: RouteSourceDto,
    @SerialName("cascade_reason") val cascadeReason: String? = null,
)

@Serializable
data class ResearchRequestDto(
    @SerialName("request_id") val requestId: String? = null,
    val query: String,
    @SerialName("privacy_mode") val privacyMode: PrivacyMode = PrivacyMode.REDACT_THEN_CLOUD,
    @SerialName("pii_redacted") val piiRedacted: Boolean = false,
    @SerialName("redacted_categories") val redactedCategories: List<PiiCategory> = emptyList(),
    @SerialName("max_sources") val maxSources: Int = 5,
    @SerialName("search_depth") val searchDepth: String = "basic",
    @SerialName("enable_web_search") val enableWebSearch: Boolean = true,
    @SerialName("device_context") val deviceContext: DeviceContext? = null,
    @SerialName("route_context") val routeContext: RouteContextDto? = null,
    @SerialName("model_override") val modelOverride: String? = null,
)

@Serializable
data class CitationDto(
    val index: Int,
    val title: String,
    val url: String,
    val snippet: String = "",
    val domain: String = "",
    val score: Double = 0.0,
    val fetched: Boolean = false,
)

@Serializable
data class ProviderInfoDto(
    @SerialName("llm_provider") val llmProvider: String,
    @SerialName("llm_model") val llmModel: String,
    @SerialName("search_providers") val searchProviders: List<String> = emptyList(),
)

@Serializable
data class UsageMetricsDto(
    @SerialName("prompt_tokens") val promptTokens: Int = 0,
    @SerialName("completion_tokens") val completionTokens: Int = 0,
    @SerialName("total_tokens") val totalTokens: Int = 0,
    @SerialName("search_queries_count") val searchQueriesCount: Int = 0,
    @SerialName("llm_cost_usd") val llmCostUsd: Double = 0.0,
    @SerialName("search_cost_usd") val searchCostUsd: Double = 0.0,
    @SerialName("total_cost_usd") val totalCostUsd: Double = 0.0,
    @SerialName("usage_estimated") val usageEstimated: Boolean = false,
)

@Serializable
data class TimingMetricsDto(
    @SerialName("plan_ms") val planMs: Double = 0.0,
    @SerialName("search_ms") val searchMs: Double = 0.0,
    @SerialName("fetch_ms") val fetchMs: Double = 0.0,
    @SerialName("llm_ttft_ms") val llmTtftMs: Double = 0.0,
    @SerialName("e2e_ttft_ms") val e2eTtftMs: Double = 0.0,
    @SerialName("total_ms") val totalMs: Double = 0.0,
)

@Serializable
data class ResearchResponseDto(
    @SerialName("request_id") val requestId: String,
    val answer: String,
    val citations: List<CitationDto> = emptyList(),
    @SerialName("sub_queries") val subQueries: List<String> = emptyList(),
    @SerialName("search_status") val searchStatus: String = "ok",
    val provider: ProviderInfoDto,
    val usage: UsageMetricsDto,
    val timing: TimingMetricsDto,
    @SerialName("citation_coverage_ratio") val citationCoverageRatio: Double = 0.0,
    @SerialName("finish_reason") val finishReason: String = "stop",
)

@Serializable
data class SseStatusEventDto(
    val stage: String,
    val detail: String = "",
    @SerialName("elapsed_ms") val elapsedMs: Double = 0.0,
)

@Serializable
data class SseSourcesEventDto(
    @SerialName("sub_queries") val subQueries: List<String> = emptyList(),
    val citations: List<CitationDto> = emptyList(),
    @SerialName("search_status") val searchStatus: String = "ok",
    @SerialName("search_ms") val searchMs: Double = 0.0,
)

@Serializable
data class SseDeltaEventDto(
    val text: String,
    @SerialName("token_index") val tokenIndex: Int = 0,
)

@Serializable
data class ErrorDetailDto(
    val code: String,
    val message: String,
    val retryable: Boolean = false,
    @SerialName("request_id") val requestId: String = "",
)

@Serializable
data class ErrorEnvelopeDto(
    val error: ErrorDetailDto,
)

sealed interface CloudStreamEvent {
    data class Status(
        val stage: String,
        val detail: String,
        val elapsedMs: Double,
    ) : CloudStreamEvent

    data class Sources(
        val subQueries: List<String>,
        val citations: List<CitationDto>,
        val searchStatus: String,
        val searchMs: Double,
    ) : CloudStreamEvent

    data class Delta(
        val text: String,
        val tokenIndex: Int,
        val clientTtftMs: Double?,
    ) : CloudStreamEvent

    data class Done(
        val response: ResearchResponseDto,
        val clientTtftMs: Double?,
        val clientTotalMs: Double,
    ) : CloudStreamEvent

    data class Error(
        val error: CloudApiError,
        val clientTotalMs: Double,
    ) : CloudStreamEvent
}
