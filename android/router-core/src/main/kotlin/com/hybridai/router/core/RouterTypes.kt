package com.hybridai.router.core

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.Transient
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.Json

// ---------------------------------------------------------------------------
// Exceptions
// ---------------------------------------------------------------------------

open class RouterCoreError(
    message: String,
    cause: Throwable? = null,
) : RuntimeException(message, cause)

class ModelIntegrityError(
    message: String,
    cause: Throwable? = null,
) : RouterCoreError(message, cause)

class ArtifactValidationError(
    message: String,
    cause: Throwable? = null,
) : RouterCoreError(message, cause)

// ---------------------------------------------------------------------------
// Shared JSON Configuration
// ---------------------------------------------------------------------------

@OptIn(ExperimentalSerializationApi::class)
val RouterJson: Json = Json {
    encodeDefaults = true
    explicitNulls = true
    ignoreUnknownKeys = false
}

// ---------------------------------------------------------------------------
// Enums & Exact Wire Strings
// ---------------------------------------------------------------------------

@Serializable
enum class IntentClass(val wireValue: String) {
    @SerialName("LOCAL_TRANSFORM")
    LOCAL_TRANSFORM("LOCAL_TRANSFORM"),

    @SerialName("LOCAL_SIMPLE_QA")
    LOCAL_SIMPLE_QA("LOCAL_SIMPLE_QA"),

    @SerialName("CLOUD_FRESHNESS")
    CLOUD_FRESHNESS("CLOUD_FRESHNESS"),

    @SerialName("CLOUD_COMPLEX_RESEARCH")
    CLOUD_COMPLEX_RESEARCH("CLOUD_COMPLEX_RESEARCH"),
    ;

    companion object {
        val ORDER: List<IntentClass> = listOf(
            LOCAL_TRANSFORM,
            LOCAL_SIMPLE_QA,
            CLOUD_FRESHNESS,
            CLOUD_COMPLEX_RESEARCH,
        )

        fun fromWireValue(value: String): IntentClass =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown IntentClass: $value")
    }
}

@Serializable
enum class RoutingTarget(val wireValue: String) {
    @SerialName("LOCAL")
    LOCAL("LOCAL"),

    @SerialName("CLOUD")
    CLOUD("CLOUD"),

    @SerialName("LOCAL_THEN_CASCADE")
    LOCAL_THEN_CASCADE("LOCAL_THEN_CASCADE"),

    @SerialName("BLOCKED_PRIVACY_NO_LOCAL")
    BLOCKED_PRIVACY_NO_LOCAL("BLOCKED_PRIVACY_NO_LOCAL"),

    @SerialName("UNAVAILABLE_OFFLINE_NO_LOCAL")
    UNAVAILABLE_OFFLINE_NO_LOCAL("UNAVAILABLE_OFFLINE_NO_LOCAL"),

    @SerialName("REJECTED_INVALID_INPUT")
    REJECTED_INVALID_INPUT("REJECTED_INVALID_INPUT"),
    ;

    companion object {
        fun fromWireValue(value: String): RoutingTarget =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown RoutingTarget: $value")
    }
}

typealias RouteTarget = RoutingTarget

@Serializable
enum class PrivacyMode(val wireValue: String) {
    @SerialName("strict_local")
    STRICT_LOCAL("strict_local"),

    @SerialName("redact_then_cloud")
    REDACT_THEN_CLOUD("redact_then_cloud"),

    @SerialName("allow_cloud")
    ALLOW_CLOUD("allow_cloud"),
    ;

    companion object {
        fun fromWireValue(value: String): PrivacyMode =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown PrivacyMode: $value")
    }
}

@Serializable
enum class PolicyLevel(val wireValue: String) {
    @SerialName("L1_INPUT_VALIDATION")
    L1_INPUT_VALIDATION("L1_INPUT_VALIDATION"),

    @SerialName("L2_PRIVACY_GUARD")
    L2_PRIVACY_GUARD("L2_PRIVACY_GUARD"),

    @SerialName("L3_CONNECTIVITY_GUARD")
    L3_CONNECTIVITY_GUARD("L3_CONNECTIVITY_GUARD"),

    @SerialName("L4_DEVICE_HEALTH_GUARD")
    L4_DEVICE_HEALTH_GUARD("L4_DEVICE_HEALTH_GUARD"),

    @SerialName("L5_CONTEXT_WINDOW_GUARD")
    L5_CONTEXT_WINDOW_GUARD("L5_CONTEXT_WINDOW_GUARD"),

    @SerialName("L6_ML_DECISION")
    L6_ML_DECISION("L6_ML_DECISION"),

    @SerialName("L7_CASCADE_GATE")
    L7_CASCADE_GATE("L7_CASCADE_GATE"),
    ;

    companion object {
        fun fromWireValue(value: String): PolicyLevel =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown PolicyLevel: $value")
    }
}

@Serializable
enum class PiiRiskTier(val wireValue: String) {
    @SerialName("HIGH")
    HIGH("HIGH"),

    @SerialName("MEDIUM")
    MEDIUM("MEDIUM"),
    ;

    companion object {
        fun fromWireValue(value: String): PiiRiskTier =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown PiiRiskTier: $value")
    }
}

@Serializable
enum class PiiCategory(val wireValue: String) {
    @SerialName("EMAIL")
    EMAIL("EMAIL"),

    @SerialName("PHONE")
    PHONE("PHONE"),

    @SerialName("SSN")
    SSN("SSN"),

    @SerialName("CREDIT_CARD")
    CREDIT_CARD("CREDIT_CARD"),

    @SerialName("IBAN")
    IBAN("IBAN"),

    @SerialName("ABA_ROUTING")
    ABA_ROUTING("ABA_ROUTING"),

    @SerialName("API_KEY")
    API_KEY("API_KEY"),

    @SerialName("IP_ADDRESS")
    IP_ADDRESS("IP_ADDRESS"),

    @SerialName("DOB_LABELED")
    DOB_LABELED("DOB_LABELED"),

    @SerialName("ADDRESS_LABELED")
    ADDRESS_LABELED("ADDRESS_LABELED"),
    ;

    companion object {
        private val BY_WIRE: Map<String, PiiCategory> = entries.associateBy { it.wireValue }

        fun fromWireValueOrNull(value: String): PiiCategory? = BY_WIRE[value]

        fun fromWireValue(value: String): PiiCategory =
            BY_WIRE[value] ?: throw IllegalArgumentException("Unknown PiiCategory: $value")
    }
}

@Serializable
enum class ThermalStatus(val wireValue: String, val severity: Int) {
    @SerialName("UNKNOWN")
    UNKNOWN("UNKNOWN", -1),

    @SerialName("NONE")
    NONE("NONE", 0),

    @SerialName("LIGHT")
    LIGHT("LIGHT", 1),

    @SerialName("MODERATE")
    MODERATE("MODERATE", 2),

    @SerialName("SEVERE")
    SEVERE("SEVERE", 3),

    @SerialName("CRITICAL")
    CRITICAL("CRITICAL", 4),

    @SerialName("EMERGENCY")
    EMERGENCY("EMERGENCY", 5),

    @SerialName("SHUTDOWN")
    SHUTDOWN("SHUTDOWN", 6),
    ;

    companion object {
        fun maxStatus(a: ThermalStatus, b: ThermalStatus): ThermalStatus =
            if (a.severity >= b.severity) a else b

        fun fromHeadroom(
            headroom: Double?,
            light: Double = 0.85,
            moderate: Double = 0.95,
            severe: Double = 1.0,
        ): ThermalStatus {
            if (headroom == null || !headroom.isFinite() || headroom <= 0.0) {
                return NONE
            }
            if (headroom >= severe) return SEVERE
            if (headroom >= moderate) return MODERATE
            if (headroom >= light) return LIGHT
            return NONE
        }

        fun fromWireValue(value: String): ThermalStatus =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown ThermalStatus: $value")
    }
}

@Serializable
enum class NetworkTransport(val wireValue: String) {
    @SerialName("NONE")
    NONE("NONE"),

    @SerialName("WIFI")
    WIFI("WIFI"),

    @SerialName("CELLULAR")
    CELLULAR("CELLULAR"),

    @SerialName("ETHERNET")
    ETHERNET("ETHERNET"),

    @SerialName("VPN")
    VPN("VPN"),

    @SerialName("OTHER")
    OTHER("OTHER"),
    ;

    companion object {
        fun fromWireValue(value: String): NetworkTransport =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown NetworkTransport: $value")
    }
}

@Serializable
enum class CascadeAction(val wireValue: String) {
    @SerialName("ACCEPT_LOCAL")
    ACCEPT_LOCAL("ACCEPT_LOCAL"),

    @SerialName("ESCALATE_CLOUD")
    ESCALATE_CLOUD("ESCALATE_CLOUD"),

    @SerialName("KEEP_LOCAL_CLOUD_DISALLOWED")
    KEEP_LOCAL_CLOUD_DISALLOWED("KEEP_LOCAL_CLOUD_DISALLOWED"),
    ;

    companion object {
        fun fromWireValue(value: String): CascadeAction =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown CascadeAction: $value")
    }
}

@Serializable
enum class CascadeSignal(val wireValue: String) {
    @SerialName("REFUSAL_OR_STALENESS_CUE")
    REFUSAL_OR_STALENESS_CUE("REFUSAL_OR_STALENESS_CUE"),

    @SerialName("REPETITION_LOOP")
    REPETITION_LOOP("REPETITION_LOOP"),

    @SerialName("LOW_UNIQUE_TOKEN_RATIO")
    LOW_UNIQUE_TOKEN_RATIO("LOW_UNIQUE_TOKEN_RATIO"),

    @SerialName("EMPTY_RESPONSE")
    EMPTY_RESPONSE("EMPTY_RESPONSE"),

    @SerialName("DEGENERATE_SHORT_OUTPUT")
    DEGENERATE_SHORT_OUTPUT("DEGENERATE_SHORT_OUTPUT"),

    @SerialName("LOW_MEAN_LOGPROB")
    LOW_MEAN_LOGPROB("LOW_MEAN_LOGPROB"),
}

@Serializable
enum class ReasonCode(val wireValue: String) {
    @SerialName("INVALID_EMPTY_PROMPT")
    INVALID_EMPTY_PROMPT("INVALID_EMPTY_PROMPT"),

    @SerialName("PRIVACY_PII_FORCED_LOCAL")
    PRIVACY_PII_FORCED_LOCAL("PRIVACY_PII_FORCED_LOCAL"),

    @SerialName("BLOCKED_PRIVACY_NO_LOCAL")
    BLOCKED_PRIVACY_NO_LOCAL("BLOCKED_PRIVACY_NO_LOCAL"),

    @SerialName("PRIVACY_PII_REDACTED")
    PRIVACY_PII_REDACTED("PRIVACY_PII_REDACTED"),

    @SerialName("PII_SENT_BY_USER_OPT_IN")
    PII_SENT_BY_USER_OPT_IN("PII_SENT_BY_USER_OPT_IN"),

    @SerialName("OFFLINE_FORCED_LOCAL")
    OFFLINE_FORCED_LOCAL("OFFLINE_FORCED_LOCAL"),

    @SerialName("UNAVAILABLE_OFFLINE_NO_LOCAL")
    UNAVAILABLE_OFFLINE_NO_LOCAL("UNAVAILABLE_OFFLINE_NO_LOCAL"),

    @SerialName("STALE_OR_LIMITED_OFFLINE")
    STALE_OR_LIMITED_OFFLINE("STALE_OR_LIMITED_OFFLINE"),

    @SerialName("POOR_NETWORK_LOCAL_BIAS")
    POOR_NETWORK_LOCAL_BIAS("POOR_NETWORK_LOCAL_BIAS"),

    @SerialName("LOCAL_ENGINE_UNAVAILABLE")
    LOCAL_ENGINE_UNAVAILABLE("LOCAL_ENGINE_UNAVAILABLE"),

    @SerialName("LOW_MEMORY_OFFLOAD_CLOUD")
    LOW_MEMORY_OFFLOAD_CLOUD("LOW_MEMORY_OFFLOAD_CLOUD"),

    @SerialName("THERMAL_SEVERE_OFFLOAD_CLOUD")
    THERMAL_SEVERE_OFFLOAD_CLOUD("THERMAL_SEVERE_OFFLOAD_CLOUD"),

    @SerialName("THERMAL_MODERATE_OFFLOAD_CLOUD")
    THERMAL_MODERATE_OFFLOAD_CLOUD("THERMAL_MODERATE_OFFLOAD_CLOUD"),

    @SerialName("LOW_BATTERY_OFFLOAD_CLOUD")
    LOW_BATTERY_OFFLOAD_CLOUD("LOW_BATTERY_OFFLOAD_CLOUD"),

    @SerialName("PROMPT_TOO_LONG_FOR_LOCAL")
    PROMPT_TOO_LONG_FOR_LOCAL("PROMPT_TOO_LONG_FOR_LOCAL"),

    @SerialName("CLOUD_FRESHNESS_NEEDED")
    CLOUD_FRESHNESS_NEEDED("CLOUD_FRESHNESS_NEEDED"),

    @SerialName("CLOUD_COMPLEX_RESEARCH")
    CLOUD_COMPLEX_RESEARCH("CLOUD_COMPLEX_RESEARCH"),

    @SerialName("LOCAL_TRANSFORM")
    LOCAL_TRANSFORM("LOCAL_TRANSFORM"),

    @SerialName("LOCAL_SIMPLE_QA")
    LOCAL_SIMPLE_QA("LOCAL_SIMPLE_QA"),

    @SerialName("BORDERLINE_LOCAL_ATTEMPT_CASCADE")
    BORDERLINE_LOCAL_ATTEMPT_CASCADE("BORDERLINE_LOCAL_ATTEMPT_CASCADE"),

    @SerialName("CASCADED_LOW_LOCAL_CONFIDENCE")
    CASCADED_LOW_LOCAL_CONFIDENCE("CASCADED_LOW_LOCAL_CONFIDENCE"),

    @SerialName("CASCADE_ACCEPTED_LOCAL")
    CASCADE_ACCEPTED_LOCAL("CASCADE_ACCEPTED_LOCAL"),

    @SerialName("CASCADE_BLOCKED_PRIVACY")
    CASCADE_BLOCKED_PRIVACY("CASCADE_BLOCKED_PRIVACY"),

    @SerialName("CASCADE_BLOCKED_OFFLINE")
    CASCADE_BLOCKED_OFFLINE("CASCADE_BLOCKED_OFFLINE"),

    @SerialName("CASCADE_MAX_HOPS_REACHED")
    CASCADE_MAX_HOPS_REACHED("CASCADE_MAX_HOPS_REACHED"),

    @SerialName("USER_DEEPENED")
    USER_DEEPENED("USER_DEEPENED"),
    ;

    companion object {
        fun fromWireValue(value: String): ReasonCode =
            entries.firstOrNull { it.wireValue == value }
                ?: throw IllegalArgumentException("Unknown ReasonCode: $value")
    }
}

// ---------------------------------------------------------------------------
// DeviceContext DTOs (shared/schemas/device_context.schema.json)
// ---------------------------------------------------------------------------

@Serializable
data class BatteryContext(
    @SerialName("level_pct") val levelPct: Int = 80,
    @SerialName("is_charging") val isCharging: Boolean = false,
    @SerialName("temperature_c") val temperatureC: Double? = 30.0,
    @SerialName("power_save_mode") val powerSaveMode: Boolean = false,
)

@Serializable
private data class ThermalContextWireSurrogate(
    val status: ThermalStatus = ThermalStatus.NONE,
    val headroom: Double? = null,
    @SerialName("effective_status") val effectiveStatus: ThermalStatus? = null,
)

object ThermalContextSerializer : KSerializer<ThermalContext> {
    private val delegate = ThermalContextWireSurrogate.serializer()
    override val descriptor: SerialDescriptor = delegate.descriptor

    override fun serialize(encoder: Encoder, value: ThermalContext) {
        val cleanHeadroom = value.cleanHeadroom()
        val surrogate = ThermalContextWireSurrogate(
            status = value.status,
            headroom = cleanHeadroom,
            effectiveStatus = value.resolvedEffectiveStatus(),
        )
        encoder.encodeSerializableValue(delegate, surrogate)
    }

    override fun deserialize(decoder: Decoder): ThermalContext {
        val surrogate = decoder.decodeSerializableValue(delegate)
        return ThermalContext(
            status = surrogate.status,
            headroom = surrogate.headroom,
            effectiveStatus = surrogate.effectiveStatus,
        )
    }
}

@Serializable(with = ThermalContextSerializer::class)
data class ThermalContext(
    val status: ThermalStatus = ThermalStatus.NONE,
    val headroom: Double? = null,
    @SerialName("effective_status") val effectiveStatus: ThermalStatus? = null,
) {
    fun cleanHeadroom(): Double? =
        if (headroom == null || !headroom.isFinite() || headroom <= 0.0) {
            null
        } else {
            minOf(10.0, headroom)
        }

    fun resolvedEffectiveStatus(
        light: Double = 0.85,
        moderate: Double = 0.95,
        severe: Double = 1.0,
    ): ThermalStatus {
        val base = if (effectiveStatus != null) {
            ThermalStatus.maxStatus(status, effectiveStatus)
        } else {
            status
        }
        return if (headroom != null && headroom.isFinite() && headroom > 0.0) {
            val hrStatus = ThermalStatus.fromHeadroom(
                headroom = headroom,
                light = light,
                moderate = moderate,
                severe = severe,
            )
            ThermalStatus.maxStatus(base, hrStatus)
        } else {
            base
        }
    }
}

@Serializable
data class MemoryContext(
    @SerialName("avail_mem_mb") val availMemMb: Int = 4096,
    @SerialName("total_mem_mb") val totalMemMb: Int = 8192,
    @SerialName("low_memory") val lowMemory: Boolean = false,
    @SerialName("process_pss_mb") val processPssMb: Int? = null,
)

@Serializable
data class NetworkContext(
    @SerialName("is_connected") val isConnected: Boolean = true,
    @SerialName("is_validated") val isValidated: Boolean = true,
    @SerialName("is_metered") val isMetered: Boolean = false,
    val transport: NetworkTransport = NetworkTransport.WIFI,
    @SerialName("downstream_kbps") val downstreamKbps: Int? = 50000,
)

@Serializable
data class LocalEngineContext(
    val runtime: String = "litert_lm",
    @SerialName("model_id") val modelId: String? = "gemma3-1b-it-int4",
    val backend: String = "GPU",
    @SerialName("is_loaded") val isLoaded: Boolean = true,
)

@Serializable
data class DeviceContext(
    val platform: String = "android",
    @SerialName("os_api_level") val osApiLevel: Int? = 35,
    @SerialName("device_model") val deviceModel: String = "Pixel 9",
    val battery: BatteryContext = BatteryContext(),
    val thermal: ThermalContext = ThermalContext(),
    val memory: MemoryContext = MemoryContext(),
    val network: NetworkContext = NetworkContext(),
    @SerialName("local_engine") val localEngine: LocalEngineContext = LocalEngineContext(),
) {
    fun toJson(): String = RouterJson.encodeToString(serializer(), this)

    companion object {
        fun defaultHealthy(): DeviceContext = DeviceContext()
    }
}

typealias BatteryState = BatteryContext
typealias ThermalState = ThermalContext
typealias MemoryState = MemoryContext
typealias NetworkState = NetworkContext
typealias LocalEngineState = LocalEngineContext

// ---------------------------------------------------------------------------
// PII, Classifier, Cost, Cascade & RouteDecision DTOs
// ---------------------------------------------------------------------------

@Serializable
data class PiiSpan(
    val category: PiiCategory,
    @SerialName("risk_tier") val riskTier: PiiRiskTier,
    val start: Int,
    val end: Int,
    val placeholder: String,
    @SerialName("rule_id") val ruleId: String,
)

@Serializable
data class PiiScanResult(
    @SerialName("has_pii") val hasPii: Boolean,
    @SerialName("has_high_risk") val hasHighRisk: Boolean,
    @SerialName("has_medium_risk") val hasMediumRisk: Boolean,
    @SerialName("categories_detected") val categoriesDetected: List<PiiCategory>,
    val spans: List<PiiSpan>,
    @SerialName("redacted_prompt") val redactedPrompt: String,
    @Transient val redactionMap: Map<String, String> = emptyMap(),
) {
    override fun toString(): String =
        "PiiScanResult(hasPii=$hasPii, hasHighRisk=$hasHighRisk, hasMediumRisk=$hasMediumRisk, " +
            "categoriesDetected=$categoriesDetected, spans=$spans, redactedPrompt=$redactedPrompt)"

    companion object {
        fun empty(text: String = ""): PiiScanResult = PiiScanResult(
            hasPii = false,
            hasHighRisk = false,
            hasMediumRisk = false,
            categoriesDetected = emptyList(),
            spans = emptyList(),
            redactedPrompt = text,
            redactionMap = emptyMap(),
        )
    }
}

@Serializable
data class FeatureContribution(
    val name: String,
    @SerialName("feature_type") val featureType: String,
    val value: Double,
    @SerialName("cloud_contribution") val cloudContribution: Double,
    val direction: String,
)

@Serializable
data class MlPrediction(
    @SerialName("model_id") val modelId: String,
    @SerialName("class_probabilities") val classProbabilities: Map<String, Double>,
    @SerialName("predicted_class") val predictedClass: IntentClass,
    @SerialName("p_cloud") val pCloud: Double,
    val confidence: Double,
    @SerialName("normalized_entropy") val normalizedEntropy: Double,
    @SerialName("top_features") val topFeatures: List<FeatureContribution>,
    @Transient val logits: DoubleArray = DoubleArray(4),
    @Transient val denseFeatures: DoubleArray = DoubleArray(0),
    @Transient val estimatedTokens: Int = 0,
) {
    val pLocal: Double
        get() = (classProbabilities[IntentClass.LOCAL_TRANSFORM.wireValue] ?: 0.0) +
            (classProbabilities[IntentClass.LOCAL_SIMPLE_QA.wireValue] ?: 0.0)

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is MlPrediction) return false
        return modelId == other.modelId &&
            classProbabilities == other.classProbabilities &&
            predictedClass == other.predictedClass &&
            pCloud == other.pCloud &&
            confidence == other.confidence &&
            normalizedEntropy == other.normalizedEntropy &&
            topFeatures == other.topFeatures &&
            logits.contentEquals(other.logits) &&
            denseFeatures.contentEquals(other.denseFeatures) &&
            estimatedTokens == other.estimatedTokens
    }

    override fun hashCode(): Int {
        var result = modelId.hashCode()
        result = 31 * result + classProbabilities.hashCode()
        result = 31 * result + predictedClass.hashCode()
        result = 31 * result + pCloud.hashCode()
        result = 31 * result + confidence.hashCode()
        result = 31 * result + normalizedEntropy.hashCode()
        result = 31 * result + topFeatures.hashCode()
        result = 31 * result + logits.contentHashCode()
        result = 31 * result + denseFeatures.contentHashCode()
        result = 31 * result + estimatedTokens
        return result
    }

    override fun toString(): String =
        "MlPrediction(modelId=$modelId, classProbabilities=$classProbabilities, " +
            "predictedClass=$predictedClass, pCloud=$pCloud, confidence=$confidence, " +
            "normalizedEntropy=$normalizedEntropy, topFeatures=$topFeatures)"
}

@Serializable
data class CostEstimate(
    @SerialName("local_estimated_cost_usd") val localEstimatedCostUsd: Double,
    @SerialName("cloud_estimated_cost_usd") val cloudEstimatedCostUsd: Double,
    @SerialName("expected_cost_usd") val expectedCostUsd: Double,
    @SerialName("pricing_model_id") val pricingModelId: String,
)

@Serializable
data class CascadeDecision(
    val action: CascadeAction,
    @SerialName("should_escalate") val shouldEscalate: Boolean,
    @SerialName("cascade_score") val cascadeScore: Double,
    val threshold: Double,
    @SerialName("triggered_signals") val triggeredSignals: List<String>,
    @SerialName("reason_code") val reasonCode: ReasonCode,
    @SerialName("hop_count") val hopCount: Int,
    @Transient val explanation: String = "",
)

@Serializable
data class RouteDecision(
    @SerialName("request_id") val requestId: String? = null,
    val target: RoutingTarget,
    @SerialName("primary_reason") val primaryReason: ReasonCode,
    @SerialName("reason_codes") val reasonCodes: List<ReasonCode>,
    val warnings: List<String>,
    val explanation: String,
    @SerialName("policy_level_triggered") val policyLevelTriggered: PolicyLevel,
    @SerialName("privacy_mode") val privacyMode: PrivacyMode,
    @SerialName("cloud_allowed") val cloudAllowed: Boolean,
    @SerialName("outbound_query") val outboundQuery: String?,
    @SerialName("sanitized_query") val sanitizedQuery: String?,
    @SerialName("estimated_input_tokens") val estimatedInputTokens: Int,
    @SerialName("effective_tau_low") val effectiveTauLow: Double,
    @SerialName("effective_tau_high") val effectiveTauHigh: Double,
    @SerialName("effective_binary_tau") val effectiveBinaryTau: Double,
    @SerialName("ml_prediction") val mlPrediction: MlPrediction?,
    @SerialName("top_features") val topFeatures: List<FeatureContribution>,
    @SerialName("pii_scan") val piiScan: PiiScanResult,
    @SerialName("cost_estimate") val costEstimate: CostEstimate,
    @SerialName("router_latency_ms") val routerLatencyMs: Double,
    @SerialName("cascade_result") val cascadeResult: CascadeDecision? = null,
    @Transient internal val localPrompt: String? = null,
) {
    val effectivePromptForLocal: String?
        get() = if (target == RoutingTarget.LOCAL || target == RoutingTarget.LOCAL_THEN_CASCADE) {
            localPrompt
        } else {
            null
        }

    val effectivePromptForCloud: String?
        get() = if (!cloudAllowed) {
            null
        } else if (target == RoutingTarget.CLOUD || target == RoutingTarget.LOCAL_THEN_CASCADE) {
            outboundQuery
        } else {
            null
        }

    fun withCascadeResult(cascade: CascadeDecision): RouteDecision =
        copy(cascadeResult = cascade)

    fun toJson(): String = RouterJson.encodeToString(serializer(), this)

    override fun toString(): String =
        "RouteDecision(requestId=$requestId, target=$target, primaryReason=$primaryReason, " +
            "reasonCodes=$reasonCodes, warnings=$warnings, explanation=$explanation, " +
            "policyLevelTriggered=$policyLevelTriggered, privacyMode=$privacyMode, " +
            "cloudAllowed=$cloudAllowed, outboundQuery=$outboundQuery, sanitizedQuery=$sanitizedQuery, " +
            "estimatedInputTokens=$estimatedInputTokens, effectiveTauLow=$effectiveTauLow, " +
            "effectiveTauHigh=$effectiveTauHigh, effectiveBinaryTau=$effectiveBinaryTau, " +
            "mlPrediction=$mlPrediction, topFeatures=$topFeatures, piiScan=$piiScan, " +
            "costEstimate=$costEstimate, routerLatencyMs=$routerLatencyMs, cascadeResult=$cascadeResult)"
}

// ---------------------------------------------------------------------------
// Loaded Shared Artifact Models (shared/router_model/*.json)
// ---------------------------------------------------------------------------

data class TfidfTermSpec(
    val index: Int,
    val idf: Double,
    val weights: DoubleArray,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is TfidfTermSpec) return false
        return index == other.index && idf == other.idf && weights.contentEquals(other.weights)
    }

    override fun hashCode(): Int {
        var result = index
        result = 31 * result + idf.hashCode()
        result = 31 * result + weights.contentHashCode()
        return result
    }
}

data class DenseFeatureSpec(
    val name: String,
    val mean: Double,
    val std: Double,
    val weights: DoubleArray,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is DenseFeatureSpec) return false
        return name == other.name &&
            mean == other.mean &&
            std == other.std &&
            weights.contentEquals(other.weights)
    }

    override fun hashCode(): Int {
        var result = name.hashCode()
        result = 31 * result + mean.hashCode()
        result = 31 * result + std.hashCode()
        result = 31 * result + weights.contentHashCode()
        return result
    }
}

data class ModelThresholds(
    val tauLow: Double,
    val tauHigh: Double,
    val defaultBinaryTau: Double,
)

data class RouterModelArtifact(
    val schemaVersion: String,
    val modelId: String,
    val architecture: String,
    val trainedAtUtc: String,
    val trainDatasetSha256: String,
    val artifactSha256: String,
    val classes: List<String>,
    val temperature: Double,
    val thresholds: ModelThresholds,
    val textPreprocessing: Map<String, Any?>,
    val cueLists: Map<String, List<String>>,
    val tfidfVocab: Map<String, TfidfTermSpec>,
    val denseFeatures: List<DenseFeatureSpec>,
    val intercepts: DoubleArray,
    val metadata: Map<String, Any?> = emptyMap(),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is RouterModelArtifact) return false
        return schemaVersion == other.schemaVersion &&
            modelId == other.modelId &&
            architecture == other.architecture &&
            trainedAtUtc == other.trainedAtUtc &&
            trainDatasetSha256 == other.trainDatasetSha256 &&
            artifactSha256 == other.artifactSha256 &&
            classes == other.classes &&
            temperature == other.temperature &&
            thresholds == other.thresholds &&
            textPreprocessing == other.textPreprocessing &&
            cueLists == other.cueLists &&
            tfidfVocab == other.tfidfVocab &&
            denseFeatures == other.denseFeatures &&
            intercepts.contentEquals(other.intercepts) &&
            metadata == other.metadata
    }

    override fun hashCode(): Int {
        var result = schemaVersion.hashCode()
        result = 31 * result + modelId.hashCode()
        result = 31 * result + artifactSha256.hashCode()
        result = 31 * result + intercepts.contentHashCode()
        return result
    }
}

data class PiiRuleSpec(
    val id: String,
    val category: PiiCategory,
    val riskTier: PiiRiskTier,
    val priority: Int,
    val pattern: String,
    val ignoreCase: Boolean,
    val matchGroup: Int,
    val validator: String?,
)

data class PiiRulesArtifact(
    val schemaVersion: String,
    val rulesVersion: String,
    val asciiOnly: Boolean,
    val placeholderTemplate: String,
    val overlapPolicy: String,
    val ibanCountryLengths: Map<String, Int>,
    val rules: List<PiiRuleSpec>,
)

data class PolicyThresholds(
    val minFreeRamMb: Int,
    val minFreeRamBeforeLoadMb: Int,
    val lowBatteryPct: Int,
    val lowBatteryPCloud: Double,
    val lowBatteryTokenThreshold: Int,
    val thermalModeratePCloud: Double,
    val thermalSevereMinStatus: ThermalStatus,
    val thermalHeadroomLight: Double,
    val thermalHeadroomModerate: Double,
    val thermalHeadroomSevere: Double,
    val maxLocalInputTokens: Int,
    val charsPerTokenEstimate: Double,
    val poorNetworkMaxKbps: Int,
    val poorNetworkFreshnessOverride: Double,
    val poorNetworkThresholdBoost: Double,
    val maxEffectiveThreshold: Double,
)

data class PrivacyConfig(
    val defaultMode: PrivacyMode,
    val pinOnHighRiskOnly: Boolean,
)

data class CascadeWeights(
    val refusalStalenessCue: Double,
    val repetitionOrLowDiversity: Double,
    val degenerateShortOutput: Double,
    val lowMeanLogprob: Double,
)

data class CascadeConfig(
    val enabledByDefault: Boolean,
    val maxCascadeHops: Int,
    val escalateThreshold: Double,
    val weights: CascadeWeights,
    val repetitionNgramSize: Int,
    val repetitionMinRepeats: Int,
    val lowDiversityMinTokens: Int,
    val lowDiversityMaxUniqueRatio: Double,
    val minNonClassificationChars: Int,
    val minMeanTokenLogprob: Double,
    val classificationPromptPrefixes: List<String>,
    val refusalStalenessPatterns: List<String>,
    val classificationPromptPhrases: List<String> = emptyList(),
)

data class PolicyDefaultsArtifact(
    val schemaVersion: String,
    val policyId: String,
    val thresholds: PolicyThresholds,
    val privacy: PrivacyConfig,
    val cascade: CascadeConfig,
    val utilityPolicy: UtilityPolicyConfig = UtilityPolicyConfig(),
    val streamingCascade: StreamingCascadeConfig = StreamingCascadeConfig(),
)

data class LlmModelPricing(
    val modelId: String,
    val provider: String,
    val deployment: String,
    val inputPer1mUsd: Double,
    val outputPer1mUsd: Double,
    val contextWindowTokens: Int,
    val notes: String,
)

data class SearchProviderPricing(
    val providerId: String,
    val costPerQueryUsd: Double,
    val requiresApiKey: Boolean,
    val notes: String,
)

data class PreflightAssumptions(
    val assumedCloudSearchQueries: Int,
    val assumedCloudOutputTokens: Int,
    val assumedCloudContextOverheadTokens: Int,
)

data class FallbackCloudRates(
    val inputPer1mUsd: Double,
    val outputPer1mUsd: Double,
)

data class PricingArtifact(
    val schemaVersion: String,
    val pricingVersion: String,
    val currency: String,
    val defaultCloudModel: String,
    val defaultSearchProvider: String,
    val preflightAssumptions: PreflightAssumptions,
    val fallbackCloudRates: FallbackCloudRates,
    val llmModels: Map<String, LlmModelPricing>,
    val searchProviders: Map<String, SearchProviderPricing>,
)
