package com.hybridai.router.offlinefirst

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlin.math.exp
import kotlin.math.ln

/**
 * Pure-Kotlin (< 1 ms) L2-regularized logistic calibrator matching
 * `offline-first-llm/src/offline_first_llm/calibration.py` bit-for-bit.
 */
@Serializable
data class CalibratorWeightsConfig(
    @SerialName("schema_version") val schemaVersion: String = "1.0",
    @SerialName("feature_names") val featureNames: List<String>,
    val means: List<Double>,
    val stds: List<Double>,
    val weights: List<Double>,
    val bias: Double,
    @SerialName("l2_reg") val l2Reg: Double = 1.0,
    @SerialName("background_verify_threshold") val backgroundVerifyThreshold: Double = 0.25,
    @SerialName("defer_threshold") val deferThreshold: Double = 0.65,
    @SerialName("fallback_no_entropy") val fallbackNoEntropy: CalibratorWeightsConfig? = null,
)

data class CalibrationDecision(
    val rawProbability: Double,
    val calibratedProbability: Double,
    val action: String,
    val latencyMs: Double,
)

class OfflineUncertaintyCalibrator(
    val config: CalibratorWeightsConfig,
) {
    private val safeStds: DoubleArray = DoubleArray(config.stds.size) { i ->
        val s = config.stds[i]
        if (s > 1e-8) s else 1.0
    }

    private val usesEntropyFeatures: Boolean =
        config.featureNames.any { it in ENTROPY_FEATURE_NAMES }

    private val fallbackCalibrator: OfflineUncertaintyCalibrator? =
        config.fallbackNoEntropy?.let { OfflineUncertaintyCalibrator(it) }

    init {
        val n = config.featureNames.size
        require(config.means.size == n && config.stds.size == n && config.weights.size == n) {
            "Calibrator arrays must have identical lengths."
        }
    }

    fun predictProbaFromFeatures(featureMap: Map<String, Double>): Double {
        val missingEntropy = usesEntropyFeatures && (featureMap["has_entropy"] ?: 0.0) < 0.5
        if (missingEntropy && fallbackCalibrator != null) {
            return fallbackCalibrator.predictProbaFromFeatures(featureMap)
        }
        var z = config.bias
        for (i in config.featureNames.indices) {
            val name = config.featureNames[i]
            if (missingEntropy && name in ENTROPY_FEATURE_NAMES) {
                continue
            }
            val v = featureMap[name] ?: 0.0
            z += config.weights[i] * ((v - config.means[i]) / safeStds[i])
        }
        return clipProb(sigmoid(z), eps = 1e-4)
    }

    fun predictProba(
        draft: OfflineDraftResponse,
        userPrompt: String = "",
        maxEntropy: Double? = null,
        prefix8Entropy: Double? = null,
    ): Double {
        val feats = extractFeatures(
            draft = draft,
            userPrompt = userPrompt,
            maxEntropy = maxEntropy,
            prefix8Entropy = prefix8Entropy,
        )
        return predictProbaFromFeatures(feats)
    }

    fun scoreDraft(
        draft: OfflineDraftResponse,
        userPrompt: String = "",
        maxEntropy: Double? = null,
        prefix8Entropy: Double? = null,
    ): CalibrationDecision {
        val startNanos = System.nanoTime()
        val pCal = predictProba(
            draft = draft,
            userPrompt = userPrompt,
            maxEntropy = maxEntropy,
            prefix8Entropy = prefix8Entropy,
        )
        val latencyMs = (System.nanoTime() - startNanos) / 1_000_000.0
        val action = when {
            pCal >= config.deferThreshold -> "defer_to_checks"
            pCal >= config.backgroundVerifyThreshold -> "background_verify"
            else -> "accept_offline"
        }
        return CalibrationDecision(
            rawProbability = draft.offlineUncertainty,
            calibratedProbability = pCal,
            action = action,
            latencyMs = latencyMs,
        )
    }

    companion object {
        private val json = Json { ignoreUnknownKeys = true }

        private val ENTROPY_FEATURE_NAMES: Set<String> = setOf(
            "max_token_entropy",
            "prefix8_entropy",
            "has_entropy",
        )

        private val FRESHNESS_CUE_RE = Regex(
            """\b(?:today|tonight|now|right now|current|currently|latest|newest|live|""" +
                """this week|this month|yesterday|tomorrow|forecast|weather|price|stock|""" +
                """exchange rate|interest rate|status|outage|release|version|hours|open now|""" +
                """schedule|departing|flight|train|score|standings)\b""",
            RegexOption.IGNORE_CASE,
        )

        fun fromJsonText(jsonText: String): OfflineUncertaintyCalibrator {
            val cfg = json.decodeFromString(CalibratorWeightsConfig.serializer(), jsonText)
            return OfflineUncertaintyCalibrator(cfg)
        }

        private fun clipProb(p: Double, eps: Double = 1e-3): Double =
            p.coerceIn(eps, 1.0 - eps)

        private fun sigmoid(z: Double): Double =
            if (z >= 0.0) {
                val ez = exp(-minOf(z, 60.0))
                1.0 / (1.0 + ez)
            } else {
                val ez = exp(maxOf(z, -60.0))
                ez / (1.0 + ez)
            }

        private fun logit(p: Double): Double {
            val pc = clipProb(p, eps = 1e-3)
            return ln(pc / (1.0 - pc))
        }

        fun extractFeatures(
            draft: OfflineDraftResponse,
            userPrompt: String = "",
            maxEntropy: Double? = null,
            prefix8Entropy: Double? = null,
        ): Map<String, Double> {
            val checks = draft.pendingChecks
            val hasChecks = if (checks.isNotEmpty()) 1.0 else 0.0
            val numChecksNorm = minOf(checks.size, 3) / 3.0
            val maxCheckUnc = checks.maxOfOrNull { it.modelUncertainty } ?: 0.0
            val hasPremiseCrit = if (checks.any { it.invalidationScope == "premise_critical" }) 1.0 else 0.0
            val hasEnt = if (maxEntropy != null || prefix8Entropy != null) 1.0 else 0.0
            val freshnessCue = if (userPrompt.isNotBlank() && FRESHNESS_CUE_RE.containsMatchIn(userPrompt)) 1.0 else 0.0

            return mapOf(
                "offline_uncertainty" to draft.offlineUncertainty,
                "offline_uncertainty_logit" to logit(draft.offlineUncertainty),
                "has_pending_checks" to hasChecks,
                "num_pending_checks_norm" to numChecksNorm,
                "max_check_uncertainty" to maxCheckUnc,
                "has_premise_critical" to hasPremiseCrit,
                "grounding_deferred" to if (draft.answerGrounding == "deferred_to_checks") 1.0 else 0.0,
                "grounding_mixed" to if (draft.answerGrounding == "mixed_memory_and_checks") 1.0 else 0.0,
                "grounding_memory" to if (draft.answerGrounding == "unverified_memory") 1.0 else 0.0,
                "max_token_entropy" to (maxEntropy ?: 0.0),
                "prefix8_entropy" to (prefix8Entropy ?: 0.0),
                "has_entropy" to hasEnt,
                "prompt_freshness_cue" to freshnessCue,
            )
        }
    }
}
