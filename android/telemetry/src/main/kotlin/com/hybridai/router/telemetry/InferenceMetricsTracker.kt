package com.hybridai.router.telemetry

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
data class InferenceMetrics(
    @SerialName("router_latency_ms") val routerLatencyMs: Double,
    @SerialName("ttft_ms") val ttftMs: Double?,
    @SerialName("total_latency_ms") val totalLatencyMs: Double,
    @SerialName("tokens_generated") val tokensGenerated: Int,
    @SerialName("decode_tokens_per_sec") val decodeTokensPerSec: Double?,
    @SerialName("memory_pss_before_mb") val memoryPssBeforeMb: Int?,
    @SerialName("memory_pss_after_mb") val memoryPssAfterMb: Int?,
    @SerialName("memory_pss_delta_mb") val memoryPssDeltaMb: Int?,
)

/**
 * Tracks monotonic per-turn router latency, time-to-first-token (TTFT), total latency,
 * post-prefill decode throughput (`tok/s`), and process PSS delta.
 *
 * Strictly uses [MonotonicClock.elapsedRealtimeNanos] (never wall-clock subtraction).
 */
class InferenceMetricsTracker(
    private val clock: MonotonicClock = SystemMonotonicClock,
    private val processPssMbReader: () -> Int? = { null },
) {
    fun startTurn(): TurnMetricsHandle = TurnMetricsHandle(
        clock = clock,
        processPssMbReader = processPssMbReader,
        turnStartNanos = clock.elapsedRealtimeNanos(),
        pssBeforeMb = runCatching { processPssMbReader() }.getOrNull(),
    )
}

class TurnMetricsHandle internal constructor(
    private val clock: MonotonicClock,
    private val processPssMbReader: () -> Int?,
    private val turnStartNanos: Long,
    private val pssBeforeMb: Int?,
) {
    private var routerLatencyMs: Double = 0.0
    private var inferenceStartNanos: Long = turnStartNanos
    private var firstTokenNanos: Long? = null
    private var tokensGenerated: Int = 0

    @Synchronized
    fun markRoutingComplete(): Double {
        val now = clock.elapsedRealtimeNanos()
        routerLatencyMs = ((now - turnStartNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
        return routerLatencyMs
    }

    @Synchronized
    fun recordRouterLatencyMs(routerLatencyMs: Double) {
        if (routerLatencyMs.isFinite() && routerLatencyMs >= 0.0) {
            this.routerLatencyMs = routerLatencyMs
        }
    }

    @Synchronized
    fun markInferenceStart() {
        inferenceStartNanos = clock.elapsedRealtimeNanos()
    }

    @Synchronized
    fun onToken(count: Int = 1) {
        if (count <= 0) return
        if (firstTokenNanos == null) {
            firstTokenNanos = clock.elapsedRealtimeNanos()
        }
        tokensGenerated = if (tokensGenerated > Int.MAX_VALUE - count) {
            Int.MAX_VALUE
        } else {
            tokensGenerated + count
        }
    }

    @Synchronized
    fun finish(): InferenceMetrics {
        val endNanos = clock.elapsedRealtimeNanos()
        val totalLatencyMs = ((endNanos - turnStartNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
        val firstNs = firstTokenNanos
        val ttftMs: Double? = if (firstNs != null && tokensGenerated > 0) {
            ((firstNs - inferenceStartNanos) / NANOS_PER_MS).coerceAtLeast(0.0)
        } else {
            null
        }

        val decodeTokensPerSec: Double? = when {
            tokensGenerated > 1 && firstNs != null && endNanos > firstNs -> {
                val decodeSec = (endNanos - firstNs) / NANOS_PER_SEC
                val tps = (tokensGenerated - 1).toDouble() / decodeSec
                tps.takeIf { it.isFinite() && it >= 0.0 }
            }
            tokensGenerated >= 1 && endNanos > inferenceStartNanos -> {
                val totalInfSec = (endNanos - inferenceStartNanos) / NANOS_PER_SEC
                val tps = tokensGenerated.toDouble() / totalInfSec
                tps.takeIf { it.isFinite() && it >= 0.0 }
            }
            else -> null
        }

        val pssAfterMb = runCatching { processPssMbReader() }.getOrNull()
        val pssDeltaMb = if (pssBeforeMb != null && pssAfterMb != null) {
            (pssAfterMb.toLong() - pssBeforeMb.toLong())
                .coerceIn(Int.MIN_VALUE.toLong(), Int.MAX_VALUE.toLong())
                .toInt()
        } else {
            null
        }

        return InferenceMetrics(
            routerLatencyMs = routerLatencyMs,
            ttftMs = ttftMs,
            totalLatencyMs = totalLatencyMs,
            tokensGenerated = tokensGenerated,
            decodeTokensPerSec = decodeTokensPerSec,
            memoryPssBeforeMb = pssBeforeMb,
            memoryPssAfterMb = pssAfterMb,
            memoryPssDeltaMb = pssDeltaMb,
        )
    }

    companion object {
        private const val NANOS_PER_MS: Double = 1_000_000.0
        private const val NANOS_PER_SEC: Double = 1_000_000_000.0
    }
}
