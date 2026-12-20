package com.hybridai.router.telemetry

import android.content.Context
import com.hybridai.router.core.DeviceContext
import com.hybridai.router.core.RouteDecision
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * Privacy-preserving JSONL telemetry record emitted on-device and ingested by M5's
 * `evals/src/router_evals/benchmark/android_import.py`.
 *
 * Security invariant: Contains ZERO raw prompt text, model response text, or redaction maps —
 * only `prompt_sha256`, `prompt_char_length`, and non-sensitive category names.
 */
@Serializable
data class TelemetrySessionRecord(
    @SerialName("schema_version") val schemaVersion: String = SCHEMA_VERSION,
    @SerialName("provenance") val provenance: String = PROVENANCE_LIVE_MEASURED,
    @SerialName("session_id") val sessionId: String,
    @SerialName("turn_id") val turnId: String,
    @SerialName("timestamp_utc") val timestampUtc: String,
    @SerialName("prompt_sha256") val promptSha256: String,
    @SerialName("prompt_char_length") val promptCharLength: Int,
    @SerialName("estimated_input_tokens") val estimatedInputTokens: Int,
    @SerialName("privacy_mode") val privacyMode: String,
    @SerialName("pii_detected") val piiDetected: Boolean,
    @SerialName("pii_categories") val piiCategories: List<String>,
    @SerialName("route_target") val routeTarget: String,
    @SerialName("execution_path") val executionPath: String,
    @SerialName("primary_reason") val primaryReason: String,
    @SerialName("reason_codes") val reasonCodes: List<String>,
    @SerialName("policy_level_triggered") val policyLevelTriggered: String,
    @SerialName("p_cloud") val pCloud: Double?,
    @SerialName("predicted_class") val predictedClass: String?,
    @SerialName("cascade_triggered") val cascadeTriggered: Boolean = false,
    @SerialName("user_deepened") val userDeepened: Boolean = false,
    @SerialName("model_id") val modelId: String?,
    @SerialName("backend") val backend: String?,
    @SerialName("router_latency_ms") val routerLatencyMs: Double,
    @SerialName("ttft_ms") val ttftMs: Double?,
    @SerialName("total_latency_ms") val totalLatencyMs: Double,
    @SerialName("local_attempt_ms") val localAttemptMs: Double? = null,
    @SerialName("cloud_latency_ms") val cloudLatencyMs: Double? = null,
    @SerialName("tokens_generated") val tokensGenerated: Int,
    @SerialName("decode_tokens_per_sec") val decodeTokensPerSec: Double?,
    @SerialName("memory_pss_before_mb") val memoryPssBeforeMb: Int? = null,
    @SerialName("memory_pss_after_mb") val memoryPssAfterMb: Int? = null,
    @SerialName("memory_pss_delta_mb") val memoryPssDeltaMb: Int? = null,
    @SerialName("estimated_cost_usd") val estimatedCostUsd: Double,
    @SerialName("actual_cost_usd") val actualCostUsd: Double? = null,
    @SerialName("device_context") val deviceContext: DeviceContext,
    @SerialName("routing_strategy") val routingStrategy: String? = null,
    @SerialName("calibrated_uncertainty") val calibratedUncertainty: Double? = null,
) {
    companion object {
        const val SCHEMA_VERSION: String = "1.0.0"
        const val PROVENANCE_LIVE_MEASURED: String = "[LIVE_MEASURED]"

        private val UTC_FORMATTER: ThreadLocal<SimpleDateFormat> = object : ThreadLocal<SimpleDateFormat>() {
            override fun initialValue(): SimpleDateFormat =
                SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", Locale.US).apply {
                    timeZone = TimeZone.getTimeZone("UTC")
                }
        }

        fun formatUtcIso8601(date: Date = Date()): String =
            UTC_FORMATTER.get()!!.format(date)

        fun sha256Hex(input: String): String {
            val digest = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
            val digits = "0123456789abcdef"
            val chars = CharArray(digest.size * 2)
            for (i in digest.indices) {
                val b = digest[i].toInt() and 0xFF
                chars[i * 2] = digits[b ushr 4]
                chars[i * 2 + 1] = digits[b and 0x0F]
            }
            return String(chars)
        }

        fun fromDecision(
            sessionId: String,
            turnId: String,
            promptForHash: String,
            decision: RouteDecision,
            deviceContext: DeviceContext,
            metrics: InferenceMetrics,
            executionPath: String,
            modelId: String?,
            backend: String?,
            cascadeTriggered: Boolean = false,
            userDeepened: Boolean = false,
            localAttemptMs: Double? = null,
            cloudLatencyMs: Double? = null,
            actualCostUsd: Double? = null,
            timestampUtc: String = formatUtcIso8601(),
            routingStrategy: String? = null,
        ): TelemetrySessionRecord = TelemetrySessionRecord(
            schemaVersion = SCHEMA_VERSION,
            provenance = PROVENANCE_LIVE_MEASURED,
            sessionId = sessionId,
            turnId = turnId,
            timestampUtc = timestampUtc,
            promptSha256 = sha256Hex(promptForHash),
            promptCharLength = promptForHash.codePointCount(0, promptForHash.length),
            estimatedInputTokens = decision.estimatedInputTokens,
            privacyMode = decision.privacyMode.wireValue,
            piiDetected = decision.piiScan.hasPii,
            piiCategories = decision.piiScan.categoriesDetected.map { it.wireValue },
            routeTarget = decision.target.wireValue,
            executionPath = executionPath,
            primaryReason = decision.primaryReason.wireValue,
            reasonCodes = decision.reasonCodes.map { it.wireValue },
            policyLevelTriggered = decision.policyLevelTriggered.wireValue,
            pCloud = decision.mlPrediction?.pCloud,
            predictedClass = decision.mlPrediction?.predictedClass?.wireValue,
            cascadeTriggered = cascadeTriggered,
            userDeepened = userDeepened,
            modelId = modelId,
            backend = backend,
            routerLatencyMs = metrics.routerLatencyMs,
            ttftMs = metrics.ttftMs,
            totalLatencyMs = metrics.totalLatencyMs,
            localAttemptMs = localAttemptMs,
            cloudLatencyMs = cloudLatencyMs,
            tokensGenerated = metrics.tokensGenerated,
            decodeTokensPerSec = metrics.decodeTokensPerSec,
            memoryPssBeforeMb = metrics.memoryPssBeforeMb,
            memoryPssAfterMb = metrics.memoryPssAfterMb,
            memoryPssDeltaMb = metrics.memoryPssDeltaMb,
            estimatedCostUsd = decision.costEstimate.expectedCostUsd,
            actualCostUsd = actualCostUsd,
            deviceContext = deviceContext,
            routingStrategy = routingStrategy,
        )
    }
}

/**
 * Thread-safe, PII-safe JSONL session telemetry writer & atomic exporter (`filesDir/telemetry/`).
 */
class TelemetryExporter(
    private val telemetryDir: File,
    private val json: Json = defaultJson(),
) {
    constructor(context: Context) : this(File(context.filesDir, "telemetry"))

    private val lock = ReentrantLock()

    fun sessionFile(sessionId: String): File {
        val safeId = sanitizeSessionId(sessionId)
        if (!telemetryDir.exists()) {
            telemetryDir.mkdirs()
        }
        val file = File(telemetryDir, "session_$safeId.jsonl")
        val canonicalDir = telemetryDir.canonicalFile
        val canonicalParent = file.canonicalFile.parentFile
        if (canonicalParent != canonicalDir) {
            throw SecurityException("Resolved telemetry file escaped telemetryDir: ${file.path}")
        }
        return file
    }

    fun append(record: TelemetrySessionRecord): File = lock.withLock {
        val file = sessionFile(record.sessionId)
        val line = json.encodeToString(TelemetrySessionRecord.serializer(), record)
        if (line.contains('\n') || line.contains('\r')) {
            throw IllegalStateException("Serialized JSONL record must not contain raw newlines.")
        }
        FileOutputStream(file, true).use { fos ->
            fos.write((line + "\n").toByteArray(Charsets.UTF_8))
            fos.flush()
            runCatching { fos.fd.sync() }
        }
        file
    }

    fun readSession(sessionId: String): List<TelemetrySessionRecord> = lock.withLock {
        val file = sessionFile(sessionId)
        if (!file.isFile) return emptyList()
        file.readLines(Charsets.UTF_8)
            .filter { it.isNotBlank() }
            .map { line -> json.decodeFromString(TelemetrySessionRecord.serializer(), line) }
    }

    fun exportSession(sessionId: String, destinationFile: File): File = lock.withLock {
        val source = sessionFile(sessionId)
        if (!source.isFile) {
            throw IOException("Telemetry session file does not exist: ${source.path}")
        }
        val destParent = destinationFile.absoluteFile.parentFile
        if (destParent != null && !destParent.exists()) {
            destParent.mkdirs()
        }
        val tmpFile = File(
            destParent ?: telemetryDir,
            ".${destinationFile.name}.${System.nanoTime()}.tmp",
        )
        try {
            val validLines = source.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
            // Validate every line deserializes cleanly before atomic promotion
            for (line in validLines) {
                json.decodeFromString(TelemetrySessionRecord.serializer(), line)
            }
            FileOutputStream(tmpFile, false).use { fos ->
                for (line in validLines) {
                    fos.write((line + "\n").toByteArray(Charsets.UTF_8))
                }
                fos.flush()
                runCatching { fos.fd.sync() }
            }
            if (!tmpFile.renameTo(destinationFile)) {
                if (destinationFile.exists() && !destinationFile.delete()) {
                    throw IOException("Could not replace existing destination file: ${destinationFile.path}")
                }
                if (!tmpFile.renameTo(destinationFile)) {
                    throw IOException("Atomic rename failed: ${tmpFile.path} -> ${destinationFile.path}")
                }
            }
            destinationFile
        } catch (exc: Throwable) {
            tmpFile.delete()
            throw exc
        }
    }

    fun listSessionFiles(): List<File> = lock.withLock {
        if (!telemetryDir.isDirectory) return emptyList()
        telemetryDir.listFiles { f -> f.isFile && f.name.startsWith("session_") && f.name.endsWith(".jsonl") }
            ?.sortedBy { it.name }
            ?: emptyList()
    }

    fun clearSession(sessionId: String): Boolean = lock.withLock {
        val file = sessionFile(sessionId)
        if (file.exists()) file.delete() else false
    }

    companion object {
        @OptIn(ExperimentalSerializationApi::class)
        fun defaultJson(): Json = Json {
            encodeDefaults = true
            explicitNulls = true
            prettyPrint = false
            ignoreUnknownKeys = false
        }

        private val SESSION_ID_UNSAFE_REGEX: Regex = Regex("[^A-Za-z0-9_-]")
        private val SESSION_ID_ALNUM_REGEX: Regex = Regex("[A-Za-z0-9]")

        fun sanitizeSessionId(rawSessionId: String): String {
            val cleaned = rawSessionId
                .replace(SESSION_ID_UNSAFE_REGEX, "_")
                .trim('_', '-')
            if (cleaned.isEmpty() || !SESSION_ID_ALNUM_REGEX.containsMatchIn(cleaned)) {
                throw IllegalArgumentException("Session ID must contain at least one alphanumeric character.")
            }
            return cleaned.take(96)
        }
    }
}
