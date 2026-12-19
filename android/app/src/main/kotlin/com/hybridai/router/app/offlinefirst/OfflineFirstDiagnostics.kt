package com.hybridai.router.app.offlinefirst

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone

/**
 * Privacy-safe, numeric-only diagnostic event for Offline-First mobile troubleshooting.
 *
 * Never stores raw user prompts, draft prose, retrieved snippets, or PII – only hardware state,
 * GPU/CPU backend selection, timings, token counts, and sanitized error summaries.
 */
@Serializable
data class OfflineFirstDiagnosticEvent(
    @SerialName("schema_version") val schemaVersion: String = "1.0",
    @SerialName("timestamp_utc") val timestampUtc: String = currentUtcIsoTimestamp(),
    @SerialName("event_type") val eventType: String,
    @SerialName("device_model") val deviceModel: String = "",
    @SerialName("android_sdk") val androidSdk: Int = 0,
    @SerialName("model_id") val modelId: String? = null,
    @SerialName("runtime_id") val runtimeId: String? = null,
    @SerialName("requested_backend") val requestedBackend: String? = null,
    @SerialName("active_backend") val activeBackend: String? = null,
    @SerialName("fell_back_from_gpu") val fellBackFromGpu: Boolean? = null,
    @SerialName("fallback_reason") val fallbackReason: String? = null,
    @SerialName("load_ms") val loadMs: Double? = null,
    @SerialName("ttft_ms") val ttftMs: Double? = null,
    @SerialName("total_ms") val totalMs: Double? = null,
    @SerialName("tokens") val tokens: Int? = null,
    @SerialName("tok_per_sec") val tokPerSec: Double? = null,
    @SerialName("check_count") val checkCount: Int? = null,
    @SerialName("blocked_check_count") val blockedCheckCount: Int? = null,
    @SerialName("reconcile_status") val reconcileStatus: String? = null,
    @SerialName("calibrated_uncertainty") val calibratedUncertainty: Double? = null,
    @SerialName("avail_mem_mb") val availMemMb: Int? = null,
    @SerialName("thermal_status") val thermalStatus: String? = null,
    @SerialName("battery_pct") val batteryPct: Int? = null,
    @SerialName("is_online") val isOnline: Boolean? = null,
    @SerialName("error_message") val errorMessage: String? = null,
) {
    companion object {
        fun currentUtcIsoTimestamp(nowMs: Long = System.currentTimeMillis()): String {
            val sdf = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.ROOT)
            sdf.timeZone = TimeZone.getTimeZone("UTC")
            return sdf.format(Date(nowMs))
        }
    }
}

data class DiagnosticsUploadReceipt(
    val remoteId: String,
    val remoteUrl: String,
    val uploadedLines: Int,
)

/**
 * Clean transport seam for uploading anonymized JSONL diagnostics.
 * Defaults to [GitHubGistDiagnosticsUploader] and can be swapped to a dedicated HTTPS ingest
 * collector (for example Cloudflare Workers or FastAPI) without modifying callers.
 */
interface DiagnosticsUploader {
    suspend fun uploadJsonl(
        jsonlContent: String,
        existingRemoteId: String?,
    ): Result<DiagnosticsUploadReceipt>
}

class OfflineFirstDiagnosticsStore(
    private val file: File,
    private val maxEvents: Int = 200,
) {
    private val lock = Any()
    @OptIn(ExperimentalSerializationApi::class)
    private val json = Json {
        encodeDefaults = true
        explicitNulls = false
    }

    fun record(event: OfflineFirstDiagnosticEvent): Int = synchronized(lock) {
        val parent = file.parentFile
        if (parent != null && !parent.exists()) {
            parent.mkdirs()
        }
        val line = json.encodeToString(event)
        val existing = if (file.isFile) {
            file.readLines(Charsets.UTF_8).filter { it.isNotBlank() }.toMutableList()
        } else {
            mutableListOf()
        }
        existing.add(line)
        val trimmed = if (existing.size > maxEvents) {
            existing.takeLast(maxEvents)
        } else {
            existing
        }
        file.writeText(trimmed.joinToString("\n") + "\n", Charsets.UTF_8)
        trimmed.size
    }

    fun readJsonl(): String = synchronized(lock) {
        if (!file.isFile) return ""
        file.readText(Charsets.UTF_8).trim()
    }

    fun count(): Int = synchronized(lock) {
        if (!file.isFile) return 0
        file.readLines(Charsets.UTF_8).count { it.isNotBlank() }
    }

    fun clear() = synchronized(lock) {
        if (file.exists()) file.delete()
    }
}

/**
 * Uploads anonymized JSONL diagnostics to a private GitHub Gist (`public: false`) using a
 * user-supplied `gist`-scoped personal access token stored locally on-device.
 */
class GitHubGistDiagnosticsUploader(
    private val okHttpClient: OkHttpClient,
    private val tokenProvider: () -> String?,
    private val apiBaseUrl: String = "https://api.github.com",
    private val fileName: String = DEFAULT_GIST_FILENAME,
) : DiagnosticsUploader {

    private val json = Json { ignoreUnknownKeys = true }

    override suspend fun uploadJsonl(
        jsonlContent: String,
        existingRemoteId: String?,
    ): Result<DiagnosticsUploadReceipt> = runCatching {
        val token = tokenProvider()?.trim().orEmpty()
        if (token.isEmpty()) {
            throw IllegalStateException("Enter a GitHub token with 'gist' scope in Settings first.")
        }
        val trimmedContent = jsonlContent.trim()
        if (trimmedContent.isEmpty()) {
            throw IllegalStateException("No diagnostic events recorded yet.")
        }
        val lineCount = trimmedContent.lines().count { it.isNotBlank() }
        val base = apiBaseUrl.trimEnd('/')

        val existingId = existingRemoteId?.trim()?.takeIf { it.isNotEmpty() }
        if (existingId != null) {
            val patchResult = sendGistRequest(
                method = "PATCH",
                url = "$base/gists/$existingId",
                token = token,
                content = trimmedContent,
                includePublicFlag = false,
                lineCount = lineCount,
            )
            if (patchResult.isSuccess) {
                return@runCatching patchResult.getOrThrow()
            }
            val err = patchResult.exceptionOrNull()
            // Recreate cleanly if the previous private gist was deleted (HTTP 404).
            if (err !is GistNotFoundException) {
                throw err ?: IOException("Failed to update diagnostics Gist.")
            }
        }

        sendGistRequest(
            method = "POST",
            url = "$base/gists",
            token = token,
            content = trimmedContent,
            includePublicFlag = true,
            lineCount = lineCount,
        ).getOrThrow()
    }

    private fun sendGistRequest(
        method: String,
        url: String,
        token: String,
        content: String,
        includePublicFlag: Boolean,
        lineCount: Int,
    ): Result<DiagnosticsUploadReceipt> = runCatching {
        val payload = buildJsonObject {
            put("description", JsonPrimitive("Offline-First Android diagnostics (numeric telemetry only, no PII)"))
            if (includePublicFlag) {
                put("public", JsonPrimitive(false))
            }
            put(
                "files",
                buildJsonObject {
                    put(
                        fileName,
                        buildJsonObject {
                            put("content", JsonPrimitive(content))
                        },
                    )
                },
            )
        }.toString()

        val body = payload.toRequestBody(JSON_MEDIA_TYPE)
        val reqBuilder = Request.Builder()
            .url(url)
            .header("Authorization", "Bearer $token")
            .header("Accept", "application/vnd.github+json")
            .header("X-GitHub-Api-Version", "2022-11-28")
        if (method == "PATCH") reqBuilder.patch(body) else reqBuilder.post(body)

        okHttpClient.newCall(reqBuilder.build()).execute().use { resp ->
            val raw = resp.body?.string().orEmpty()
            if (resp.code == 404) {
                throw GistNotFoundException("Gist not found (HTTP 404)")
            }
            if (!resp.isSuccessful) {
                throw IOException("GitHub Gist upload failed (HTTP ${resp.code}): ${raw.take(180)}")
            }
            val obj = json.parseToJsonElement(raw) as? JsonObject
                ?: throw IOException("Unexpected GitHub Gist API response.")
            val id = obj["id"]?.jsonPrimitive?.content.orEmpty()
            val htmlUrl = obj["html_url"]?.jsonPrimitive?.content.orEmpty()
            if (id.isBlank()) {
                throw IOException("GitHub Gist API response missing id.")
            }
            DiagnosticsUploadReceipt(
                remoteId = id,
                remoteUrl = htmlUrl,
                uploadedLines = lineCount,
            )
        }
    }

    private class GistNotFoundException(message: String) : IOException(message)

    companion object {
        const val DEFAULT_GIST_FILENAME: String = "offline_first_phone_diagnostics.jsonl"
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
    }
}
