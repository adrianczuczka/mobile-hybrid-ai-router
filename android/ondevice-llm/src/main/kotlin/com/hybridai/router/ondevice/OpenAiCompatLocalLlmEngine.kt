package com.hybridai.router.ondevice

import kotlin.math.exp
import kotlin.math.ln
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.Call
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.IOException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * [LocalLlmEngine] implementation backed by an OpenAI-compatible `llama-server` endpoint
 * (for example `http://127.0.0.1:8080/v1` over `adb reverse tcp:8080 tcp:8080` or LAN).
 *
 * Supports native GBNF JSON Schema constrained decoding (`response_format.type = "json_schema"`),
 * Qwen3 thinking-mode suppression (`chat_template_kwargs.enable_thinking = false`), and logprobs.
 */
class OpenAiCompatLocalLlmEngine(
    private val okHttpClient: OkHttpClient = defaultClient(),
    private val clockNanos: () -> Long = System::nanoTime,
) : LocalLlmEngine {

    override val runtimeId: String = "llama_server_http"

    private val _availability = MutableStateFlow<EngineState>(EngineState.Unloaded)
    override val availability: StateFlow<EngineState> = _availability.asStateFlow()

    private val lifecycleMutex = Mutex()
    private val closed = AtomicBoolean(false)
    private val activeCall = AtomicReference<Call?>(null)

    @Volatile
    private var loadedConfig: LocalModelConfig? = null

    private val json = Json { ignoreUnknownKeys = true }

    override suspend fun loadModel(config: LocalModelConfig): Result<Unit> = lifecycleMutex.withLock {
        if (closed.get()) {
            return Result.failure(IllegalStateException("OpenAiCompatLocalLlmEngine is closed."))
        }
        runCatching { config.validate() }.onFailure { return Result.failure(it) }

        val baseUrl = normalizeBaseUrl(config.modelPath)
        _availability.value = EngineState.Loading(
            modelId = config.modelId,
            backend = config.preferredBackend,
        )

        val healthOk = withContext(Dispatchers.IO) {
            probeServerHealth(baseUrl)
        }
        if (!healthOk) {
            val err = IOException(
                "Could not reach llama-server at $baseUrl. " +
                    "Start llama-server with --reasoning-budget 0 and run `adb reverse tcp:8080 tcp:8080`.",
            )
            _availability.value = EngineState.Error(
                message = err.message ?: "llama-server unreachable",
                modelId = config.modelId,
                recoverable = true,
            )
            return Result.failure(err)
        }

        loadedConfig = config.copy(modelPath = baseUrl)
        _availability.value = EngineState.Ready(
            runtime = runtimeId,
            modelId = config.modelId,
            activeBackend = config.preferredBackend,
        )
        Result.success(Unit)
    }

    override fun generateStream(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
    ): Flow<LocalStreamEvent> = generateConstrainedStream(
        prompt = prompt,
        systemPrompt = systemPrompt,
        maxTokens = maxTokens,
        jsonSchema = null,
        disableThinking = true,
    )

    override fun generateConstrainedStream(
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
        jsonSchema: String?,
        disableThinking: Boolean,
    ): Flow<LocalStreamEvent> = flow {
        val cfg = loadedConfig
        if (closed.get() || cfg == null) {
            emit(
                LocalStreamEvent.Error(
                    code = "ENGINE_NOT_LOADED",
                    message = "Connect to llama-server in Settings before running Offline-First mode.",
                    recoverable = true,
                ),
            )
            return@flow
        }

        val startNanos = clockNanos()
        _availability.value = EngineState.Generating(
            runtime = runtimeId,
            modelId = cfg.modelId,
            activeBackend = cfg.preferredBackend,
        )

        try {
            val responseText = executeCompletionWithFallback(
                cfg = cfg,
                prompt = prompt,
                systemPrompt = systemPrompt,
                maxTokens = maxTokens,
                jsonSchema = jsonSchema,
                disableThinking = disableThinking,
            )
            val endNanos = clockNanos()
            val totalMs = ((endNanos - startNanos).coerceAtLeast(1L)) / 1_000_000.0
            val text = responseText.content
            val tokenCount = responseText.completionTokens ?: maxOf(1, text.split(Regex("""\s+""")).size)
            val tps = if (totalMs > 0.0) tokenCount / (totalMs / 1000.0) else null

            emit(LocalStreamEvent.Token(text = text, tokenIndex = 0))
            emit(
                LocalStreamEvent.Completed(
                    fullText = text,
                    tokenCount = tokenCount,
                    ttftMs = totalMs,
                    totalLatencyMs = totalMs,
                    decodeTokensPerSec = tps,
                    meanTokenLogprob = responseText.meanLogprob,
                    maxTokenEntropy = responseText.maxTokenEntropy,
                    prefix8TokenEntropy = responseText.prefix8TokenEntropy,
                    cancelled = false,
                ),
            )
        } catch (ce: CancellationException) {
            activeCall.getAndSet(null)?.cancel()
            throw ce
        } catch (e: Exception) {
            emit(
                LocalStreamEvent.Error(
                    code = "LLAMA_SERVER_ERROR",
                    message = e.message ?: "llama-server request failed",
                    recoverable = true,
                ),
            )
        } finally {
            activeCall.set(null)
            if (!closed.get() && loadedConfig != null) {
                _availability.value = EngineState.Ready(
                    runtime = runtimeId,
                    modelId = cfg.modelId,
                    activeBackend = cfg.preferredBackend,
                )
            }
        }
    }.flowOn(Dispatchers.IO)

    override suspend fun cancelActiveGeneration() {
        activeCall.getAndSet(null)?.cancel()
    }

    override suspend fun unload() = lifecycleMutex.withLock {
        activeCall.getAndSet(null)?.cancel()
        loadedConfig = null
        _availability.value = EngineState.Unloaded
    }

    override fun close() {
        if (!closed.compareAndSet(false, true)) return
        activeCall.getAndSet(null)?.cancel()
        loadedConfig = null
        _availability.value = EngineState.Unloaded
    }

    private data class ParsedCompletion(
        val content: String,
        val completionTokens: Int?,
        val meanLogprob: Double?,
        val maxTokenEntropy: Double? = null,
        val prefix8TokenEntropy: Double? = null,
    )

    private fun executeCompletionWithFallback(
        cfg: LocalModelConfig,
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
        jsonSchema: String?,
        disableThinking: Boolean,
    ): ParsedCompletion {
        val url = "${cfg.modelPath.trimEnd('/')}/chat/completions"
        val primaryBody = buildRequestBody(
            cfg = cfg,
            prompt = prompt,
            systemPrompt = systemPrompt,
            maxTokens = maxTokens,
            jsonSchema = jsonSchema,
            useJsonSchemaFormat = jsonSchema != null,
            disableThinking = disableThinking,
            includeLogprobs = true,
        )
        val primaryResp = sendPost(url, primaryBody)
        if (primaryResp.code == 400 && jsonSchema != null) {
            // Fallback to plain json_object if a non-llama.cpp OpenAI endpoint rejects json_schema
            val fallbackBody = buildRequestBody(
                cfg = cfg,
                prompt = prompt,
                systemPrompt = systemPrompt,
                maxTokens = maxTokens,
                jsonSchema = jsonSchema,
                useJsonSchemaFormat = false,
                disableThinking = disableThinking,
                includeLogprobs = false,
            )
            val fallbackResp = sendPost(url, fallbackBody)
            if (!fallbackResp.isSuccessful) {
                throw IOException("HTTP ${fallbackResp.code}: ${fallbackResp.body}")
            }
            return parseOpenAiResponse(fallbackResp.body)
        }
        if (!primaryResp.isSuccessful) {
            throw IOException("HTTP ${primaryResp.code}: ${primaryResp.body}")
        }
        return parseOpenAiResponse(primaryResp.body)
    }

    private data class HttpResponseSnapshot(
        val code: Int,
        val isSuccessful: Boolean,
        val body: String,
    )

    private fun sendPost(url: String, bodyJson: String): HttpResponseSnapshot {
        val req = Request.Builder()
            .url(url)
            .post(bodyJson.toRequestBody(JSON_MEDIA_TYPE))
            .build()
        val call = okHttpClient.newCall(req)
        activeCall.set(call)
        call.execute().use { resp ->
            return HttpResponseSnapshot(
                code = resp.code,
                isSuccessful = resp.isSuccessful,
                body = resp.body?.string().orEmpty(),
            )
        }
    }

    private fun buildRequestBody(
        cfg: LocalModelConfig,
        prompt: String,
        systemPrompt: String?,
        maxTokens: Int,
        jsonSchema: String?,
        useJsonSchemaFormat: Boolean,
        disableThinking: Boolean,
        includeLogprobs: Boolean,
    ): String {
        val messages = buildJsonArray {
            if (!systemPrompt.isNullOrBlank()) {
                add(
                    buildJsonObject {
                        put("role", JsonPrimitive("system"))
                        put("content", JsonPrimitive(systemPrompt))
                    },
                )
            }
            add(
                buildJsonObject {
                    put("role", JsonPrimitive("user"))
                    put("content", JsonPrimitive(prompt))
                },
            )
        }

        val root = buildJsonObject {
            put("model", JsonPrimitive(cfg.modelId))
            put("messages", messages)
            put("temperature", JsonPrimitive(if (useJsonSchemaFormat || jsonSchema != null) 0.0 else cfg.temperature))
            put("max_tokens", JsonPrimitive(maxTokens))
            if (includeLogprobs) {
                put("logprobs", JsonPrimitive(true))
                put("top_logprobs", JsonPrimitive(5))
            }
            if (disableThinking) {
                put(
                    "chat_template_kwargs",
                    buildJsonObject { put("enable_thinking", JsonPrimitive(false)) },
                )
            }
            if (useJsonSchemaFormat && jsonSchema != null) {
                val schemaElem = json.parseToJsonElement(jsonSchema)
                put(
                    "response_format",
                    buildJsonObject {
                        put("type", JsonPrimitive("json_schema"))
                        put(
                            "json_schema",
                            buildJsonObject {
                                put("name", JsonPrimitive("offline_first_contract"))
                                put("strict", JsonPrimitive(true))
                                put("schema", schemaElem)
                            },
                        )
                    },
                )
            } else if (jsonSchema != null) {
                put(
                    "response_format",
                    buildJsonObject { put("type", JsonPrimitive("json_object")) },
                )
            }
        }
        return root.toString()
    }

    private fun parseOpenAiResponse(body: String): ParsedCompletion {
        val root = json.parseToJsonElement(body).jsonObject
        val choices = root["choices"]?.jsonArray
            ?: throw IOException("Missing choices in OpenAI response.")
        val first = choices.firstOrNull()?.jsonObject
            ?: throw IOException("Empty choices in OpenAI response.")
        val content = first["message"]?.jsonObject?.get("content")?.jsonPrimitive?.contentOrNull
            ?: throw IOException("Missing message.content in OpenAI response.")
        val usageTokens = root["usage"]?.jsonObject?.get("completion_tokens")?.jsonPrimitive?.contentOrNull?.toIntOrNull()
        val logprobsContent = first["logprobs"]?.jsonObject?.get("content") as? JsonArray
        val meanLp = logprobsContent
            ?.mapNotNull { it.jsonObject["logprob"]?.jsonPrimitive?.doubleOrNull }
            ?.takeIf { it.isNotEmpty() }
            ?.average()
        val tokenEntropies = logprobsContent?.mapNotNull { elem ->
            val obj = elem as? JsonObject ?: return@mapNotNull null
            val rawTop = obj["top_logprobs"] ?: return@mapNotNull null
            val lps: List<Double> = when (rawTop) {
                is JsonArray -> rawTop.mapNotNull { entry ->
                    (entry as? JsonObject)?.get("logprob")?.jsonPrimitive?.doubleOrNull
                }
                is JsonObject -> rawTop.values.mapNotNull { (it as? JsonPrimitive)?.doubleOrNull }
                else -> emptyList()
            }.filter { it.isFinite() }
            if (lps.isEmpty()) null else computeTopKEntropy(lps)
        }?.takeIf { it.isNotEmpty() }
        val maxEnt = tokenEntropies?.maxOrNull()
        val prefix8Ent = tokenEntropies?.take(8)?.average()
        return ParsedCompletion(
            content = content,
            completionTokens = usageTokens,
            meanLogprob = meanLp,
            maxTokenEntropy = maxEnt,
            prefix8TokenEntropy = prefix8Ent,
        )
    }

    private fun computeTopKEntropy(logprobs: List<Double>): Double {
        if (logprobs.isEmpty()) return 0.0
        val maxLp = logprobs.max()
        val weights = logprobs.map { exp(it - maxLp) }
        val total = weights.sum()
        if (total <= 0.0) return 0.0
        var ent = 0.0
        for (w in weights) {
            val p = w / total
            if (p > 0.0) ent -= p * ln(p)
        }
        return ent.coerceAtLeast(0.0)
    }

    private fun probeServerHealth(baseUrl: String): Boolean {
        val rootUrl = baseUrl.removeSuffix("/v1").trimEnd('/')
        val candidates = listOf("$rootUrl/health", "$baseUrl/models")
        for (url in candidates) {
            val req = Request.Builder().url(url).get().build()
            val ok = runCatching {
                okHttpClient.newCall(req).execute().use { it.isSuccessful }
            }.getOrDefault(false)
            if (ok) return true
        }
        return false
    }

    companion object {
        private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()

        fun normalizeBaseUrl(raw: String): String {
            val trimmed = raw.trim().trimEnd('/')
            return if (trimmed.endsWith("/v1")) trimmed else "$trimmed/v1"
        }

        fun defaultClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(120, TimeUnit.SECONDS)
            .writeTimeout(30, TimeUnit.SECONDS)
            .build()
    }
}
