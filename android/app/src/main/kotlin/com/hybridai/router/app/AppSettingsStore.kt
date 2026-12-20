package com.hybridai.router.app

import android.content.Context
import android.content.SharedPreferences
import com.hybridai.router.app.orchestrator.RoutingStrategy
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalEngineRuntimeKind
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update

data class AppSettings(
    val backendBaseUrl: String = BuildConfig.DEFAULT_BACKEND_URL,
    val apiAuthToken: String = "",
    val privacyMode: PrivacyMode = PrivacyMode.STRICT_LOCAL,
    val preferredBackend: LlmBackend = LlmBackend.GPU,
    val routingStrategy: RoutingStrategy = RoutingStrategy.V1_STATIC_ML,
    val localEngineRuntime: LocalEngineRuntimeKind = LocalEngineRuntimeKind.LITERT_LM,
    val llamaServerBaseUrl: String = AppSettingsStore.DEFAULT_LLAMA_SERVER_URL,
    val ggufDownloadUrl: String = "",
    val diagnosticsGistToken: String = "",
    val diagnosticsGistId: String = "",
    val diagnosticsGistUrl: String = "",
    val reviewChecksBeforeSend: Boolean = false,
)

interface SettingsRepository {
    val settings: StateFlow<AppSettings>
    fun currentSettings(): AppSettings
    fun updateBackendBaseUrl(url: String)
    fun updateApiAuthToken(token: String)
    fun updatePrivacyMode(mode: PrivacyMode)
    fun updatePreferredBackend(backend: LlmBackend)
    fun updateRoutingStrategy(strategy: RoutingStrategy)
    fun updateLocalEngineRuntime(runtime: LocalEngineRuntimeKind) {}
    fun updateLlamaServerBaseUrl(url: String) {}
    fun updateGgufDownloadUrl(url: String) {}
    fun updateDiagnosticsGistToken(token: String) {}
    fun updateDiagnosticsGistMeta(gistId: String, gistUrl: String) {}
    fun updateReviewChecksBeforeSend(enabled: Boolean) {}
}

/**
 * Persistent [SharedPreferences]-backed settings store for `:app`.
 *
 * Defaults to [PrivacyMode.STRICT_LOCAL], [RoutingStrategy.V1_STATIC_ML], and [BuildConfig.DEFAULT_BACKEND_URL].
 */
class AppSettingsStore(
    private val prefs: SharedPreferences,
) : SettingsRepository {

    constructor(context: Context) : this(
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE),
    )

    private val _settings = MutableStateFlow(readInitialSettings())
    override val settings: StateFlow<AppSettings> = _settings.asStateFlow()

    override fun currentSettings(): AppSettings = _settings.value

    override fun updateBackendBaseUrl(url: String) {
        val cleaned = url.trim()
        prefs.edit().putString(KEY_BACKEND_URL, cleaned).apply()
        _settings.update { it.copy(backendBaseUrl = cleaned) }
    }

    override fun updateApiAuthToken(token: String) {
        val cleaned = token.trim()
        prefs.edit().putString(KEY_AUTH_TOKEN, cleaned).apply()
        _settings.update { it.copy(apiAuthToken = cleaned) }
    }

    override fun updatePrivacyMode(mode: PrivacyMode) {
        prefs.edit().putString(KEY_PRIVACY_MODE, mode.wireValue).apply()
        _settings.update { it.copy(privacyMode = mode) }
    }

    override fun updatePreferredBackend(backend: LlmBackend) {
        prefs.edit().putString(KEY_PREFERRED_BACKEND, backend.name).apply()
        _settings.update { it.copy(preferredBackend = backend) }
    }

    override fun updateRoutingStrategy(strategy: RoutingStrategy) {
        prefs.edit().putString(KEY_ROUTING_STRATEGY, strategy.wireValue).apply()
        _settings.update { it.copy(routingStrategy = strategy) }
    }

    override fun updateLocalEngineRuntime(runtime: LocalEngineRuntimeKind) {
        prefs.edit().putString(KEY_LOCAL_ENGINE_RUNTIME, runtime.wireValue).apply()
        _settings.update { it.copy(localEngineRuntime = runtime) }
    }

    override fun updateLlamaServerBaseUrl(url: String) {
        val cleaned = url.trim()
        prefs.edit().putString(KEY_LLAMA_SERVER_URL, cleaned).apply()
        _settings.update { it.copy(llamaServerBaseUrl = cleaned) }
    }

    override fun updateGgufDownloadUrl(url: String) {
        val cleaned = url.trim()
        prefs.edit().putString(KEY_GGUF_DOWNLOAD_URL, cleaned).apply()
        _settings.update { it.copy(ggufDownloadUrl = cleaned) }
    }

    override fun updateDiagnosticsGistToken(token: String) {
        val cleaned = token.trim()
        prefs.edit().putString(KEY_DIAGNOSTICS_GIST_TOKEN, cleaned).apply()
        _settings.update { it.copy(diagnosticsGistToken = cleaned) }
    }

    override fun updateDiagnosticsGistMeta(gistId: String, gistUrl: String) {
        val cleanId = gistId.trim()
        val cleanUrl = gistUrl.trim()
        prefs.edit()
            .putString(KEY_DIAGNOSTICS_GIST_ID, cleanId)
            .putString(KEY_DIAGNOSTICS_GIST_URL, cleanUrl)
            .apply()
        _settings.update { it.copy(diagnosticsGistId = cleanId, diagnosticsGistUrl = cleanUrl) }
    }

    override fun updateReviewChecksBeforeSend(enabled: Boolean) {
        prefs.edit().putBoolean(KEY_REVIEW_CHECKS_BEFORE_SEND, enabled).apply()
        _settings.update { it.copy(reviewChecksBeforeSend = enabled) }
    }

    private fun readInitialSettings(): AppSettings {
        val url = prefs.getString(KEY_BACKEND_URL, null)
            ?.takeIf { it.isNotBlank() }
            ?: BuildConfig.DEFAULT_BACKEND_URL
        val token = prefs.getString(KEY_AUTH_TOKEN, "") ?: ""
        val privacyMode = prefs.getString(KEY_PRIVACY_MODE, null)
            ?.let { raw -> runCatching { PrivacyMode.fromWireValue(raw) }.getOrNull() }
            ?: PrivacyMode.STRICT_LOCAL
        val backend = prefs.getString(KEY_PREFERRED_BACKEND, null)
            ?.let { raw -> runCatching { LlmBackend.valueOf(raw) }.getOrNull() }
            ?: LlmBackend.GPU
        val routingStrategy = prefs.getString(KEY_ROUTING_STRATEGY, null)
            ?.let { raw -> RoutingStrategy.fromWireValue(raw) }
            ?: RoutingStrategy.V1_STATIC_ML
        val localRuntime = LocalEngineRuntimeKind.fromWireValue(
            prefs.getString(KEY_LOCAL_ENGINE_RUNTIME, null),
        )
        val llamaServerUrl = prefs.getString(KEY_LLAMA_SERVER_URL, null)
            ?.takeIf { it.isNotBlank() }
            ?: DEFAULT_LLAMA_SERVER_URL
        val ggufDownloadUrl = prefs.getString(KEY_GGUF_DOWNLOAD_URL, "") ?: ""
        val diagnosticsGistToken = if (prefs.contains(KEY_DIAGNOSTICS_GIST_TOKEN)) {
            prefs.getString(KEY_DIAGNOSTICS_GIST_TOKEN, "") ?: ""
        } else {
            BuildConfig.DEFAULT_DIAGNOSTICS_GIST_TOKEN
        }
        val diagnosticsGistId = prefs.getString(KEY_DIAGNOSTICS_GIST_ID, null)
            ?.takeIf { it.isNotBlank() }
            ?: BuildConfig.DEFAULT_DIAGNOSTICS_GIST_ID
        val diagnosticsGistUrl = prefs.getString(KEY_DIAGNOSTICS_GIST_URL, null)
            ?.takeIf { it.isNotBlank() }
            ?: if (diagnosticsGistId.isNotBlank()) "https://gist.github.com/$diagnosticsGistId" else ""
        val reviewChecksBeforeSend = prefs.getBoolean(KEY_REVIEW_CHECKS_BEFORE_SEND, false)
        return AppSettings(
            backendBaseUrl = url,
            apiAuthToken = token,
            privacyMode = privacyMode,
            preferredBackend = backend,
            routingStrategy = routingStrategy,
            localEngineRuntime = localRuntime,
            llamaServerBaseUrl = llamaServerUrl,
            ggufDownloadUrl = ggufDownloadUrl,
            diagnosticsGistToken = diagnosticsGistToken,
            diagnosticsGistId = diagnosticsGistId,
            diagnosticsGistUrl = diagnosticsGistUrl,
            reviewChecksBeforeSend = reviewChecksBeforeSend,
        )
    }

    companion object {
        const val PREFS_NAME: String = "hybrid_ai_router_settings"
        const val DEFAULT_LLAMA_SERVER_URL: String = "http://127.0.0.1:8080/v1"
        private const val KEY_BACKEND_URL: String = "backend_base_url"
        private const val KEY_AUTH_TOKEN: String = "api_auth_token"
        private const val KEY_PRIVACY_MODE: String = "privacy_mode"
        private const val KEY_PREFERRED_BACKEND: String = "preferred_backend"
        private const val KEY_ROUTING_STRATEGY: String = "routing_strategy"
        private const val KEY_LOCAL_ENGINE_RUNTIME: String = "local_engine_runtime"
        private const val KEY_LLAMA_SERVER_URL: String = "llama_server_base_url"
        private const val KEY_GGUF_DOWNLOAD_URL: String = "gguf_download_url"
        private const val KEY_DIAGNOSTICS_GIST_TOKEN: String = "diagnostics_gist_token"
        private const val KEY_DIAGNOSTICS_GIST_ID: String = "diagnostics_gist_id"
        private const val KEY_DIAGNOSTICS_GIST_URL: String = "diagnostics_gist_url"
        private const val KEY_REVIEW_CHECKS_BEFORE_SEND: String = "review_checks_before_send"
    }
}
