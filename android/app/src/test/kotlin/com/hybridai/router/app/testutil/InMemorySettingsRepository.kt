package com.hybridai.router.app.testutil

import com.hybridai.router.app.AppSettings
import com.hybridai.router.app.SettingsRepository
import com.hybridai.router.app.orchestrator.RoutingStrategy
import com.hybridai.router.core.PrivacyMode
import com.hybridai.router.ondevice.LlmBackend
import com.hybridai.router.ondevice.LocalEngineRuntimeKind
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

class InMemorySettingsRepository(
    initial: AppSettings = AppSettings(),
) : SettingsRepository {

    private val _settings = MutableStateFlow(initial)
    override val settings: StateFlow<AppSettings> = _settings.asStateFlow()

    override fun currentSettings(): AppSettings = _settings.value

    override fun updateBackendBaseUrl(url: String) {
        _settings.value = _settings.value.copy(backendBaseUrl = url.trim())
    }

    override fun updateApiAuthToken(token: String) {
        _settings.value = _settings.value.copy(apiAuthToken = token.trim())
    }

    override fun updatePrivacyMode(mode: PrivacyMode) {
        _settings.value = _settings.value.copy(privacyMode = mode)
    }

    override fun updatePreferredBackend(backend: LlmBackend) {
        _settings.value = _settings.value.copy(preferredBackend = backend)
    }

    override fun updateRoutingStrategy(strategy: RoutingStrategy) {
        _settings.value = _settings.value.copy(routingStrategy = strategy)
    }

    override fun updateLocalEngineRuntime(runtime: LocalEngineRuntimeKind) {
        _settings.value = _settings.value.copy(localEngineRuntime = runtime)
    }

    override fun updateLlamaServerBaseUrl(url: String) {
        _settings.value = _settings.value.copy(llamaServerBaseUrl = url.trim())
    }

    override fun updateGgufDownloadUrl(url: String) {
        _settings.value = _settings.value.copy(ggufDownloadUrl = url.trim())
    }

    override fun updateReviewChecksBeforeSend(enabled: Boolean) {
        _settings.value = _settings.value.copy(reviewChecksBeforeSend = enabled)
    }
}
