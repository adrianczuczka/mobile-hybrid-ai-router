package com.hybridai.router.app.offlinefirst

import android.content.Context
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.hybridai.router.app.AppSettingsStore
import com.hybridai.router.app.network.CloudResearchClient
import com.hybridai.router.offlinefirst.OfflinePrivacyGate
import java.util.concurrent.TimeUnit

/**
 * OS-level durable WorkManager job that fetches clean public evidence for queued
 * Offline-First drafts once the phone regains a validated internet connection and
 * battery is not low – even after the app process has been terminated by Android.
 *
 * Strictly honors:
 * - Opt-in `reviewChecksBeforeSend` (skips automatic network sends when enabled).
 * - Fail-closed on-device [OfflinePrivacyGate] re-audit immediately before every lookup.
 * - `$0`-LLM `POST /v1/search/extract` endpoint with DuckDuckGo/Wikipedia fallback.
 *
 * Evidence is persisted straight into [SqliteOfflineDraftQueueStore] with `status = "fetched"`
 * so on-device reconciliation completes immediately the next time the user opens the app,
 * even if the device goes offline again.
 */
class OfflineSyncWorker(
    appContext: Context,
    workerParams: WorkerParameters,
) : CoroutineWorker(appContext, workerParams) {

    override suspend fun doWork(): Result {
        val settings = AppSettingsStore(applicationContext).currentSettings()
        if (settings.reviewChecksBeforeSend) {
            return Result.success()
        }

        val queueStore = testQueueRepositoryOverride ?: SqliteOfflineDraftQueueStore(applicationContext)
        val ownsQueueStore = testQueueRepositoryOverride == null
        val searchClient = testSearchClientOverride ?: LiveOfflineCheckSearchGateway(
            okHttpClient = CloudResearchClient.defaultOkHttpClient(),
            backendBaseUrlProvider = { settings.backendBaseUrl },
            backendAuthTokenProvider = { settings.apiAuthToken.takeIf { it.isNotBlank() } },
        )

        return try {
            val drafts = queueStore.listDrafts(limit = 50)
            var hadTransientFailure = false

            for (record in drafts) {
                if (record.reconciliation != null) continue
                val hasPendingAllowed = record.checks.any {
                    it.allowedByPrivacyGate && it.status == "pending"
                }
                if (!hasPendingAllowed) continue

                val gateOutcome = OfflinePrivacyGate.gatePendingChecks(
                    pendingChecks = record.draft.pendingChecks,
                    userPrompt = record.userPrompt,
                )
                val allowedById = gateOutcome.allowedChecks.associateBy { it.id }

                val existingById = record.checks.associateBy { it.id }
                val updatedChecks = mutableListOf<StoredCheckState>()
                var changed = false

                for (check in record.draft.pendingChecks) {
                    val prev = existingById[check.id]
                    val allowed = allowedById[check.id]
                    if (allowed == null) {
                        val reasons = gateOutcome.report.violations
                            .filter { it.checkId == check.id }
                            .map { "${it.rule}: ${it.detail}" }
                            .distinct()
                        updatedChecks.add(
                            StoredCheckState(
                                id = check.id,
                                query = check.query,
                                checkType = check.checkType,
                                invalidationScope = check.invalidationScope,
                                modelUncertainty = check.modelUncertainty,
                                allowedByPrivacyGate = false,
                                blockReasons = reasons,
                                status = "blocked_privacy",
                            ),
                        )
                        if (prev?.status != "blocked_privacy") changed = true
                        continue
                    }

                    if (prev != null && prev.status == "fetched" && prev.evidence.isNotEmpty()) {
                        updatedChecks.add(prev)
                        continue
                    }

                    val snippetsResult = runCatching {
                        searchClient.searchPublicFact(allowed.query, maxResults = 2)
                    }
                    if (snippetsResult.isFailure) {
                        hadTransientFailure = true
                        updatedChecks.add(
                            prev ?: StoredCheckState(
                                id = allowed.id,
                                query = allowed.query,
                                checkType = allowed.checkType,
                                invalidationScope = allowed.invalidationScope,
                                modelUncertainty = allowed.modelUncertainty,
                                allowedByPrivacyGate = true,
                                status = "pending",
                            ),
                        )
                        continue
                    }

                    val items = snippetsResult.getOrDefault(emptyList()).map { s ->
                        RetrievedEvidenceItem(
                            checkId = allowed.id,
                            query = allowed.query,
                            title = s.title.take(80),
                            snippet = s.snippet.take(400),
                            sourceUrl = s.sourceUrl,
                            isManualOverride = false,
                        )
                    }
                    changed = true
                    updatedChecks.add(
                        StoredCheckState(
                            id = allowed.id,
                            query = allowed.query,
                            checkType = allowed.checkType,
                            invalidationScope = allowed.invalidationScope,
                            modelUncertainty = allowed.modelUncertainty,
                            allowedByPrivacyGate = true,
                            status = if (items.isNotEmpty()) "fetched" else "no_results",
                            evidence = items,
                        ),
                    )
                }

                if (changed) {
                    queueStore.updateEvidence(record.turnId, updatedChecks)
                }
            }

            if (hadTransientFailure && runAttemptCount < MAX_RETRY_ATTEMPTS) {
                Result.retry()
            } else {
                Result.success()
            }
        } finally {
            if (ownsQueueStore) {
                runCatching { (queueStore as? SqliteOfflineDraftQueueStore)?.close() }
            }
        }
    }

    companion object {
        const val UNIQUE_WORK_NAME: String = "offline_first_pending_sync"
        private const val MAX_RETRY_ATTEMPTS: Int = 3

        @Volatile
        internal var testQueueRepositoryOverride: OfflineQueueRepository? = null

        @Volatile
        internal var testSearchClientOverride: OfflineCheckSearchClient? = null
    }
}

/**
 * Enqueues OS-level durable WorkManager sync when Offline-First drafts have pending checks.
 */
object OfflineSyncScheduler {
    fun buildWorkRequest() =
        OneTimeWorkRequestBuilder<OfflineSyncWorker>()
            .setConstraints(
                Constraints.Builder()
                    .setRequiredNetworkType(NetworkType.CONNECTED)
                    .setRequiresBatteryNotLow(true)
                    .build(),
            )
            .setBackoffCriteria(
                BackoffPolicy.EXPONENTIAL,
                30L,
                TimeUnit.SECONDS,
            )
            .build()

    fun enqueuePendingSync(context: Context) {
        runCatching {
            WorkManager.getInstance(context.applicationContext).enqueueUniqueWork(
                OfflineSyncWorker.UNIQUE_WORK_NAME,
                ExistingWorkPolicy.KEEP,
                buildWorkRequest(),
            )
        }
    }
}
