package com.hybridai.router.app.offlinefirst

import com.hybridai.router.offlinefirst.CalibrationDecision
import com.hybridai.router.offlinefirst.DiffLine
import com.hybridai.router.offlinefirst.OfflineDiffBuilder
import com.hybridai.router.offlinefirst.OfflineDraftResponse
import com.hybridai.router.offlinefirst.OfflineFirstContracts
import com.hybridai.router.offlinefirst.OfflinePrivacyGate
import com.hybridai.router.offlinefirst.OfflineUncertaintyCalibrator
import com.hybridai.router.offlinefirst.PendingCheck
import com.hybridai.router.offlinefirst.PrivacyGateOutcome
import com.hybridai.router.offlinefirst.RetrievedCheckFact
import com.hybridai.router.ondevice.EngineState
import com.hybridai.router.ondevice.LocalLlmEngine
import com.hybridai.router.ondevice.LocalStreamEvent
import com.hybridai.router.ondevice.ModelCatalog
import com.hybridai.router.telemetry.MonotonicClock
import com.hybridai.router.telemetry.SystemMonotonicClock
import java.io.IOException

data class OfflineFirstTurnResult(
    val record: OfflineDraftRecord,
    val diffLines: List<DiffLine> = emptyList(),
    val warnings: List<String> = emptyList(),
    val ttftMs: Double? = null,
    val tokenCount: Int? = null,
    val decodeTokensPerSec: Double? = null,
    val reconcileRepaired: Boolean = false,
    val rewrittenPrivacyCheckIds: List<String> = emptyList(),
)

/**
 * End-to-end Offline-First coordinator for Android:
 *
 * 1. **Draft offline** with GBNF JSON Schema constrained decoding (`OfflineDraftResponse`),
 *    `< 1 ms` Platt/compact uncertainty calibration, and fail-closed privacy firewall gating.
 * 2. **Persist locally** in SQLite (`OfflineQueueRepository`) so pending checks survive restarts.
 * 3. **Sync & reconcile** when online (or with a manual override fact for testing premise flips),
 *    sending ONLY privacy-approved blinded queries to live web search and reconciling locally
 *    with `ReconciliationResult` + line-level visual diff.
 */
class OfflineFirstCoordinator(
    private val localLlmEngine: LocalLlmEngine,
    private val queueRepository: OfflineQueueRepository,
    private val searchClient: OfflineCheckSearchClient,
    private val calibratorProvider: () -> OfflineUncertaintyCalibrator?,
    private val clock: MonotonicClock = SystemMonotonicClock,
    private val wallClockMs: () -> Long = System::currentTimeMillis,
    private val onPendingChecksQueued: () -> Unit = {},
    private val enablePrivacyQueryRewrite: Boolean = false,
) {

    suspend fun draftOffline(
        turnId: String,
        userPrompt: String,
        onStage: (String) -> Unit = {},
        onPartialDraft: (String) -> Unit = {},
    ): Result<OfflineFirstTurnResult> = runCatching {
        val engineState = localLlmEngine.availability.value
        val modelId = when (engineState) {
            is EngineState.Ready -> engineState.modelId
            is EngineState.Generating -> engineState.modelId
            else -> throw IllegalStateException(
                "No local model loaded for Offline-First mode. Open Settings, pick " +
                    "'llama-server (HTTP / ADB)' or 'llama.cpp JNI (.gguf)', and connect/load Qwen3-4B v1.2.",
            )
        }

        onStage("Reading prompt on-device...")
        val startNanos = clock.elapsedRealtimeNanos()
        var completedText: String? = null
        var errorMessage: String? = null
        var maxEntropy: Double? = null
        var prefix8Entropy: Double? = null
        var completedTtftMs: Double? = null
        var completedTokens: Int? = null
        var completedTokPerSec: Double? = null
        var streamedTokens = 0
        val rawBuffer = StringBuilder()
        var lastEmittedPartial = ""

        val usePlanFirst = ModelCatalog.findById(modelId)?.draftSchemaOrder == "plan_first"
        localLlmEngine.generateConstrainedStream(
            prompt = userPrompt,
            systemPrompt = if (usePlanFirst) {
                OfflineFirstContracts.DRAFT_PLAN_FIRST_SYSTEM_PROMPT
            } else {
                OfflineFirstContracts.DRAFT_SYSTEM_PROMPT
            },
            maxTokens = 640,
            jsonSchema = if (usePlanFirst) {
                OfflineFirstContracts.OFFLINE_DRAFT_PLAN_FIRST_JSON_SCHEMA
            } else {
                OfflineFirstContracts.OFFLINE_DRAFT_JSON_SCHEMA
            },
            disableThinking = true,
        ).collect { event ->
            when (event) {
                is LocalStreamEvent.Token -> {
                    streamedTokens += 1
                    rawBuffer.append(event.text)
                    val partial = extractPartialJsonStringField(rawBuffer.toString(), "draft_markdown")
                    if (!partial.isNullOrEmpty() && partial != lastEmittedPartial) {
                        lastEmittedPartial = partial
                        onPartialDraft(partial)
                    }
                    if (streamedTokens == 1 || streamedTokens % 8 == 0) {
                        onStage("Drafting on-device ($streamedTokens tokens)...")
                    }
                }
                is LocalStreamEvent.Completed -> {
                    completedText = event.fullText
                    maxEntropy = event.maxTokenEntropy
                    prefix8Entropy = event.prefix8TokenEntropy
                    completedTtftMs = event.ttftMs
                    completedTokens = event.tokenCount
                    completedTokPerSec = event.decodeTokensPerSec
                }
                is LocalStreamEvent.Error -> {
                    errorMessage = event.message
                }
            }
        }

        if (errorMessage != null) {
            throw IOException(errorMessage)
        }
        val rawOutput = completedText?.takeIf { it.isNotBlank() }
            ?: throw IOException("Local model returned an empty response.")

        val draftLatencyMs = ((clock.elapsedRealtimeNanos() - startNanos).coerceAtLeast(1L)) / 1_000_000.0
        val draftRepair = OfflineFirstContracts.repairOfflineDraftOutput(rawOutput)
        val validation = draftRepair.validation
        var draft = validation.parsed ?: throw IllegalStateException(
            "Model output did not match OfflineDraftV1 contract: " +
                (validation.schemaErrors + validation.semanticErrors).joinToString("; "),
        )

        onStage("Scoring calibrated uncertainty & privacy firewall...")
        val calDecision = scoreWithCalibrator(
            draft = draft,
            userPrompt = userPrompt,
            maxEntropy = maxEntropy,
            prefix8Entropy = prefix8Entropy,
        )
        var gateOutcome = OfflinePrivacyGate.gatePendingChecks(
            pendingChecks = draft.pendingChecks,
            userPrompt = userPrompt,
        )
        val rewrittenPrivacyCheckIds = mutableListOf<String>()
        if (enablePrivacyQueryRewrite && gateOutcome.report.blockedCheckIds.isNotEmpty()) {
            onStage("Blinding private search query locally on-device...")
            val (updatedChecks, finalGate, rewrittenIds) = tryRewriteBlockedChecks(
                userPrompt = userPrompt,
                originalChecks = draft.pendingChecks,
                initialGate = gateOutcome,
            )
            if (rewrittenIds.isNotEmpty()) {
                draft = draft.copy(pendingChecks = updatedChecks)
                gateOutcome = finalGate
                rewrittenPrivacyCheckIds.addAll(rewrittenIds)
            }
        }
        val storedChecks = SqliteOfflineDraftQueueStore.buildStoredChecks(
            pendingChecks = draft.pendingChecks,
            gateOutcome = gateOutcome,
        )

        val status = when {
            draft.pendingChecks.isNotEmpty() -> OfflineDraftStatus.DRAFT_NEEDS_CHECK
            calDecision.action == "accept_offline" -> OfflineDraftStatus.LOCAL_COMPLETE
            else -> OfflineDraftStatus.LOCAL_UNVERIFIED
        }

        val warnings = buildList {
            if (status == OfflineDraftStatus.LOCAL_UNVERIFIED) {
                val pct = (calDecision.calibratedProbability * 100.0).toInt()
                add(
                    "Calibrated uncertainty is elevated ($pct%, action=${calDecision.action}); " +
                        "treat this local answer as unverified until checked online.",
                )
            }
            if (rewrittenPrivacyCheckIds.isNotEmpty()) {
                add(
                    "Privacy Firewall safely blinded query locally for: " +
                        rewrittenPrivacyCheckIds.joinToString(", ") + ".",
                )
            }
            if (gateOutcome.report.blockedCheckIds.isNotEmpty()) {
                add(
                    "Privacy Firewall blocked ${gateOutcome.report.blockedCheckIds.size} check(s) " +
                        "containing private context: ${gateOutcome.report.blockedCheckIds.joinToString(", ")}.",
                )
            }
        }

        val record = OfflineDraftRecord(
            turnId = turnId,
            userPrompt = userPrompt,
            createdAtMs = wallClockMs(),
            status = status,
            draft = draft,
            calibratedProbability = calDecision.calibratedProbability,
            calibratorAction = calDecision.action,
            calibratorLatencyMs = calDecision.latencyMs,
            checks = storedChecks,
            reconciliation = null,
            modelId = modelId,
            runtimeId = localLlmEngine.runtimeId,
            draftLatencyMs = draftLatencyMs,
        )
        queueRepository.saveDraft(record)
        if (storedChecks.any { it.allowedByPrivacyGate && it.status == "pending" }) {
            onPendingChecksQueued()
        }
        OfflineFirstTurnResult(
            record = record,
            warnings = warnings,
            ttftMs = completedTtftMs,
            tokenCount = completedTokens ?: streamedTokens,
            decodeTokensPerSec = completedTokPerSec,
            rewrittenPrivacyCheckIds = rewrittenPrivacyCheckIds,
        )
    }

    suspend fun syncAndReconcile(
        turnId: String,
        isOnline: Boolean,
        manualFactOverrides: Map<String, String> = emptyMap(),
        editedQueries: Map<String, String> = emptyMap(),
        onStage: (String) -> Unit = {},
        onPartialReconciled: (String) -> Unit = {},
    ): Result<OfflineFirstTurnResult> = runCatching {
        val existing = queueRepository.getDraft(turnId)
            ?: throw IllegalStateException("Offline draft '$turnId' not found in local SQLite queue.")

        if (existing.draft.pendingChecks.isEmpty()) {
            throw IllegalStateException("This draft has no pending checks to reconcile.")
        }

        val effectivePendingChecks = existing.draft.pendingChecks.map { check ->
            val edited = editedQueries[check.id]?.trim()?.takeIf { it.isNotEmpty() }
            if (edited != null) check.copy(query = edited.take(240)) else check
        }
        val prevChecksById = existing.checks.associateBy { it.id }

        val hasLocalDataForAll = existing.checks.all { c ->
            !c.allowedByPrivacyGate ||
                manualFactOverrides.containsKey(c.id) ||
                (!editedQueries.containsKey(c.id) && c.status == "fetched" && c.evidence.isNotEmpty())
        }
        if (!isOnline && !hasLocalDataForAll) {
            throw IllegalStateException(
                "Device is offline. Reconnect (or switch the HUD preset to Live Device) to fetch live facts, " +
                    "or use 'Test Premise Flip' to supply a local override fact.",
            )
        }

        // Defense-in-depth: re-run fail-closed privacy gate immediately before any network call.
        onStage("Auditing pending checks with fail-closed Privacy Firewall...")
        val gateOutcome = OfflinePrivacyGate.gatePendingChecks(
            pendingChecks = effectivePendingChecks,
            userPrompt = existing.userPrompt,
        )
        val allowedById = gateOutcome.allowedChecks.associateBy { it.id }

        val updatedChecks = mutableListOf<StoredCheckState>()
        val retrievedFacts = mutableListOf<RetrievedCheckFact>()
        val warnings = mutableListOf<String>()

        for (check in effectivePendingChecks) {
            val allowedCheck = allowedById[check.id]
            val overrideFact = manualFactOverrides[check.id]?.trim()?.takeIf { it.isNotEmpty() }
            val cachedPrev = prevChecksById[check.id]
            val hasEditedQuery = editedQueries.containsKey(check.id)

            if (allowedCheck == null && overrideFact == null) {
                val reasons = gateOutcome.report.violations
                    .filter { it.checkId == check.id }
                    .map { "${it.rule}: ${it.detail}" }
                    .distinct()
                warnings.add("Blocked check ${check.id} from leaving device (${reasons.joinToString(", ")}).")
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
                retrievedFacts.add(
                    RetrievedCheckFact(
                        checkId = check.id,
                        status = "unavailable",
                        fact = null,
                        sourceUrls = emptyList(),
                        error = "Blocked by on-device Privacy Firewall.",
                    ),
                )
                continue
            }

            if (overrideFact != null) {
                val item = RetrievedEvidenceItem(
                    checkId = check.id,
                    query = check.query,
                    title = "Manual Fact Override (${check.id})",
                    snippet = overrideFact,
                    sourceUrl = "",
                    isManualOverride = true,
                )
                retrievedFacts.add(
                    RetrievedCheckFact(
                        checkId = check.id,
                        status = "ok",
                        fact = overrideFact,
                        sourceUrls = emptyList(),
                    ),
                )
                updatedChecks.add(
                    StoredCheckState(
                        id = check.id,
                        query = check.query,
                        checkType = check.checkType,
                        invalidationScope = check.invalidationScope,
                        modelUncertainty = check.modelUncertainty,
                        allowedByPrivacyGate = allowedCheck != null,
                        status = "synced_override",
                        evidence = listOf(item),
                    ),
                )
            } else if (
                !hasEditedQuery &&
                cachedPrev != null &&
                cachedPrev.status == "fetched" &&
                cachedPrev.evidence.isNotEmpty()
            ) {
                onStage("Using cached background evidence for ${check.id}...")
                val items = cachedPrev.evidence
                val combinedSnippet = items.joinToString(" | ") { "${it.title}: ${it.snippet}" }
                retrievedFacts.add(
                    RetrievedCheckFact(
                        checkId = check.id,
                        status = "ok",
                        fact = combinedSnippet,
                        sourceUrls = items.map { it.sourceUrl }.filter { it.isNotBlank() },
                    ),
                )
                updatedChecks.add(
                    cachedPrev.copy(
                        query = allowedCheck!!.query,
                        allowedByPrivacyGate = true,
                        status = "synced",
                    ),
                )
            } else {
                onStage("Fetching blinded public fact for ${check.id}: \"${check.query}\"...")
                val snippets = searchClient.searchPublicFact(allowedCheck!!.query, maxResults = 2)
                val items = snippets.map { s ->
                    RetrievedEvidenceItem(
                        checkId = check.id,
                        query = allowedCheck.query,
                        title = s.title.take(80),
                        snippet = s.snippet.take(400),
                        sourceUrl = s.sourceUrl,
                        isManualOverride = false,
                    )
                }
                if (items.isEmpty()) {
                    warnings.add("No live snippet returned for ${check.id} (\"${allowedCheck.query}\").")
                    retrievedFacts.add(
                        RetrievedCheckFact(
                            checkId = check.id,
                            status = "unavailable",
                            fact = null,
                            sourceUrls = emptyList(),
                            error = "No live results returned.",
                        ),
                    )
                } else {
                    val combinedSnippet = items.joinToString(" | ") { "${it.title}: ${it.snippet}" }
                    retrievedFacts.add(
                        RetrievedCheckFact(
                            checkId = check.id,
                            status = "ok",
                            fact = combinedSnippet,
                            sourceUrls = items.map { it.sourceUrl }.filter { it.isNotBlank() },
                        ),
                    )
                }
                updatedChecks.add(
                    StoredCheckState(
                        id = check.id,
                        query = allowedCheck.query,
                        checkType = check.checkType,
                        invalidationScope = check.invalidationScope,
                        modelUncertainty = check.modelUncertainty,
                        allowedByPrivacyGate = true,
                        status = if (items.isNotEmpty()) "synced" else "no_results",
                        evidence = items,
                    ),
                )
            }
        }

        queueRepository.updateEvidence(turnId, updatedChecks)

        if (retrievedFacts.none { it.status == "ok" }) {
            val allBlocked = updatedChecks.none { it.allowedByPrivacyGate }
            val fallbackWarning = if (allBlocked) {
                "All pending checks were blocked by the Privacy Firewall; draft kept locally without network calls."
            } else {
                "No live public evidence was returned for the allowed checks; draft kept locally."
            }
            val finalWarnings = (warnings + fallbackWarning).distinct()
            val updatedRecord = existing.copy(checks = updatedChecks)
            return@runCatching OfflineFirstTurnResult(
                record = updatedRecord,
                diffLines = emptyList(),
                warnings = finalWarnings,
            )
        }

        onStage("Reconciling draft locally on-device (GBNF JSON)...")
        val recPrompt = OfflineFirstContracts.buildReconciliationUserPayload(
            originalUserPrompt = existing.userPrompt,
            offlineDraft = existing.draft,
            retrievedFacts = retrievedFacts,
        )
        val startNanos = clock.elapsedRealtimeNanos()
        var completedText: String? = null
        var errorMessage: String? = null

        var recStreamedTokens = 0
        var recTtftMs: Double? = null
        var recTokens: Int? = null
        var recTokPerSec: Double? = null
        val recRawBuffer = StringBuilder()
        var lastEmittedReconciled = ""
        localLlmEngine.generateConstrainedStream(
            prompt = recPrompt,
            systemPrompt = OfflineFirstContracts.RECONCILIATION_SYSTEM_PROMPT,
            maxTokens = 512,
            jsonSchema = OfflineFirstContracts.RECONCILIATION_JSON_SCHEMA,
            disableThinking = true,
        ).collect { event ->
            when (event) {
                is LocalStreamEvent.Token -> {
                    recStreamedTokens += 1
                    recRawBuffer.append(event.text)
                    val partial = extractPartialJsonStringField(recRawBuffer.toString(), "updated_markdown")
                    if (!partial.isNullOrEmpty() && partial != lastEmittedReconciled) {
                        lastEmittedReconciled = partial
                        onPartialReconciled(partial)
                    }
                    if (recStreamedTokens == 1 || recStreamedTokens % 8 == 0) {
                        onStage("Reconciling on-device ($recStreamedTokens tokens)...")
                    }
                }
                is LocalStreamEvent.Completed -> {
                    completedText = event.fullText
                    recTtftMs = event.ttftMs
                    recTokens = event.tokenCount
                    recTokPerSec = event.decodeTokensPerSec
                }
                is LocalStreamEvent.Error -> errorMessage = event.message
            }
        }

        if (errorMessage != null) {
            throw IOException(errorMessage)
        }
        val rawOutput = completedText?.takeIf { it.isNotBlank() }
            ?: throw IOException("Local model returned an empty reconciliation response.")

        val reconcileLatencyMs = ((clock.elapsedRealtimeNanos() - startNanos).coerceAtLeast(1L)) / 1_000_000.0
        val repairResult = OfflineFirstContracts.repairReconciliationOutput(
            rawOutput = rawOutput,
            expectedCheckIds = existing.draft.pendingChecks.map { it.id }.toSet(),
        )
        val recValidation = repairResult.validation
        val reconciliation = recValidation.parsed ?: throw IllegalStateException(
            "Reconciliation output failed ReconciliationResultV1 validation: " +
                (recValidation.schemaErrors + recValidation.semanticErrors).joinToString("; "),
        )
        if (repairResult.repaired && repairResult.repairNotes.isNotEmpty()) {
            warnings.add(
                "Normalized reconciliation metadata (${repairResult.repairNotes.joinToString(" ")})",
            )
        }

        val nextStatus = when (reconciliation.status) {
            "rewritten_premise_changed" -> OfflineDraftStatus.RECONCILED_PREMISE_FLIP
            else -> OfflineDraftStatus.RECONCILED_SLOTS
        }
        queueRepository.saveReconciliation(
            turnId = turnId,
            reconciliation = reconciliation,
            status = nextStatus,
            reconcileLatencyMs = reconcileLatencyMs,
        )

        val updatedRecord = existing.copy(
            status = nextStatus,
            checks = updatedChecks,
            reconciliation = reconciliation,
            reconcileLatencyMs = reconcileLatencyMs,
        )
        val diff = OfflineDiffBuilder.buildLineDiff(
            before = existing.draft.draftMarkdown,
            after = reconciliation.updatedMarkdown,
        )
        OfflineFirstTurnResult(
            record = updatedRecord,
            diffLines = diff,
            warnings = warnings,
            ttftMs = recTtftMs,
            tokenCount = recTokens ?: recStreamedTokens,
            decodeTokensPerSec = recTokPerSec,
            reconcileRepaired = repairResult.repaired,
        )
    }

    fun loadPersistedDrafts(limit: Int = 25): List<OfflineFirstTurnResult> =
        queueRepository.listDrafts(limit).map { rec ->
            val diff = rec.reconciliation?.let { reconciled ->
                OfflineDiffBuilder.buildLineDiff(rec.draft.draftMarkdown, reconciled.updatedMarkdown)
            }.orEmpty()
            OfflineFirstTurnResult(record = rec, diffLines = diff)
        }

    fun deleteDraft(turnId: String) {
        queueRepository.deleteDraft(turnId)
    }

    private suspend fun tryRewriteBlockedChecks(
        userPrompt: String,
        originalChecks: List<PendingCheck>,
        initialGate: PrivacyGateOutcome,
    ): Triple<List<PendingCheck>, PrivacyGateOutcome, List<String>> {
        val blockedIdSet = initialGate.report.blockedCheckIds.toSet()
        val blockedChecks = originalChecks.filter { it.id in blockedIdSet }
        if (blockedChecks.isEmpty()) {
            return Triple(originalChecks, initialGate, emptyList())
        }

        val blockReasonsById = blockedIdSet.associateWith { cid ->
            initialGate.report.violations
                .filter { it.checkId == cid }
                .map { "${it.rule}: ${it.detail}" }
                .distinct()
        }

        var rawRewrite: String? = null
        runCatching {
            localLlmEngine.generateConstrainedStream(
                prompt = OfflineFirstContracts.buildPrivacyQueryRewriteUserPayload(
                    originalUserPrompt = userPrompt,
                    blockedChecks = blockedChecks,
                    blockReasonsById = blockReasonsById,
                ),
                systemPrompt = OfflineFirstContracts.PRIVACY_QUERY_REWRITE_SYSTEM_PROMPT,
                maxTokens = 256,
                jsonSchema = OfflineFirstContracts.PRIVACY_QUERY_REWRITE_JSON_SCHEMA,
                disableThinking = true,
            ).collect { event ->
                if (event is LocalStreamEvent.Completed) {
                    rawRewrite = event.fullText
                }
            }
        }

        val rewriteText = rawRewrite?.takeIf { it.isNotBlank() }
            ?: return Triple(originalChecks, initialGate, emptyList())

        val rewrites = OfflineFirstContracts.parsePrivacyQueryRewriteResponse(rewriteText)
        val rewrittenIds = mutableListOf<String>()
        val updatedChecks = originalChecks.map { check ->
            if (check.id !in blockedIdSet) return@map check
            val candidateQuery = rewrites[check.id]
            if (candidateQuery.isNullOrBlank() || candidateQuery == check.query) return@map check
            val candidateCheck = check.copy(query = candidateQuery)
            val reGate = OfflinePrivacyGate.gatePendingChecks(
                pendingChecks = listOf(candidateCheck),
                userPrompt = userPrompt,
            )
            if (reGate.allowedChecks.size == 1) {
                rewrittenIds.add(check.id)
                candidateCheck
            } else {
                check
            }
        }

        if (rewrittenIds.isEmpty()) {
            return Triple(originalChecks, initialGate, emptyList())
        }
        return Triple(
            updatedChecks,
            OfflinePrivacyGate.gatePendingChecks(updatedChecks, userPrompt),
            rewrittenIds,
        )
    }

    private fun scoreWithCalibrator(
        draft: OfflineDraftResponse,
        userPrompt: String,
        maxEntropy: Double?,
        prefix8Entropy: Double?,
    ): CalibrationDecision {
        val calibrator = calibratorProvider()
        if (calibrator != null) {
            return calibrator.scoreDraft(
                draft = draft,
                userPrompt = userPrompt,
                maxEntropy = maxEntropy,
                prefix8Entropy = prefix8Entropy,
            )
        }
        val prob = draft.offlineUncertainty.coerceIn(0.0, 1.0)
        val action = when {
            prob >= 0.65 || draft.pendingChecks.isNotEmpty() -> "defer_to_checks"
            prob >= 0.25 -> "background_verify"
            else -> "accept_offline"
        }
        return CalibrationDecision(
            rawProbability = prob,
            calibratedProbability = prob,
            action = action,
            latencyMs = 0.0,
        )
    }

    companion object {
        /**
         * Incrementally extracts and unescapes the string value of [fieldName] from an
         * in-progress JSON object buffer so the UI can stream clean prose live while GBNF
         * JSON decoding is still running.
         */
        internal fun extractPartialJsonStringField(rawJson: String, fieldName: String): String? {
            val keyToken = "\"$fieldName\""
            val keyIdx = rawJson.indexOf(keyToken)
            if (keyIdx < 0) return null
            var i = keyIdx + keyToken.length
            val n = rawJson.length
            while (i < n && rawJson[i].isWhitespace()) i += 1
            if (i >= n || rawJson[i] != ':') return null
            i += 1
            while (i < n && rawJson[i].isWhitespace()) i += 1
            if (i >= n || rawJson[i] != '"') return null
            i += 1

            val out = StringBuilder()
            while (i < n) {
                val ch = rawJson[i]
                if (ch == '"') break
                if (ch == '\\') {
                    if (i + 1 >= n) break
                    when (val esc = rawJson[i + 1]) {
                        '"' -> { out.append('"'); i += 2 }
                        '\\' -> { out.append('\\'); i += 2 }
                        '/' -> { out.append('/'); i += 2 }
                        'n' -> { out.append('\n'); i += 2 }
                        'r' -> { out.append('\r'); i += 2 }
                        't' -> { out.append('\t'); i += 2 }
                        'b' -> { out.append('\b'); i += 2 }
                        'f' -> { out.append('\u000C'); i += 2 }
                        'u' -> {
                            if (i + 6 > n) break
                            val code = rawJson.substring(i + 2, i + 6).toIntOrNull(16)
                            if (code != null) out.append(code.toChar())
                            i += 6
                        }
                        else -> { out.append(esc); i += 2 }
                    }
                } else {
                    out.append(ch)
                    i += 1
                }
            }
            return out.toString()
        }
    }
}
