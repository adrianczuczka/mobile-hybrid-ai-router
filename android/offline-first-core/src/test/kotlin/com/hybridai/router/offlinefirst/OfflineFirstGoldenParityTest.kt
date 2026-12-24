package com.hybridai.router.offlinefirst

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs

class OfflineFirstGoldenParityTest {

    @Serializable
    private data class GoldenDraftVector(
        val name: String,
        @SerialName("user_prompt") val userPrompt: String,
        @SerialName("raw_output") val rawOutput: String,
        @SerialName("expected_valid") val expectedValid: Boolean,
        @SerialName("expected_stripped_think") val expectedStrippedThink: Boolean,
        @SerialName("expected_fenced") val expectedFenced: Boolean,
        @SerialName("max_entropy") val maxEntropy: Double? = null,
        @SerialName("prefix8_entropy") val prefix8Entropy: Double? = null,
        @SerialName("expected_calibrated_prob") val expectedCalibratedProb: Double? = null,
        @SerialName("expected_action") val expectedAction: String? = null,
    )

    @Serializable
    private data class GoldenPrivacyCheck(
        val id: String,
        val query: String,
    )

    @Serializable
    private data class GoldenPrivacyVector(
        val name: String,
        @SerialName("user_prompt") val userPrompt: String,
        val checks: List<GoldenPrivacyCheck>,
        @SerialName("expected_allowed_ids") val expectedAllowedIds: List<String>,
        @SerialName("expected_blocked_ids") val expectedBlockedIds: List<String>,
        @SerialName("expected_candidates") val expectedCandidates: List<String>,
    )

    @Serializable
    private data class GoldenReconcileVector(
        val name: String,
        @SerialName("expected_check_ids") val expectedCheckIds: List<String>,
        @SerialName("raw_output") val rawOutput: String,
        @SerialName("expected_valid") val expectedValid: Boolean,
    )

    @Serializable
    private data class GoldenVectorSuite(
        @SerialName("schema_version") val schemaVersion: String,
        @SerialName("calibrator_file") val calibratorFile: String,
        @SerialName("draft_vectors") val draftVectors: List<GoldenDraftVector>,
        @SerialName("privacy_vectors") val privacyVectors: List<GoldenPrivacyVector>,
        @SerialName("reconcile_vectors") val reconcileVectors: List<GoldenReconcileVector>,
    )

    private val json = Json { ignoreUnknownKeys = true }

    private fun sharedDir(): File {
        val candidates = listOf(
            File("../../shared/offline_first"),
            File("../shared/offline_first"),
            File("shared/offline_first"),
        )
        return candidates.firstOrNull { it.isDirectory }
            ?: error("Could not locate shared/offline_first from ${File(".").absolutePath}")
    }

    @Test
    fun `draft validation and calibrator match Python golden vectors within 1e-12`() {
        val dir = sharedDir()
        val suite = json.decodeFromString(
            GoldenVectorSuite.serializer(),
            File(dir, "golden_vectors_v1.json").readText(),
        )
        val calibrator = OfflineUncertaintyCalibrator.fromJsonText(
            File(dir, suite.calibratorFile).readText(),
        )

        var maxDelta = 0.0
        for (vec in suite.draftVectors) {
            val res = OfflineFirstContracts.validateOfflineDraft(vec.rawOutput)
            assertEquals("valid mismatch on ${vec.name}", vec.expectedValid, res.isValid)
            assertEquals("think strip mismatch on ${vec.name}", vec.expectedStrippedThink, res.strippedThinkingWrapper)
            assertEquals("fence mismatch on ${vec.name}", vec.expectedFenced, res.usedMarkdownFence)

            if (vec.expectedValid && vec.expectedCalibratedProb != null) {
                val parsed = requireNotNull(res.parsed)
                // Warm up JVM JIT and Regex compilation, then verify steady-state < 1 ms mean latency
                repeat(50) {
                    calibrator.scoreDraft(
                        draft = parsed,
                        userPrompt = vec.userPrompt,
                        maxEntropy = vec.maxEntropy,
                        prefix8Entropy = vec.prefix8Entropy,
                    )
                }
                var totalMs = 0.0
                var dec = calibrator.scoreDraft(
                    draft = parsed,
                    userPrompt = vec.userPrompt,
                    maxEntropy = vec.maxEntropy,
                    prefix8Entropy = vec.prefix8Entropy,
                )
                repeat(100) {
                    dec = calibrator.scoreDraft(
                        draft = parsed,
                        userPrompt = vec.userPrompt,
                        maxEntropy = vec.maxEntropy,
                        prefix8Entropy = vec.prefix8Entropy,
                    )
                    totalMs += dec.latencyMs
                }
                val meanMs = totalMs / 100.0
                val delta = abs(dec.calibratedProbability - vec.expectedCalibratedProb)
                maxDelta = maxOf(maxDelta, delta)
                assertTrue(
                    "Calibrator parity exceeded 1e-12 on ${vec.name}: kotlin=${dec.calibratedProbability}, py=${vec.expectedCalibratedProb}, delta=$delta",
                    delta <= 1e-12,
                )
                assertEquals("action mismatch on ${vec.name}", vec.expectedAction, dec.action)
                assertTrue(
                    "Calibrator steady-state mean latency should stay < 1.0 ms (was ${meanMs}ms)",
                    meanMs < 1.0,
                )
            }
        }
        assertTrue("Expected at least 4 calibrated draft vectors", suite.draftVectors.count { it.expectedValid } >= 4)
        assertTrue("Max delta $maxDelta must be <= 1e-12", maxDelta <= 1e-12)
    }

    @Test
    fun `privacy gate and open-vocab extractor match Python golden vectors`() {
        val dir = sharedDir()
        val suite = json.decodeFromString(
            GoldenVectorSuite.serializer(),
            File(dir, "golden_vectors_v1.json").readText(),
        )

        for (vec in suite.privacyVectors) {
            val checks = vec.checks.map {
                PendingCheck(
                    id = it.id,
                    query = it.query,
                    checkType = "live_fact",
                    invalidationScope = "slot_fill",
                    modelUncertainty = 0.9,
                )
            }
            val outcome = OfflinePrivacyGate.gatePendingChecks(checks, userPrompt = vec.userPrompt)
            assertEquals(
                "allowed IDs mismatch on ${vec.name}",
                vec.expectedAllowedIds,
                outcome.allowedChecks.map { it.id },
            )
            assertEquals(
                "blocked IDs mismatch on ${vec.name}",
                vec.expectedBlockedIds,
                outcome.report.blockedCheckIds,
            )
            val candidates = OfflinePrivacyGate.extractPromptPrivateCandidates(vec.userPrompt)
            assertEquals(
                "extracted candidates mismatch on ${vec.name}",
                vec.expectedCandidates.toSet(),
                candidates.toSet(),
            )
        }
    }

    @Test
    fun `reconciliation validation matches Python golden vectors`() {
        val dir = sharedDir()
        val suite = json.decodeFromString(
            GoldenVectorSuite.serializer(),
            File(dir, "golden_vectors_v1.json").readText(),
        )

        for (vec in suite.reconcileVectors) {
            val res = OfflineFirstContracts.validateReconciliation(
                rawOutput = vec.rawOutput,
                expectedCheckIds = vec.expectedCheckIds.toSet(),
            )
            assertEquals("reconcile valid mismatch on ${vec.name}", vec.expectedValid, res.isValid)
        }
    }

    @Test
    fun `line diff captures slot fills and premise rewrites cleanly`() {
        val before = "Hi Dana,\nMeet at Bistro Lumiere tonight.\nStatus: {{check:c1}}"
        val after = "Hi Dana,\nPick another Soho spot – Bistro Lumiere permanently closed."
        val diff = OfflineDiffBuilder.buildLineDiff(before, after)
        assertEquals(DiffLineKind.UNCHANGED, diff.first().kind)
        assertEquals("Hi Dana,", diff.first().text)
        assertTrue(diff.any { it.kind == DiffLineKind.REMOVED && "Bistro Lumiere tonight" in it.text })
        assertTrue(diff.any { it.kind == DiffLineKind.ADDED && "permanently closed" in it.text })
    }

    @Test
    fun `repairReconciliationOutput fixes leftover placeholders while keeping validateReconciliation strict`() {
        val broken = """
            {
              "schema_version": "1.0",
              "status": "partially_resolved",
              "updated_markdown": "As of my offline knowledge, React Native 0.76 is recent; verifying online: {{check:c1}}.",
              "changes": [{
                "check_id": "c1",
                "outcome": "premise_invalidated",
                "summary": "Retrieved snippet did not contain the version.",
                "source_urls": ["https://en.wikipedia.org/wiki/React_Native"]
              }],
              "unresolved_check_ids": []
            }
        """.trimIndent()

        val strictRes = OfflineFirstContracts.validateReconciliation(broken, setOf("c1"))
        assertTrue(!strictRes.isValid)

        val repaired = OfflineFirstContracts.repairReconciliationOutput(broken, setOf("c1"))
        assertTrue(repaired.repaired)
        assertTrue(repaired.validation.isValid)
        assertEquals("partially_resolved", repaired.validation.parsed?.status)
        assertEquals(emptyList<ReconciliationChange>(), repaired.validation.parsed?.changes)
        assertEquals(listOf("c1"), repaired.validation.parsed?.unresolvedCheckIds)

        val rewrites = OfflineFirstContracts.parsePrivacyQueryRewriteResponse(
            """{"rewrites":[{"id":"c1","query":"current ECB deposit facility rate"},{"id":"bad","query":"ignored"}]}""",
        )
        assertEquals(mapOf("c1" to "current ECB deposit facility rate"), rewrites)
    }

    @Test
    fun `mixed_memory_and_checks allows provisional baseline prose while deferred_to_checks repairs missing placeholder`() {
        val provisional = """
            {
              "schema_version": "1.0",
              "answer_grounding": "mixed_memory_and_checks",
              "offline_uncertainty": 0.92,
              "pending_checks": [
                {
                  "id": "c1",
                  "query": "latest stable Kotlin version",
                  "check_type": "version_or_api",
                  "invalidation_scope": "slot_fill",
                  "model_uncertainty": 0.92
                }
              ],
              "draft_markdown": "As of my offline knowledge, Kotlin 2.1 is the latest release I know, though I'll need to check online to be sure."
            }
        """.trimIndent()
        assertTrue(OfflineFirstContracts.validateOfflineDraft(provisional).isValid)

        val deferredMissingPlaceholder = """
            {
              "schema_version": "1.0",
              "draft_markdown": "Checking the current ECB deposit rate once online.",
              "answer_grounding": "deferred_to_checks",
              "offline_uncertainty": 0.92,
              "pending_checks": [
                {
                  "id": "c1",
                  "query": "current ECB deposit facility rate",
                  "check_type": "live_fact",
                  "invalidation_scope": "slot_fill",
                  "model_uncertainty": 0.92
                }
              ]
            }
        """.trimIndent()
        assertTrue(!OfflineFirstContracts.validateOfflineDraft(deferredMissingPlaceholder).isValid)

        val repaired = OfflineFirstContracts.repairOfflineDraftOutput(deferredMissingPlaceholder)
        assertTrue(repaired.repaired)
        assertTrue(repaired.validation.isValid)
        assertTrue(repaired.validation.parsed?.draftMarkdown?.contains("{{check:c1}}") == true)
    }
}
