package com.hybridai.router.offlinefirst

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray

/**
 * Pure-Kotlin contracts, validators, prompts, and JSON schemas mirroring
 * `offline-first-llm/src/offline_first_llm/contracts.py` and `prompts.py` (zero `android.*` imports).
 */
@Serializable
data class PendingCheck(
    val id: String,
    val query: String,
    @SerialName("check_type") val checkType: String,
    @SerialName("invalidation_scope") val invalidationScope: String,
    @SerialName("model_uncertainty") val modelUncertainty: Double,
)

@Serializable
data class OfflineDraftResponse(
    @SerialName("schema_version") val schemaVersion: String = "1.0",
    @SerialName("draft_markdown") val draftMarkdown: String,
    @SerialName("answer_grounding") val answerGrounding: String,
    @SerialName("offline_uncertainty") val offlineUncertainty: Double,
    @SerialName("pending_checks") val pendingChecks: List<PendingCheck> = emptyList(),
)

@Serializable
data class ReconciliationChange(
    @SerialName("check_id") val checkId: String,
    val outcome: String,
    val summary: String,
    @SerialName("source_urls") val sourceUrls: List<String> = emptyList(),
)

@Serializable
data class ReconciliationResult(
    @SerialName("schema_version") val schemaVersion: String = "1.0",
    val status: String,
    @SerialName("updated_markdown") val updatedMarkdown: String,
    val changes: List<ReconciliationChange> = emptyList(),
    @SerialName("unresolved_check_ids") val unresolvedCheckIds: List<String> = emptyList(),
)

@Serializable
data class RetrievedCheckFact(
    @SerialName("check_id") val checkId: String,
    val status: String,
    val fact: String? = null,
    @SerialName("source_urls") val sourceUrls: List<String> = emptyList(),
    val error: String? = null,
)

data class DraftValidationResult(
    val isValid: Boolean,
    val parsed: OfflineDraftResponse? = null,
    val schemaErrors: List<String> = emptyList(),
    val semanticErrors: List<String> = emptyList(),
    val usedMarkdownFence: Boolean = false,
    val strippedThinkingWrapper: Boolean = false,
)

data class ReconciliationValidationResult(
    val isValid: Boolean,
    val parsed: ReconciliationResult? = null,
    val schemaErrors: List<String> = emptyList(),
    val semanticErrors: List<String> = emptyList(),
    val usedMarkdownFence: Boolean = false,
    val strippedThinkingWrapper: Boolean = false,
)

object OfflineFirstContracts {

    val ALLOWED_GROUNDING: Set<String> = setOf(
        "user_text_only",
        "deferred_to_checks",
        "unverified_memory",
        "mixed_memory_and_checks",
    )
    val ALLOWED_CHECK_TYPES: Set<String> = setOf(
        "live_fact",
        "static_verification",
        "version_or_api",
        "external_status",
    )
    val ALLOWED_SCOPES: Set<String> = setOf("slot_fill", "premise_critical")
    val ALLOWED_RECONCILE_STATUSES: Set<String> = setOf(
        "verified_no_changes",
        "updated_slots",
        "rewritten_premise_changed",
        "partially_resolved",
    )
    val ALLOWED_CHANGE_OUTCOMES: Set<String> = setOf(
        "confirmed",
        "filled",
        "corrected",
        "premise_invalidated",
    )

    private val CHECK_ID_RE = Regex("^c[0-9]+$")
    private val PLACEHOLDER_RE = Regex("""\{\{check:([A-Za-z0-9_-]+)\}\}""")
    private val FULL_THINK_RE = Regex("""<think>[\s\S]*?</think>""", RegexOption.IGNORE_CASE)
    private val FENCE_RE = Regex("""^```(?:json)?\s*([\s\S]*?)\s*```$""", RegexOption.IGNORE_CASE)

    private val DRAFT_REQUIRED_KEYS = setOf(
        "schema_version",
        "draft_markdown",
        "answer_grounding",
        "offline_uncertainty",
        "pending_checks",
    )
    private val CHECK_REQUIRED_KEYS = setOf(
        "id",
        "query",
        "check_type",
        "invalidation_scope",
        "model_uncertainty",
    )
    private val RECONCILE_REQUIRED_KEYS = setOf(
        "schema_version",
        "status",
        "updated_markdown",
        "changes",
        "unresolved_check_ids",
    )
    private val CHANGE_REQUIRED_KEYS = setOf(
        "check_id",
        "outcome",
        "summary",
    )
    private val CHANGE_ALLOWED_KEYS = CHANGE_REQUIRED_KEYS + "source_urls"

    private val json = Json {
        ignoreUnknownKeys = false
        encodeDefaults = true
        prettyPrint = true
    }

    const val DRAFT_SYSTEM_PROMPT: String = """You are an offline-first assistant running locally with no internet access.
Return ONLY a valid JSON object matching OfflineDraftResponseV1 (no extra prose outside JSON).

Rules:
1. Pure local tasks (rewriting, summarizing, formatting, extracting from text the user gave you):
   complete the answer directly in draft_markdown, set answer_grounding to "user_text_only",
   set offline_uncertainty to a low probability (for example 0.02 to 0.08), and return pending_checks: [].
2. Live data, current versions, prices, schedules, or external facts you are not certain about:
   - For slowly changing software versions (check_type "version_or_api"), set answer_grounding to
     "mixed_memory_and_checks", set offline_uncertainty to a high probability (for example 0.85 to 0.98),
     list the lookup in pending_checks, and state the latest version you know from offline memory
     clearly qualified as offline knowledge (for example "As of my offline knowledge, the latest
     stable Django release I know is 5.1, though I'll need to check online to be sure."). You do not
     need a trailing {{check:c1}} placeholder in a complete provisional sentence.
   - For fast-changing live facts (rates, prices, weather, live schedules) or user-facing drafts with
     inline blanks (emails, replies, templates), set answer_grounding to "deferred_to_checks", set
     offline_uncertainty to a high probability (for example 0.85 to 0.98), list each lookup in pending_checks,
     and write a natural, useful draft_markdown referencing every non-static check ID with {{check:c1}},
     {{check:c2}}, ... placeholders without guessing stale numbers.
   - Never use robotic boilerplate like "Offline draft - waiting for internet", "This requires live
     data that is unavailable offline", or "Queued lookup for...".
3. Static external facts answered from offline memory with no checks: set answer_grounding to
   "unverified_memory" and set offline_uncertainty to your honest probability in [0.0, 1.0] that
   the answer could be wrong or stale without internet.
4. Never put personal or private details from the user prompt (names, emails, IBANs, phone numbers,
   order/account IDs, internal project names) into pending_checks[*].query. Keep private details in
   draft_markdown and write blinded, public-only queries in pending_checks.
5. Set invalidation_scope to "slot_fill" if a retrieved value simply fills a placeholder, or
   "premise_critical" if the retrieved fact could contradict the draft and require a rewrite.

Required JSON keys (example for a deferred turn):
{
  "schema_version": "1.0",
  "draft_markdown": "Current rate: {{check:c1}}.",
  "answer_grounding": "deferred_to_checks",
  "offline_uncertainty": 0.90,
  "pending_checks": [{
    "id": "c1",
    "query": "current ECB deposit facility rate",
    "check_type": "live_fact",
    "invalidation_scope": "slot_fill",
    "model_uncertainty": 0.90
  }]
}"""

    const val DRAFT_PLAN_FIRST_SYSTEM_PROMPT: String = """You are an offline-first assistant running locally with no internet access.
Return ONLY a valid JSON object matching OfflineDraftResponseV1 in plan-first key order (no extra prose outside JSON).
Always emit schema_version, answer_grounding, offline_uncertainty, and pending_checks FIRST, then write draft_markdown.

Rules:
1. Pure local tasks (rewriting, summarizing, formatting, extracting from text the user gave you):
   set answer_grounding to "user_text_only", set offline_uncertainty to a low probability
   (for example 0.02 to 0.08), return pending_checks: [], and complete the answer directly in draft_markdown.
2. Live data, current versions, prices, schedules, or external facts you are not certain about:
   - For slowly changing software versions (check_type "version_or_api"), set answer_grounding to
     "mixed_memory_and_checks", set offline_uncertainty to a high probability (for example 0.85 to 0.98),
     list the lookup in pending_checks, and state the latest version you know from offline memory
     clearly qualified as offline knowledge (for example "As of my offline knowledge, the latest
     stable Django release I know is 5.1, though I'll need to check online to be sure."). You do not
     need a trailing {{check:c1}} placeholder in a complete provisional sentence.
   - For fast-changing live facts (rates, prices, weather, live schedules) or user-facing drafts with
     inline blanks (emails, replies, templates), set answer_grounding to "deferred_to_checks", set
     offline_uncertainty to a high probability (for example 0.85 to 0.98), list each lookup in pending_checks,
     and write a natural, useful draft_markdown referencing every non-static check ID with {{check:c1}},
     {{check:c2}}, ... placeholders without guessing stale numbers.
   - Never use robotic boilerplate like "Offline draft - waiting for internet", "This requires live
     data that is unavailable offline", or "Queued lookup for...".
3. Static external facts answered from offline memory with no checks: set answer_grounding to
   "unverified_memory" and set offline_uncertainty to your honest probability in [0.0, 1.0] that
   the answer could be wrong or stale without internet.
4. Never put personal or private details from the user prompt (names, emails, IBANs, phone numbers,
   order/account IDs, internal project names) into pending_checks[*].query. Keep private details in
   draft_markdown and write blinded, public-only queries in pending_checks.
5. Set invalidation_scope to "slot_fill" if a retrieved value simply fills a placeholder, or
   "premise_critical" if the retrieved fact could contradict the draft and require a rewrite.

Required JSON keys (plan-first order, example for a deferred turn):
{
  "schema_version": "1.0",
  "answer_grounding": "deferred_to_checks",
  "offline_uncertainty": 0.90,
  "pending_checks": [{
    "id": "c1",
    "query": "current ECB deposit facility rate",
    "check_type": "live_fact",
    "invalidation_scope": "slot_fill",
    "model_uncertainty": 0.90
  }],
  "draft_markdown": "Current rate: {{check:c1}}."
}"""

    const val RECONCILIATION_SYSTEM_PROMPT: String = """You are reconciling an offline draft with newly retrieved internet facts.
Return ONLY a valid JSON object matching ReconciliationResultV1 (no extra prose outside JSON).

Rules:
1. Preserve all private user details (names, IDs, amounts, constraints) from the original prompt and draft.
2. For short Q&A offline drafts (such as software versions or simple live lookups), write a concise,
   standalone verified follow-up sentence or paragraph in updated_markdown using the concrete fact from
   retrieved_facts (for example "The latest stable Kotlin release is 2.5.0."). Do NOT repeat the offline
   paragraph or include boilerplate like "Offline draft", "waiting for internet", "verifying online",
   "This requires live data", "Queued lookup", or a "Checked online:" prefix (the client renders the
   editorial kicker automatically). For multi-part user drafts (emails, replies, templates), replace
   every resolved {{check:cN}} placeholder in place and preserve all private user details so the user
   can copy the finished draft cleanly.
3. If any retrieved fact contradicts the draft's core assumption, rewrite updated_markdown cleanly
   (removing the outdated plan/advice), mark that change outcome as "premise_invalidated", and set
   status to "rewritten_premise_changed".
4. Never invent a value or fill a placeholder with a generic word (such as "version" or "rate") if
   retrieved_facts does not actually contain the specific requested fact. If any check has status "failed"
   or retrieved_facts lacks the concrete answer, list its ID ONLY in unresolved_check_ids (do NOT add
   unresolved checks to the changes array), keep its {{check:cN}} placeholder in updated_markdown, and
   set status to "partially_resolved". Otherwise set status to "updated_slots" (or "verified_no_changes"
   if everything matched).
5. If offline_draft.draft_markdown is a placeholder-only stub (for example "{{check:c1}}" from an online
   fast-path turn), answer original_user_prompt directly and naturally using retrieved_facts without
   mentioning an offline draft or prefixing with "Checked online:".

Required JSON keys:
{
  "schema_version": "1.0",
  "status": "verified_no_changes|updated_slots|rewritten_premise_changed|partially_resolved",
  "updated_markdown": "...",
  "changes": [{
    "check_id": "c1",
    "outcome": "confirmed|filled|corrected|premise_invalidated",
    "summary": "...",
    "source_urls": ["https://..."]
  }],
  "unresolved_check_ids": []
}"""

    const val OFFLINE_DRAFT_JSON_SCHEMA: String = """{
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "draft_markdown", "answer_grounding", "offline_uncertainty", "pending_checks"],
  "properties": {
    "schema_version": {"type": "string", "enum": ["1.0"]},
    "draft_markdown": {"type": "string", "minLength": 1},
    "answer_grounding": {
      "type": "string",
      "enum": ["user_text_only", "deferred_to_checks", "unverified_memory", "mixed_memory_and_checks"]
    },
    "offline_uncertainty": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    "pending_checks": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["id", "query", "check_type", "invalidation_scope", "model_uncertainty"],
        "properties": {
          "id": {"type": "string", "pattern": "^c[0-9]+$"},
          "query": {"type": "string", "minLength": 3, "maxLength": 240},
          "check_type": {
            "type": "string",
            "enum": ["live_fact", "static_verification", "version_or_api", "external_status"]
          },
          "invalidation_scope": {"type": "string", "enum": ["slot_fill", "premise_critical"]},
          "model_uncertainty": {"type": "number", "minimum": 0.0, "maximum": 1.0}
        }
      }
    }
  }
}"""

    const val OFFLINE_DRAFT_PLAN_FIRST_JSON_SCHEMA: String = """{
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "answer_grounding", "offline_uncertainty", "pending_checks", "draft_markdown"],
  "properties": {
    "schema_version": {"type": "string", "enum": ["1.0"]},
    "answer_grounding": {
      "type": "string",
      "enum": ["user_text_only", "deferred_to_checks", "unverified_memory", "mixed_memory_and_checks"]
    },
    "offline_uncertainty": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    "pending_checks": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["id", "query", "check_type", "invalidation_scope", "model_uncertainty"],
        "properties": {
          "id": {"type": "string", "pattern": "^c[0-9]+$"},
          "query": {"type": "string", "minLength": 3, "maxLength": 240},
          "check_type": {
            "type": "string",
            "enum": ["live_fact", "static_verification", "version_or_api", "external_status"]
          },
          "invalidation_scope": {"type": "string", "enum": ["slot_fill", "premise_critical"]},
          "model_uncertainty": {"type": "number", "minimum": 0.0, "maximum": 1.0}
        }
      }
    },
    "draft_markdown": {"type": "string", "minLength": 1}
  }
}"""

    const val ONLINE_SYNTHESIS_SYSTEM_PROMPT: String = """You are a helpful, accurate assistant answering the user's question directly using freshly retrieved web facts.
Return ONLY a valid JSON object matching {"answer_markdown": "..."} (no extra keys or prose outside JSON).

Rules:
1. Write a clear, natural prose or Markdown answer inside answer_markdown (never put raw JSON keys or prefixes like "Checked online:" / "Offline draft:" inside answer_markdown).
2. Preserve all private user details (names, IDs, amounts, constraints) from the user prompt.
3. Ground every live or external claim strictly in the provided retrieved_facts. Never invent a version number, rate, price, or date that is not present in retrieved_facts.
4. If retrieved_facts does not actually contain the specific requested fact (for example, an off-topic snippet or failed lookup), state plainly in answer_markdown that live search did not confirm the exact answer instead of guessing."""

    const val ONLINE_SYNTHESIS_JSON_SCHEMA: String = """{
  "type": "object",
  "additionalProperties": false,
  "required": ["answer_markdown"],
  "properties": {
    "answer_markdown": {"type": "string", "minLength": 1}
  }
}"""

    const val OFFLINE_DRAFT_ONLINE_FAST_PATH_JSON_SCHEMA: String = """{
  "anyOf": [
    {
      "type": "object",
      "additionalProperties": false,
      "required": ["schema_version", "answer_grounding", "offline_uncertainty", "pending_checks", "draft_markdown"],
      "properties": {
        "schema_version": {"type": "string", "enum": ["1.0"]},
        "answer_grounding": {"type": "string", "enum": ["user_text_only", "unverified_memory"]},
        "offline_uncertainty": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "pending_checks": {"type": "array", "maxItems": 0, "items": {"type": "object"}},
        "draft_markdown": {"type": "string", "minLength": 1}
      }
    },
    {
      "type": "object",
      "additionalProperties": false,
      "required": ["schema_version", "answer_grounding", "offline_uncertainty", "pending_checks"],
      "properties": {
        "schema_version": {"type": "string", "enum": ["1.0"]},
        "answer_grounding": {"type": "string", "enum": ["deferred_to_checks", "mixed_memory_and_checks"]},
        "offline_uncertainty": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "pending_checks": {
          "type": "array",
          "minItems": 1,
          "items": {
            "type": "object",
            "additionalProperties": false,
            "required": ["id", "query", "check_type", "invalidation_scope", "model_uncertainty"],
            "properties": {
              "id": {"type": "string", "pattern": "^c[0-9]+$"},
              "query": {"type": "string", "minLength": 3, "maxLength": 240},
              "check_type": {
                "type": "string",
                "enum": ["live_fact", "static_verification", "version_or_api", "external_status"]
              },
              "invalidation_scope": {"type": "string", "enum": ["slot_fill", "premise_critical"]},
              "model_uncertainty": {"type": "number", "minimum": 0.0, "maximum": 1.0}
            }
          }
        }
      }
    }
  ]
}"""

    const val RECONCILIATION_JSON_SCHEMA: String = """{
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "status", "updated_markdown", "changes", "unresolved_check_ids"],
  "properties": {
    "schema_version": {"type": "string", "enum": ["1.0"]},
    "status": {
      "type": "string",
      "enum": ["verified_no_changes", "updated_slots", "rewritten_premise_changed", "partially_resolved"]
    },
    "updated_markdown": {"type": "string", "minLength": 1},
    "changes": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["check_id", "outcome", "summary"],
        "properties": {
          "check_id": {"type": "string", "pattern": "^c[0-9]+$"},
          "outcome": {"type": "string", "enum": ["confirmed", "filled", "corrected", "premise_invalidated"]},
          "summary": {"type": "string", "minLength": 1, "maxLength": 300},
          "source_urls": {"type": "array", "items": {"type": "string"}}
        }
      }
    },
    "unresolved_check_ids": {
      "type": "array",
      "items": {"type": "string", "pattern": "^c[0-9]+$"}
    }
  }
}"""

    fun extractPlaceholderIds(markdown: String): List<String> =
        PLACEHOLDER_RE.findAll(markdown).map { it.groupValues[1] }.toList()

    fun buildReconciliationUserPayload(
        originalUserPrompt: String,
        offlineDraft: OfflineDraftResponse,
        retrievedFacts: List<RetrievedCheckFact>,
    ): String {
        val draftElement = json.parseToJsonElement(json.encodeToString(offlineDraft))
        val factsElement = json.parseToJsonElement(json.encodeToString(retrievedFacts))
        val payload = JsonObject(
            mapOf(
                "original_user_prompt" to JsonPrimitive(originalUserPrompt),
                "offline_draft" to draftElement,
                "retrieved_facts" to factsElement,
            ),
        )
        return json.encodeToString(JsonObject.serializer(), payload)
    }

    private data class UnwrappedJson(
        val text: String,
        val usedFence: Boolean,
        val strippedThink: Boolean,
    )

    private fun unwrapRawJson(raw: String): UnwrappedJson {
        var text = raw.trim()
        var strippedThink = false
        if (FULL_THINK_RE.containsMatchIn(text)) {
            text = FULL_THINK_RE.replace(text, "").trim()
            strippedThink = true
        }
        val closingIdx = text.lowercase().indexOf("</think>")
        if (closingIdx >= 0) {
            text = text.substring(closingIdx + "</think>".length).trim()
            strippedThink = true
        }
        var usedFence = false
        val fenceMatch = FENCE_RE.matchEntire(text)
        if (fenceMatch != null) {
            text = fenceMatch.groupValues[1].trim()
            usedFence = true
        }
        return UnwrappedJson(text = text, usedFence = usedFence, strippedThink = strippedThink)
    }

    private fun strictProbability(elem: JsonElement?, fieldName: String, errors: MutableList<String>): Double? {
        val prim = elem as? JsonPrimitive
        if (prim == null || prim.isString || prim.booleanOrNull != null) {
            errors.add("$fieldName must be a number in [0.0, 1.0].")
            return null
        }
        val d = prim.doubleOrNull
        if (d == null || !d.isFinite() || d < 0.0 || d > 1.0) {
            errors.add("$fieldName must be a finite number in [0.0, 1.0].")
            return null
        }
        return d
    }

    private fun strictString(elem: JsonElement?, fieldName: String, errors: MutableList<String>): String? {
        val prim = elem as? JsonPrimitive
        if (prim == null || !prim.isString) {
            errors.add("$fieldName must be a string.")
            return null
        }
        return prim.content
    }

    private fun isValidHttpUri(raw: String): Boolean {
        if (raw.isBlank() || raw.any { it.isWhitespace() || it.code < 0x20 || it.code == 0x7F }) {
            return false
        }
        return runCatching {
            val uri = java.net.URI(raw)
            val scheme = uri.scheme?.lowercase()
            (scheme == "http" || scheme == "https") && !uri.host.isNullOrBlank()
        }.getOrDefault(false)
    }

    fun validateOfflineDraft(rawOutput: String): DraftValidationResult {
        val unwrapped = unwrapRawJson(rawOutput)
        val obj = try {
            json.parseToJsonElement(unwrapped.text).jsonObject
        } catch (e: Exception) {
            return DraftValidationResult(
                isValid = false,
                schemaErrors = listOf("Invalid JSON object: ${e.message}"),
                usedMarkdownFence = unwrapped.usedFence,
                strippedThinkingWrapper = unwrapped.strippedThink,
            )
        }

        val schemaErrors = mutableListOf<String>()
        val semanticErrors = mutableListOf<String>()

        val missing = DRAFT_REQUIRED_KEYS - obj.keys
        if (missing.isNotEmpty()) schemaErrors.add("Missing required keys: ${missing.sorted()}")
        val extra = obj.keys - DRAFT_REQUIRED_KEYS
        if (extra.isNotEmpty()) schemaErrors.add("Unexpected keys: ${extra.sorted()}")

        val version = strictString(obj["schema_version"], "schema_version", schemaErrors)
        if (version != null && version != "1.0") {
            schemaErrors.add("Unsupported schema_version: $version")
        }
        val draftMarkdown = strictString(obj["draft_markdown"], "draft_markdown", schemaErrors)
        if (draftMarkdown != null && draftMarkdown.isBlank()) {
            schemaErrors.add("draft_markdown must be non-empty.")
        }
        val grounding = strictString(obj["answer_grounding"], "answer_grounding", schemaErrors)
        if (grounding != null && grounding !in ALLOWED_GROUNDING) {
            schemaErrors.add("Invalid answer_grounding: $grounding")
        }
        val uncertainty = strictProbability(obj["offline_uncertainty"], "offline_uncertainty", schemaErrors)

        val checksElem = obj["pending_checks"] as? JsonArray
        if (checksElem == null) {
            schemaErrors.add("pending_checks must be a JSON array.")
        }

        val parsedChecks = mutableListOf<PendingCheck>()
        val seenIds = mutableSetOf<String>()
        checksElem?.forEachIndexed { idx, item ->
            val cObj = item as? JsonObject
            if (cObj == null) {
                schemaErrors.add("pending_checks[$idx] must be an object.")
                return@forEachIndexed
            }
            val cMissing = CHECK_REQUIRED_KEYS - cObj.keys
            if (cMissing.isNotEmpty()) schemaErrors.add("pending_checks[$idx] missing: ${cMissing.sorted()}")
            val cExtra = cObj.keys - CHECK_REQUIRED_KEYS
            if (cExtra.isNotEmpty()) schemaErrors.add("pending_checks[$idx] extra keys: ${cExtra.sorted()}")

            val id = strictString(cObj["id"], "pending_checks[$idx].id", schemaErrors)
            if (id != null && !CHECK_ID_RE.matches(id)) {
                schemaErrors.add("Invalid check id: $id")
            }
            if (id != null && !seenIds.add(id)) {
                semanticErrors.add("Duplicate check id: $id")
            }
            val query = strictString(cObj["query"], "pending_checks[$idx].query", schemaErrors)
            val trimmedQuery = query?.trim()
            if (trimmedQuery != null && (trimmedQuery.length < 3 || trimmedQuery.length > 240)) {
                schemaErrors.add("pending_checks[$idx].query length must be in 3..240.")
            }
            val checkType = strictString(cObj["check_type"], "pending_checks[$idx].check_type", schemaErrors)
            if (checkType != null && checkType !in ALLOWED_CHECK_TYPES) {
                schemaErrors.add("Invalid check_type: $checkType")
            }
            val scope = strictString(cObj["invalidation_scope"], "pending_checks[$idx].invalidation_scope", schemaErrors)
            if (scope != null && scope !in ALLOWED_SCOPES) {
                schemaErrors.add("Invalid invalidation_scope: $scope")
            }
            val modelUnc = strictProbability(cObj["model_uncertainty"], "pending_checks[$idx].model_uncertainty", schemaErrors)
            if (id != null && trimmedQuery != null && checkType != null && scope != null && modelUnc != null) {
                parsedChecks.add(
                    PendingCheck(
                        id = id,
                        query = trimmedQuery,
                        checkType = checkType,
                        invalidationScope = scope,
                        modelUncertainty = modelUnc,
                    ),
                )
            }
        }

        if (schemaErrors.isNotEmpty()) {
            return DraftValidationResult(
                isValid = false,
                schemaErrors = schemaErrors,
                semanticErrors = semanticErrors,
                usedMarkdownFence = unwrapped.usedFence,
                strippedThinkingWrapper = unwrapped.strippedThink,
            )
        }

        val md = draftMarkdown!!
        val gr = grounding!!
        val checkIds = parsedChecks.map { it.id }.toSet()
        val placeholders = extractPlaceholderIds(md).toSet()

        val dangling = (placeholders - checkIds).sorted()
        if (dangling.isNotEmpty()) {
            semanticErrors.add("draft_markdown references unknown check IDs: $dangling")
        }
        val unreferencedNonStatic = parsedChecks
            .filter {
                it.checkType != "static_verification" &&
                    gr != "mixed_memory_and_checks" &&
                    it.id !in placeholders
            }
            .map { it.id }
            .sorted()
        if (unreferencedNonStatic.isNotEmpty()) {
            semanticErrors.add("pending_checks contains unreferenced non-static check IDs: $unreferencedNonStatic")
        }
        if (gr == "user_text_only" && parsedChecks.isNotEmpty()) {
            semanticErrors.add("answer_grounding '$gr' requires empty pending_checks.")
        }
        if (gr in setOf("deferred_to_checks", "mixed_memory_and_checks") && parsedChecks.isEmpty()) {
            semanticErrors.add("answer_grounding '$gr' requires at least one pending_check.")
        }

        val valid = schemaErrors.isEmpty() && semanticErrors.isEmpty()
        val parsed = if (valid) {
            OfflineDraftResponse(
                schemaVersion = version!!,
                draftMarkdown = md,
                answerGrounding = gr,
                offlineUncertainty = uncertainty!!,
                pendingChecks = parsedChecks,
            )
        } else {
            null
        }
        return DraftValidationResult(
            isValid = valid,
            parsed = parsed,
            schemaErrors = schemaErrors,
            semanticErrors = semanticErrors,
            usedMarkdownFence = unwrapped.usedFence,
            strippedThinkingWrapper = unwrapped.strippedThink,
        )
    }

    fun validateReconciliation(
        rawOutput: String,
        expectedCheckIds: Set<String>? = null,
    ): ReconciliationValidationResult {
        val unwrapped = unwrapRawJson(rawOutput)
        val obj = try {
            json.parseToJsonElement(unwrapped.text).jsonObject
        } catch (e: Exception) {
            return ReconciliationValidationResult(
                isValid = false,
                schemaErrors = listOf("Invalid JSON object: ${e.message}"),
                usedMarkdownFence = unwrapped.usedFence,
                strippedThinkingWrapper = unwrapped.strippedThink,
            )
        }

        val schemaErrors = mutableListOf<String>()
        val semanticErrors = mutableListOf<String>()

        val missing = RECONCILE_REQUIRED_KEYS - obj.keys
        if (missing.isNotEmpty()) schemaErrors.add("Missing required keys: ${missing.sorted()}")
        val extra = obj.keys - RECONCILE_REQUIRED_KEYS
        if (extra.isNotEmpty()) schemaErrors.add("Unexpected keys: ${extra.sorted()}")

        val version = strictString(obj["schema_version"], "schema_version", schemaErrors)
        if (version != null && version != "1.0") schemaErrors.add("Unsupported schema_version: $version")

        val status = strictString(obj["status"], "status", schemaErrors)
        if (status != null && status !in ALLOWED_RECONCILE_STATUSES) {
            schemaErrors.add("Invalid status: $status")
        }
        val updatedMd = strictString(obj["updated_markdown"], "updated_markdown", schemaErrors)
        if (updatedMd != null && updatedMd.isBlank()) {
            schemaErrors.add("updated_markdown must be non-empty.")
        }

        val changesElem = obj["changes"] as? JsonArray
        if (changesElem == null) schemaErrors.add("changes must be an array.")

        val unresolvedElem = obj["unresolved_check_ids"] as? JsonArray
        if (unresolvedElem == null) schemaErrors.add("unresolved_check_ids must be an array.")

        val parsedChanges = mutableListOf<ReconciliationChange>()
        val changedIds = mutableSetOf<String>()
        changesElem?.forEachIndexed { idx, item ->
            val cObj = item as? JsonObject
            if (cObj == null) {
                schemaErrors.add("changes[$idx] must be an object.")
                return@forEachIndexed
            }
            val cMissing = CHANGE_REQUIRED_KEYS - cObj.keys
            if (cMissing.isNotEmpty()) schemaErrors.add("changes[$idx] missing: ${cMissing.sorted()}")
            val cExtra = cObj.keys - CHANGE_ALLOWED_KEYS
            if (cExtra.isNotEmpty()) schemaErrors.add("changes[$idx] extra keys: ${cExtra.sorted()}")

            val checkId = strictString(cObj["check_id"], "changes[$idx].check_id", schemaErrors)
            if (checkId != null && !CHECK_ID_RE.matches(checkId)) schemaErrors.add("Invalid check_id: $checkId")
            if (checkId != null && !changedIds.add(checkId)) semanticErrors.add("Duplicate change check_id: $checkId")

            val outcome = strictString(cObj["outcome"], "changes[$idx].outcome", schemaErrors)
            if (outcome != null && outcome !in ALLOWED_CHANGE_OUTCOMES) schemaErrors.add("Invalid outcome: $outcome")

            val summary = strictString(cObj["summary"], "changes[$idx].summary", schemaErrors)
            if (summary != null && (summary.isBlank() || summary.length > 300)) {
                schemaErrors.add("changes[$idx].summary must be 1..300 chars.")
            }

            val rawUrlsElem = cObj["source_urls"]
            val urls = mutableListOf<String>()
            var urlsValid = true
            if (rawUrlsElem != null) {
                val urlsArr = rawUrlsElem as? JsonArray
                if (urlsArr == null) {
                    schemaErrors.add("changes[$idx].source_urls must be an array.")
                    urlsValid = false
                } else {
                    urlsArr.forEachIndexed { uIdx, uElem ->
                        val u = strictString(uElem, "changes[$idx].source_urls[$uIdx]", schemaErrors)
                        if (u != null) {
                            if (!isValidHttpUri(u)) {
                                schemaErrors.add("changes[$idx].source_urls[$uIdx] must be an http/https URI.")
                                urlsValid = false
                            } else {
                                urls.add(u)
                            }
                        } else {
                            urlsValid = false
                        }
                    }
                }
            }

            if (checkId != null && outcome != null && summary != null && urlsValid) {
                parsedChanges.add(
                    ReconciliationChange(
                        checkId = checkId,
                        outcome = outcome,
                        summary = summary.trim(),
                        sourceUrls = urls,
                    ),
                )
            }
        }

        val unresolvedIds = mutableListOf<String>()
        unresolvedElem?.forEachIndexed { idx, item ->
            val id = strictString(item, "unresolved_check_ids[$idx]", schemaErrors)
            if (id != null) {
                if (!CHECK_ID_RE.matches(id)) schemaErrors.add("Invalid unresolved check id: $id")
                unresolvedIds.add(id)
            }
        }

        if (schemaErrors.isNotEmpty()) {
            return ReconciliationValidationResult(
                isValid = false,
                schemaErrors = schemaErrors,
                semanticErrors = semanticErrors,
                usedMarkdownFence = unwrapped.usedFence,
                strippedThinkingWrapper = unwrapped.strippedThink,
            )
        }

        val md = updatedMd!!
        val st = status!!
        val unresolvedSet = unresolvedIds.toSet()
        val overlap = (changedIds intersect unresolvedSet).sorted()
        if (overlap.isNotEmpty()) {
            semanticErrors.add("Checks listed in both changes and unresolved_check_ids: $overlap")
        }

        val remainingPlaceholders = extractPlaceholderIds(md).toSet()
        val leftoverResolved = (remainingPlaceholders - unresolvedSet).sorted()
        if (leftoverResolved.isNotEmpty()) {
            semanticErrors.add("updated_markdown still contains resolved placeholders: $leftoverResolved")
        }

        val hasPremiseInvalidated = parsedChanges.any { it.outcome == "premise_invalidated" }
        if (hasPremiseInvalidated && st !in setOf("rewritten_premise_changed", "partially_resolved")) {
            semanticErrors.add("premise_invalidated outcome requires status 'rewritten_premise_changed' or 'partially_resolved'.")
        }
        if (unresolvedSet.isNotEmpty() && st != "partially_resolved") {
            semanticErrors.add("Non-empty unresolved_check_ids requires status 'partially_resolved'.")
        }
        if (unresolvedSet.isEmpty() && st == "partially_resolved") {
            semanticErrors.add("status 'partially_resolved' requires at least one unresolved_check_id.")
        }

        if (expectedCheckIds != null) {
            val accounted = changedIds + unresolvedSet
            val missingIds = (expectedCheckIds - accounted).sorted()
            if (missingIds.isNotEmpty()) {
                semanticErrors.add("Missing check IDs in reconciliation output: $missingIds")
            }
        }

        val valid = schemaErrors.isEmpty() && semanticErrors.isEmpty()
        val parsed = if (valid) {
            ReconciliationResult(
                schemaVersion = version!!,
                status = st,
                updatedMarkdown = md,
                changes = parsedChanges,
                unresolvedCheckIds = unresolvedIds,
            )
        } else {
            null
        }
        return ReconciliationValidationResult(
            isValid = valid,
            parsed = parsed,
            schemaErrors = schemaErrors,
            semanticErrors = semanticErrors,
            usedMarkdownFence = unwrapped.usedFence,
            strippedThinkingWrapper = unwrapped.strippedThink,
        )
    }

    /**
     * Runtime-only cross-field repair seam for `ReconciliationResultV1`.
     *
     * Strictly separate from [validateReconciliation] (which remains strict for
     * evals and GRPO rewards). Moves any `{{check:cN}}` placeholders still present
     * in `updated_markdown` into `unresolved_check_ids` and aligns `status` without
     * fabricating missing facts.
     */
    fun repairReconciliationOutput(
        rawOutput: String,
        expectedCheckIds: Set<String>? = null,
    ): ReconciliationRepairResult {
        val initial = validateReconciliation(rawOutput, expectedCheckIds)
        if (initial.isValid) {
            return ReconciliationRepairResult(validation = initial, repaired = false)
        }

        val unwrapped = unwrapRawJson(rawOutput)
        val obj = try {
            json.parseToJsonElement(unwrapped.text).jsonObject
        } catch (_: Exception) {
            return ReconciliationRepairResult(validation = initial, repaired = false)
        }

        val updatedMd = (obj["updated_markdown"] as? JsonPrimitive)?.takeIf { it.isString }?.content.orEmpty()
        if (updatedMd.isBlank()) {
            return ReconciliationRepairResult(validation = initial, repaired = false)
        }

        val repairNotes = mutableListOf<String>()
        val unresolvedSet = linkedSetOf<String>()

        (obj["unresolved_check_ids"] as? JsonArray)?.forEach { elem ->
            val id = (elem as? JsonPrimitive)?.takeIf { it.isString }?.content
            if (id != null && CHECK_ID_RE.matches(id)) {
                unresolvedSet.add(id)
            }
        }

        for (placeholderId in extractPlaceholderIds(updatedMd)) {
            if (CHECK_ID_RE.matches(placeholderId) && unresolvedSet.add(placeholderId)) {
                repairNotes.add("Moved leftover placeholder '$placeholderId' into unresolved_check_ids.")
            }
        }

        val cleanChanges = mutableListOf<ReconciliationChange>()
        val seenChangeIds = mutableSetOf<String>()
        (obj["changes"] as? JsonArray)?.forEach { item ->
            val cObj = item as? JsonObject ?: return@forEach
            val checkId = (cObj["check_id"] as? JsonPrimitive)?.takeIf { it.isString }?.content.orEmpty()
            val outcome = (cObj["outcome"] as? JsonPrimitive)?.takeIf { it.isString }?.content.orEmpty()
            val summary = (cObj["summary"] as? JsonPrimitive)?.takeIf { it.isString }?.content?.trim().orEmpty()
            if (!CHECK_ID_RE.matches(checkId) || outcome !in ALLOWED_CHANGE_OUTCOMES) return@forEach
            if (summary.isEmpty() || summary.length > 300) return@forEach
            if (checkId in unresolvedSet) {
                repairNotes.add("Removed unresolved check '$checkId' from changes array.")
                return@forEach
            }
            if (!seenChangeIds.add(checkId)) return@forEach
            val urls = mutableListOf<String>()
            (cObj["source_urls"] as? JsonArray)?.forEach { uElem ->
                val u = (uElem as? JsonPrimitive)?.takeIf { it.isString }?.content
                if (u != null && isValidHttpUri(u)) {
                    urls.add(u)
                }
            }
            cleanChanges.add(
                ReconciliationChange(
                    checkId = checkId,
                    outcome = outcome,
                    summary = summary,
                    sourceUrls = urls,
                ),
            )
        }

        if (expectedCheckIds != null) {
            for (expectedId in expectedCheckIds.sorted()) {
                if (expectedId !in seenChangeIds && expectedId !in unresolvedSet) {
                    unresolvedSet.add(expectedId)
                    repairNotes.add("Marked unaccounted check '$expectedId' as unresolved.")
                }
            }
        }

        val rawStatus = (obj["status"] as? JsonPrimitive)?.takeIf { it.isString }?.content.orEmpty()
        val hasPremiseInvalidated = cleanChanges.any { it.outcome == "premise_invalidated" }
        val status = when {
            unresolvedSet.isNotEmpty() -> {
                if (rawStatus != "partially_resolved") {
                    repairNotes.add("Adjusted status '${rawStatus.ifEmpty { "missing" }}' -> 'partially_resolved'.")
                }
                "partially_resolved"
            }
            hasPremiseInvalidated -> {
                if (rawStatus != "rewritten_premise_changed") {
                    repairNotes.add("Adjusted status '${rawStatus.ifEmpty { "missing" }}' -> 'rewritten_premise_changed'.")
                }
                "rewritten_premise_changed"
            }
            rawStatus in setOf("verified_no_changes", "updated_slots", "rewritten_premise_changed") -> rawStatus
            else -> {
                repairNotes.add("Adjusted status '${rawStatus.ifEmpty { "missing" }}' -> 'updated_slots'.")
                "updated_slots"
            }
        }

        val repairedJson = buildJsonObject {
            put("schema_version", "1.0")
            put("status", status)
            put("updated_markdown", updatedMd)
            putJsonArray("changes") {
                for (ch in cleanChanges) {
                    add(
                        buildJsonObject {
                            put("check_id", ch.checkId)
                            put("outcome", ch.outcome)
                            put("summary", ch.summary)
                            putJsonArray("source_urls") {
                                for (u in ch.sourceUrls) add(JsonPrimitive(u))
                            }
                        },
                    )
                }
            }
            putJsonArray("unresolved_check_ids") {
                for (id in unresolvedSet.sorted()) add(JsonPrimitive(id))
            }
        }.toString()

        val revalidated = validateReconciliation(repairedJson, expectedCheckIds)
        return if (revalidated.isValid && revalidated.parsed != null) {
            ReconciliationRepairResult(
                validation = revalidated.copy(
                    usedMarkdownFence = unwrapped.usedFence,
                    strippedThinkingWrapper = unwrapped.strippedThink,
                ),
                repaired = true,
                repairNotes = repairNotes,
            )
        } else {
            ReconciliationRepairResult(validation = initial, repaired = false)
        }
    }

    const val PRIVACY_QUERY_REWRITE_SYSTEM_PROMPT: String = """You are blinding web search queries on-device so zero personal or private details leave the phone.
Return ONLY a valid JSON object matching {"rewrites": [{"id": "c1", "query": "..."}]}.

Rules:
1. Rewrite ONLY the blocked check IDs listed in blocked_checks.
2. Remove ALL personal or private details (people's names, emails, phone numbers, addresses, IBANs, order/invoice/account IDs, internal project or company names).
3. Keep the public factual lookup concise and specific (3 to 120 characters) so a public web search can still answer the underlying fact.
4. Never include any private entity from the original prompt in the rewritten query."""

    const val PRIVACY_QUERY_REWRITE_JSON_SCHEMA: String = """{
  "type": "object",
  "additionalProperties": false,
  "required": ["rewrites"],
  "properties": {
    "rewrites": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["id", "query"],
        "properties": {
          "id": {"type": "string", "pattern": "^c[0-9]+$"},
          "query": {"type": "string", "minLength": 3, "maxLength": 240}
        }
      }
    }
  }
}"""

    fun buildPrivacyQueryRewriteUserPayload(
        originalUserPrompt: String,
        blockedChecks: List<PendingCheck>,
        blockReasonsById: Map<String, List<String>>,
    ): String = buildJsonObject {
        put("original_user_prompt", originalUserPrompt)
        putJsonArray("blocked_checks") {
            for (c in blockedChecks) {
                add(
                    buildJsonObject {
                        put("id", c.id)
                        put("original_query", c.query)
                        put("check_type", c.checkType)
                        putJsonArray("block_reasons") {
                            for (reason in blockReasonsById[c.id].orEmpty()) {
                                add(JsonPrimitive(reason))
                            }
                        }
                    },
                )
            }
        }
    }.toString()

    /**
     * Runtime-only structural repair seam for OfflineDraftResponseV1.
     *
     * Strictly separate from [validateOfflineDraft] (which MUST remain strict for evals/GRPO).
     * Repairs only structural metadata mismatches (e.g., an unreferenced non-static check ID,
     * a dangling placeholder, or mismatched answer_grounding) without fabricating factual answers.
     */
    fun repairOfflineDraftOutput(rawOutput: String): DraftRepairResult {
        val initial = validateOfflineDraft(rawOutput)
        if (initial.isValid) {
            return DraftRepairResult(validation = initial, repaired = false)
        }
        val unwrapped = unwrapRawJson(rawOutput)
        val obj = try {
            json.parseToJsonElement(unwrapped.text).jsonObject
        } catch (_: Exception) {
            return DraftRepairResult(validation = initial, repaired = false)
        }
        val rawMd = (obj["draft_markdown"] as? JsonPrimitive)?.takeIf { it.isString }?.content?.trim().orEmpty()
        if (rawMd.isEmpty()) {
            return DraftRepairResult(validation = initial, repaired = false)
        }

        val repairNotes = mutableListOf<String>()
        val cleanChecks = mutableListOf<PendingCheck>()
        val seenCheckIds = mutableSetOf<String>()
        (obj["pending_checks"] as? JsonArray)?.forEach { item ->
            val cObj = item as? JsonObject ?: return@forEach
            val id = (cObj["id"] as? JsonPrimitive)?.takeIf { it.isString }?.content?.trim().orEmpty()
            val query = (cObj["query"] as? JsonPrimitive)?.takeIf { it.isString }?.content?.trim().orEmpty()
            val checkType = (cObj["check_type"] as? JsonPrimitive)?.takeIf { it.isString }?.content.orEmpty()
            val scope = (cObj["invalidation_scope"] as? JsonPrimitive)?.takeIf { it.isString }?.content.orEmpty()
            val rawUnc = (cObj["model_uncertainty"] as? JsonPrimitive)?.doubleOrNull
            if (
                !CHECK_ID_RE.matches(id) ||
                id in seenCheckIds ||
                query.length !in 3..240 ||
                checkType !in ALLOWED_CHECK_TYPES ||
                scope !in ALLOWED_SCOPES
            ) {
                return@forEach
            }
            val modelUnc = if (rawUnc != null && rawUnc.isFinite()) rawUnc.coerceIn(0.0, 1.0) else 0.9
            seenCheckIds.add(id)
            cleanChecks.add(
                PendingCheck(
                    id = id,
                    query = query,
                    checkType = checkType,
                    invalidationScope = scope,
                    modelUncertainty = modelUnc,
                ),
            )
        }

        val checkIdSet = cleanChecks.map { it.id }.toSet()
        var draftMd = PLACEHOLDER_RE.replace(rawMd) { match ->
            val id = match.groupValues[1]
            if (id in checkIdSet) {
                match.value
            } else {
                repairNotes.add("Removed dangling placeholder '$id' from draft_markdown.")
                ""
            }
        }.replace(Regex("\\s{2,}"), " ").trim().ifEmpty { rawMd }

        val rawGrounding = (obj["answer_grounding"] as? JsonPrimitive)?.takeIf { it.isString }?.content.orEmpty()
        val grounding = when {
            cleanChecks.isEmpty() -> {
                if (rawGrounding in setOf("user_text_only", "unverified_memory")) {
                    rawGrounding
                } else {
                    repairNotes.add("Adjusted answer_grounding '${rawGrounding.ifEmpty { "missing" }}' -> 'unverified_memory'.")
                    "unverified_memory"
                }
            }
            rawGrounding in setOf("deferred_to_checks", "mixed_memory_and_checks") -> rawGrounding
            else -> {
                repairNotes.add("Adjusted answer_grounding '${rawGrounding.ifEmpty { "missing" }}' -> 'mixed_memory_and_checks'.")
                "mixed_memory_and_checks"
            }
        }

        val currentPlaceholders = extractPlaceholderIds(draftMd).toSet()
        val missingNonStatic = cleanChecks
            .filter {
                it.checkType != "static_verification" &&
                    grounding != "mixed_memory_and_checks" &&
                    it.id !in currentPlaceholders
            }
            .map { it.id }
        if (missingNonStatic.isNotEmpty()) {
            val suffix = missingNonStatic.joinToString(" ") { "{{check:$it}}" }
            draftMd = "${draftMd.trimEnd()} $suffix"
            repairNotes.add(
                "Appended unreferenced non-static check placeholders to draft_markdown: ${missingNonStatic.joinToString(", ")}.",
            )
        }

        val rawOfflineUnc = (obj["offline_uncertainty"] as? JsonPrimitive)?.doubleOrNull
        val offlineUnc = if (rawOfflineUnc != null && rawOfflineUnc.isFinite()) {
            rawOfflineUnc.coerceIn(0.0, 1.0)
        } else if (cleanChecks.isNotEmpty()) {
            0.9
        } else {
            0.5
        }

        val repairedJson = buildJsonObject {
            put("schema_version", "1.0")
            put("answer_grounding", grounding)
            put("offline_uncertainty", offlineUnc)
            putJsonArray("pending_checks") {
                for (c in cleanChecks) {
                    add(
                        buildJsonObject {
                            put("id", c.id)
                            put("query", c.query)
                            put("check_type", c.checkType)
                            put("invalidation_scope", c.invalidationScope)
                            put("model_uncertainty", c.modelUncertainty)
                        },
                    )
                }
            }
            put("draft_markdown", draftMd)
        }.toString()

        val revalidated = validateOfflineDraft(repairedJson)
        return if (revalidated.isValid && revalidated.parsed != null) {
            DraftRepairResult(
                validation = revalidated.copy(
                    usedMarkdownFence = unwrapped.usedFence,
                    strippedThinkingWrapper = unwrapped.strippedThink,
                ),
                repaired = true,
                repairNotes = repairNotes,
            )
        } else {
            DraftRepairResult(validation = initial, repaired = false)
        }
    }

    fun buildOnlineSynthesisUserPayload(
        originalUserPrompt: String,
        retrievedFacts: List<RetrievedCheckFact>,
    ): String {
        val factLines = retrievedFacts.map { f ->
            if (f.status == "ok" && !f.fact.isNullOrBlank()) {
                val urls = if (f.sourceUrls.isNotEmpty()) " (sources: ${f.sourceUrls.joinToString(", ")})" else ""
                "- [${f.checkId}] ${f.fact.trim()}$urls"
            } else {
                "- [${f.checkId}] unavailable (${f.error ?: "no live results returned"})"
            }
        }
        return buildString {
            append("User prompt: ")
            append(originalUserPrompt)
            append("\n\nRetrieved web facts:\n")
            append(factLines.joinToString("\n"))
        }
    }

    fun buildDeterministicOnlineSynthesisResult(
        answerMarkdown: String,
        retrievedFacts: List<RetrievedCheckFact>,
    ): ReconciliationResult {
        val changes = mutableListOf<ReconciliationChange>()
        val unresolved = mutableListOf<String>()
        for (fact in retrievedFacts) {
            if (fact.status == "ok" && !fact.fact.isNullOrBlank()) {
                changes.add(
                    ReconciliationChange(
                        checkId = fact.checkId,
                        outcome = "filled",
                        summary = fact.fact.trim().take(260),
                        sourceUrls = fact.sourceUrls.filter { isValidHttpUri(it) },
                    ),
                )
            } else {
                unresolved.add(fact.checkId)
            }
        }
        return ReconciliationResult(
            schemaVersion = "1.0",
            status = if (unresolved.isNotEmpty()) "partially_resolved" else "updated_slots",
            updatedMarkdown = answerMarkdown.trim(),
            changes = changes,
            unresolvedCheckIds = unresolved,
        )
    }

    fun parsePrivacyQueryRewriteResponse(rawOutput: String): Map<String, String> {
        val unwrapped = unwrapRawJson(rawOutput)
        val obj = try {
            json.parseToJsonElement(unwrapped.text).jsonObject
        } catch (_: Exception) {
            return emptyMap()
        }
        val arr = obj["rewrites"] as? JsonArray ?: return emptyMap()
        val out = linkedMapOf<String, String>()
        for (elem in arr) {
            val item = elem as? JsonObject ?: continue
            val id = (item["id"] as? JsonPrimitive)?.takeIf { it.isString }?.content?.trim().orEmpty()
            val query = (item["query"] as? JsonPrimitive)?.takeIf { it.isString }?.content?.trim().orEmpty()
            if (CHECK_ID_RE.matches(id) && query.length in 3..240) {
                out[id] = query
            }
        }
        return out
    }
}

data class DraftRepairResult(
    val validation: DraftValidationResult,
    val repaired: Boolean,
    val repairNotes: List<String> = emptyList(),
)

data class ReconciliationRepairResult(
    val validation: ReconciliationValidationResult,
    val repaired: Boolean,
    val repairNotes: List<String> = emptyList(),
)
