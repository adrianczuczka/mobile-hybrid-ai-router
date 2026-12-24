/**
 * Pure TypeScript contracts, validators, prompts, and JSON schemas mirroring
 * `offline-first-llm/src/offline_first_llm/contracts.py` and Kotlin `OfflineFirstContracts.kt`.
 */

export type AnswerGrounding =
  | "user_text_only"
  | "deferred_to_checks"
  | "unverified_memory"
  | "mixed_memory_and_checks";

export type CheckType =
  | "live_fact"
  | "static_verification"
  | "version_or_api"
  | "external_status";

export type InvalidationScope = "slot_fill" | "premise_critical";

export type ReconciliationStatus =
  | "verified_no_changes"
  | "updated_slots"
  | "rewritten_premise_changed"
  | "partially_resolved";

export type ChangeOutcome =
  | "confirmed"
  | "filled"
  | "corrected"
  | "premise_invalidated";

export interface PendingCheck {
  id: string;
  query: string;
  check_type: CheckType;
  invalidation_scope: InvalidationScope;
  model_uncertainty: number;
}

export interface OfflineDraftResponse {
  schema_version: "1.0";
  draft_markdown: string;
  answer_grounding: AnswerGrounding;
  offline_uncertainty: number;
  pending_checks: PendingCheck[];
}

export interface ReconciliationChange {
  check_id: string;
  outcome: ChangeOutcome;
  summary: string;
  source_urls: string[];
}

export interface ReconciliationResult {
  schema_version: "1.0";
  status: ReconciliationStatus;
  updated_markdown: string;
  changes: ReconciliationChange[];
  unresolved_check_ids: string[];
}

export interface RetrievedCheckFact {
  check_id: string;
  status: "ok" | "unavailable" | "failed";
  fact: string | null;
  source_urls: string[];
  error?: string | null;
}

export interface DraftValidationResult {
  isValid: boolean;
  parsed: OfflineDraftResponse | null;
  schemaErrors: string[];
  semanticErrors: string[];
  usedMarkdownFence: boolean;
  strippedThinkingWrapper: boolean;
}

export interface DraftRepairResult {
  validation: DraftValidationResult;
  repaired: boolean;
  repairNotes: string[];
}

export type SynthesisMode = "online_direct" | "reconcile_offline_draft";

export interface ParsedPlanPrefix {
  answer_grounding: AnswerGrounding;
  offline_uncertainty: number;
  pending_checks: PendingCheck[];
}

export type OnlineFastPathParseResult =
  | { kind: "plan_only"; plan: ParsedPlanPrefix }
  | { kind: "full_draft"; repair: DraftRepairResult };

export interface ReconciliationValidationResult {
  isValid: boolean;
  parsed: ReconciliationResult | null;
  schemaErrors: string[];
  semanticErrors: string[];
  usedMarkdownFence: boolean;
  strippedThinkingWrapper: boolean;
}

export interface ReconciliationRepairResult {
  validation: ReconciliationValidationResult;
  repaired: boolean;
  repairNotes: string[];
}

export const ALLOWED_GROUNDING = new Set<string>([
  "user_text_only",
  "deferred_to_checks",
  "unverified_memory",
  "mixed_memory_and_checks",
]);

export const ALLOWED_CHECK_TYPES = new Set<string>([
  "live_fact",
  "static_verification",
  "version_or_api",
  "external_status",
]);

export const ALLOWED_SCOPES = new Set<string>(["slot_fill", "premise_critical"]);

export const ALLOWED_RECONCILE_STATUSES = new Set<string>([
  "verified_no_changes",
  "updated_slots",
  "rewritten_premise_changed",
  "partially_resolved",
]);

export const ALLOWED_CHANGE_OUTCOMES = new Set<string>([
  "confirmed",
  "filled",
  "corrected",
  "premise_invalidated",
]);

const CHECK_ID_RE = /^c[0-9]+$/;
const PLACEHOLDER_RE = /\{\{check:([A-Za-z0-9_-]+)\}\}/g;
const FULL_THINK_RE = /<think>[\s\S]*?<\/think>/gi;
const FENCE_RE = /^```(?:json)?\s*([\s\S]*?)\s*```$/i;

const DRAFT_REQUIRED_KEYS = new Set([
  "schema_version",
  "draft_markdown",
  "answer_grounding",
  "offline_uncertainty",
  "pending_checks",
]);
const CHECK_REQUIRED_KEYS = new Set([
  "id",
  "query",
  "check_type",
  "invalidation_scope",
  "model_uncertainty",
]);
const RECONCILE_REQUIRED_KEYS = new Set([
  "schema_version",
  "status",
  "updated_markdown",
  "changes",
  "unresolved_check_ids",
]);
const CHANGE_REQUIRED_KEYS = new Set(["check_id", "outcome", "summary"]);
const CHANGE_ALLOWED_KEYS = new Set(["check_id", "outcome", "summary", "source_urls"]);

export const DRAFT_SYSTEM_PROMPT = `You are an offline-first assistant running locally with no internet access.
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
}`;

export const DRAFT_PLAN_FIRST_SYSTEM_PROMPT = `You are an offline-first assistant running locally with no internet access.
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
}`;

export const RECONCILIATION_SYSTEM_PROMPT = `You are reconciling an offline draft with newly retrieved internet facts.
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
}`;

export const OFFLINE_DRAFT_JSON_SCHEMA = JSON.stringify({
  type: "object",
  additionalProperties: false,
  required: [
    "schema_version",
    "draft_markdown",
    "answer_grounding",
    "offline_uncertainty",
    "pending_checks",
  ],
  properties: {
    schema_version: { type: "string", enum: ["1.0"] },
    draft_markdown: { type: "string", minLength: 1 },
    answer_grounding: {
      type: "string",
      enum: [
        "user_text_only",
        "deferred_to_checks",
        "unverified_memory",
        "mixed_memory_and_checks",
      ],
    },
    offline_uncertainty: { type: "number", minimum: 0.0, maximum: 1.0 },
    pending_checks: {
      type: "array",
      items: {
        type: "object",
        additionalProperties: false,
        required: [
          "id",
          "query",
          "check_type",
          "invalidation_scope",
          "model_uncertainty",
        ],
        properties: {
          id: { type: "string", pattern: "^c[0-9]+$" },
          query: { type: "string", minLength: 3, maxLength: 240 },
          check_type: {
            type: "string",
            enum: ["live_fact", "static_verification", "version_or_api", "external_status"],
          },
          invalidation_scope: { type: "string", enum: ["slot_fill", "premise_critical"] },
          model_uncertainty: { type: "number", minimum: 0.0, maximum: 1.0 },
        },
      },
    },
  },
});

export const OFFLINE_DRAFT_PLAN_FIRST_JSON_SCHEMA = JSON.stringify({
  type: "object",
  additionalProperties: false,
  required: [
    "schema_version",
    "answer_grounding",
    "offline_uncertainty",
    "pending_checks",
    "draft_markdown",
  ],
  properties: {
    schema_version: { type: "string", enum: ["1.0"] },
    answer_grounding: {
      type: "string",
      enum: [
        "user_text_only",
        "deferred_to_checks",
        "unverified_memory",
        "mixed_memory_and_checks",
      ],
    },
    offline_uncertainty: { type: "number", minimum: 0.0, maximum: 1.0 },
    pending_checks: {
      type: "array",
      items: {
        type: "object",
        additionalProperties: false,
        required: [
          "id",
          "query",
          "check_type",
          "invalidation_scope",
          "model_uncertainty",
        ],
        properties: {
          id: { type: "string", pattern: "^c[0-9]+$" },
          query: { type: "string", minLength: 3, maxLength: 240 },
          check_type: {
            type: "string",
            enum: ["live_fact", "static_verification", "version_or_api", "external_status"],
          },
          invalidation_scope: { type: "string", enum: ["slot_fill", "premise_critical"] },
          model_uncertainty: { type: "number", minimum: 0.0, maximum: 1.0 },
        },
      },
    },
    draft_markdown: { type: "string", minLength: 1 },
  },
});

export const ONLINE_SYNTHESIS_SYSTEM_PROMPT = `You are a helpful, accurate assistant answering the user's question directly using freshly retrieved web facts.
Return ONLY a valid JSON object matching {"answer_markdown": "..."} (no extra keys or prose outside JSON).

Rules:
1. Write a clear, natural prose or Markdown answer inside answer_markdown (never put raw JSON keys or prefixes like "Checked online:" / "Offline draft:" inside answer_markdown).
2. Preserve all private user details (names, IDs, amounts, constraints) from the user prompt.
3. Ground every live or external claim strictly in the provided retrieved_facts. Never invent a version number, rate, price, or date that is not present in retrieved_facts.
4. If retrieved_facts does not actually contain the specific requested fact (for example, an off-topic snippet or failed lookup), state plainly in answer_markdown that live search did not confirm the exact answer instead of guessing.`;

export const ONLINE_SYNTHESIS_JSON_SCHEMA = JSON.stringify({
  type: "object",
  additionalProperties: false,
  required: ["answer_markdown"],
  properties: {
    answer_markdown: { type: "string", minLength: 1 },
  },
});

export const OFFLINE_DRAFT_ONLINE_FAST_PATH_JSON_SCHEMA = JSON.stringify({
  anyOf: [
    {
      type: "object",
      additionalProperties: false,
      required: [
        "schema_version",
        "answer_grounding",
        "offline_uncertainty",
        "pending_checks",
        "draft_markdown",
      ],
      properties: {
        schema_version: { type: "string", enum: ["1.0"] },
        answer_grounding: {
          type: "string",
          enum: ["user_text_only", "unverified_memory"],
        },
        offline_uncertainty: { type: "number", minimum: 0.0, maximum: 1.0 },
        pending_checks: {
          type: "array",
          maxItems: 0,
          items: { type: "object" },
        },
        draft_markdown: { type: "string", minLength: 1 },
      },
    },
    {
      type: "object",
      additionalProperties: false,
      required: [
        "schema_version",
        "answer_grounding",
        "offline_uncertainty",
        "pending_checks",
      ],
      properties: {
        schema_version: { type: "string", enum: ["1.0"] },
        answer_grounding: {
          type: "string",
          enum: ["deferred_to_checks", "mixed_memory_and_checks"],
        },
        offline_uncertainty: { type: "number", minimum: 0.0, maximum: 1.0 },
        pending_checks: {
          type: "array",
          minItems: 1,
          items: {
            type: "object",
            additionalProperties: false,
            required: [
              "id",
              "query",
              "check_type",
              "invalidation_scope",
              "model_uncertainty",
            ],
            properties: {
              id: { type: "string", pattern: "^c[0-9]+$" },
              query: { type: "string", minLength: 3, maxLength: 240 },
              check_type: {
                type: "string",
                enum: ["live_fact", "static_verification", "version_or_api", "external_status"],
              },
              invalidation_scope: { type: "string", enum: ["slot_fill", "premise_critical"] },
              model_uncertainty: { type: "number", minimum: 0.0, maximum: 1.0 },
            },
          },
        },
      },
    },
  ],
});

export const RECONCILIATION_JSON_SCHEMA = JSON.stringify({
  type: "object",
  additionalProperties: false,
  required: [
    "schema_version",
    "status",
    "updated_markdown",
    "changes",
    "unresolved_check_ids",
  ],
  properties: {
    schema_version: { type: "string", enum: ["1.0"] },
    status: {
      type: "string",
      enum: [
        "verified_no_changes",
        "updated_slots",
        "rewritten_premise_changed",
        "partially_resolved",
      ],
    },
    updated_markdown: { type: "string", minLength: 1 },
    changes: {
      type: "array",
      items: {
        type: "object",
        additionalProperties: false,
        required: ["check_id", "outcome", "summary"],
        properties: {
          check_id: { type: "string", pattern: "^c[0-9]+$" },
          outcome: {
            type: "string",
            enum: ["confirmed", "filled", "corrected", "premise_invalidated"],
          },
          summary: { type: "string", minLength: 1, maxLength: 300 },
          source_urls: { type: "array", items: { type: "string" } },
        },
      },
    },
    unresolved_check_ids: {
      type: "array",
      items: { type: "string", pattern: "^c[0-9]+$" },
    },
  },
});

export function extractPlaceholderIds(markdown: string): string[] {
  const out: string[] = [];
  for (const match of markdown.matchAll(PLACEHOLDER_RE)) {
    out.push(match[1]);
  }
  return out;
}

export function buildReconciliationUserPayload(
  originalUserPrompt: string,
  offlineDraft: OfflineDraftResponse,
  retrievedFacts: RetrievedCheckFact[],
): string {
  return JSON.stringify(
    {
      original_user_prompt: originalUserPrompt,
      offline_draft: offlineDraft,
      retrieved_facts: retrievedFacts,
    },
    null,
    2,
  );
}

interface UnwrappedJson {
  text: string;
  usedFence: boolean;
  strippedThink: boolean;
}

function unwrapRawJson(raw: string): UnwrappedJson {
  let text = raw.trim();
  let strippedThink = false;
  if (FULL_THINK_RE.test(text)) {
    FULL_THINK_RE.lastIndex = 0;
    text = text.replace(FULL_THINK_RE, "").trim();
    strippedThink = true;
  }
  FULL_THINK_RE.lastIndex = 0;
  const closingIdx = text.toLowerCase().indexOf("</think>");
  if (closingIdx >= 0) {
    text = text.slice(closingIdx + "</think>".length).trim();
    strippedThink = true;
  }
  let usedFence = false;
  const fenceMatch = FENCE_RE.exec(text);
  if (fenceMatch) {
    text = fenceMatch[1].trim();
    usedFence = true;
  }
  return { text, usedFence, strippedThink };
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function strictProbability(
  value: unknown,
  fieldName: string,
  errors: string[],
): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0.0 || value > 1.0) {
    errors.push(`${fieldName} must be a finite number in [0.0, 1.0].`);
    return null;
  }
  return value;
}

function strictString(
  value: unknown,
  fieldName: string,
  errors: string[],
): string | null {
  if (typeof value !== "string") {
    errors.push(`${fieldName} must be a string.`);
    return null;
  }
  return value;
}

function isValidHttpUri(raw: string): boolean {
  if (!raw || raw.trim().length === 0) return false;
  for (let i = 0; i < raw.length; i++) {
    const code = raw.charCodeAt(i);
    if (code <= 0x20 || code === 0x7f) return false;
  }
  try {
    const url = new URL(raw);
    return (url.protocol === "http:" || url.protocol === "https:") && url.hostname.length > 0;
  } catch {
    return false;
  }
}

export function validateOfflineDraft(rawOutput: string): DraftValidationResult {
  const unwrapped = unwrapRawJson(rawOutput);
  let parsedRaw: unknown;
  try {
    parsedRaw = JSON.parse(unwrapped.text);
  } catch (err) {
    return {
      isValid: false,
      parsed: null,
      schemaErrors: [`Invalid JSON object: ${err instanceof Error ? err.message : String(err)}`],
      semanticErrors: [],
      usedMarkdownFence: unwrapped.usedFence,
      strippedThinkingWrapper: unwrapped.strippedThink,
    };
  }
  if (!isPlainObject(parsedRaw)) {
    return {
      isValid: false,
      parsed: null,
      schemaErrors: ["Root JSON value must be an object."],
      semanticErrors: [],
      usedMarkdownFence: unwrapped.usedFence,
      strippedThinkingWrapper: unwrapped.strippedThink,
    };
  }

  const schemaErrors: string[] = [];
  const semanticErrors: string[] = [];
  const keys = Object.keys(parsedRaw);

  const missing = [...DRAFT_REQUIRED_KEYS].filter((k) => !(k in parsedRaw)).sort();
  if (missing.length > 0) schemaErrors.push(`Missing required keys: ${missing.join(", ")}`);
  const extra = keys.filter((k) => !DRAFT_REQUIRED_KEYS.has(k)).sort();
  if (extra.length > 0) schemaErrors.push(`Unexpected keys: ${extra.join(", ")}`);

  const version = strictString(parsedRaw.schema_version, "schema_version", schemaErrors);
  if (version !== null && version !== "1.0") {
    schemaErrors.push(`Unsupported schema_version: ${version}`);
  }
  const draftMarkdown = strictString(parsedRaw.draft_markdown, "draft_markdown", schemaErrors);
  if (draftMarkdown !== null && draftMarkdown.trim().length === 0) {
    schemaErrors.push("draft_markdown must be non-empty.");
  }
  const grounding = strictString(parsedRaw.answer_grounding, "answer_grounding", schemaErrors);
  if (grounding !== null && !ALLOWED_GROUNDING.has(grounding)) {
    schemaErrors.push(`Invalid answer_grounding: ${grounding}`);
  }
  const uncertainty = strictProbability(
    parsedRaw.offline_uncertainty,
    "offline_uncertainty",
    schemaErrors,
  );

  const rawChecks = parsedRaw.pending_checks;
  if (!Array.isArray(rawChecks)) {
    schemaErrors.push("pending_checks must be a JSON array.");
  }

  const parsedChecks: PendingCheck[] = [];
  const seenIds = new Set<string>();
  if (Array.isArray(rawChecks)) {
    rawChecks.forEach((item, idx) => {
      if (!isPlainObject(item)) {
        schemaErrors.push(`pending_checks[${idx}] must be an object.`);
        return;
      }
      const cMissing = [...CHECK_REQUIRED_KEYS].filter((k) => !(k in item)).sort();
      if (cMissing.length > 0) {
        schemaErrors.push(`pending_checks[${idx}] missing: ${cMissing.join(", ")}`);
      }
      const cExtra = Object.keys(item).filter((k) => !CHECK_REQUIRED_KEYS.has(k)).sort();
      if (cExtra.length > 0) {
        schemaErrors.push(`pending_checks[${idx}] extra keys: ${cExtra.join(", ")}`);
      }

      const id = strictString(item.id, `pending_checks[${idx}].id`, schemaErrors);
      if (id !== null && !CHECK_ID_RE.test(id)) {
        schemaErrors.push(`Invalid check id: ${id}`);
      }
      if (id !== null) {
        if (seenIds.has(id)) semanticErrors.push(`Duplicate check id: ${id}`);
        seenIds.add(id);
      }

      const query = strictString(item.query, `pending_checks[${idx}].query`, schemaErrors);
      const trimmedQuery = query !== null ? query.trim() : null;
      if (trimmedQuery !== null && (trimmedQuery.length < 3 || trimmedQuery.length > 240)) {
        schemaErrors.push(`pending_checks[${idx}].query length must be in 3..240.`);
      }

      const checkType = strictString(
        item.check_type,
        `pending_checks[${idx}].check_type`,
        schemaErrors,
      );
      if (checkType !== null && !ALLOWED_CHECK_TYPES.has(checkType)) {
        schemaErrors.push(`Invalid check_type: ${checkType}`);
      }

      const scope = strictString(
        item.invalidation_scope,
        `pending_checks[${idx}].invalidation_scope`,
        schemaErrors,
      );
      if (scope !== null && !ALLOWED_SCOPES.has(scope)) {
        schemaErrors.push(`Invalid invalidation_scope: ${scope}`);
      }

      const modelUnc = strictProbability(
        item.model_uncertainty,
        `pending_checks[${idx}].model_uncertainty`,
        schemaErrors,
      );

      if (
        id !== null &&
        trimmedQuery !== null &&
        checkType !== null &&
        scope !== null &&
        modelUnc !== null
      ) {
        parsedChecks.push({
          id,
          query: trimmedQuery,
          check_type: checkType as CheckType,
          invalidation_scope: scope as InvalidationScope,
          model_uncertainty: modelUnc,
        });
      }
    });
  }

  if (schemaErrors.length > 0) {
    return {
      isValid: false,
      parsed: null,
      schemaErrors,
      semanticErrors,
      usedMarkdownFence: unwrapped.usedFence,
      strippedThinkingWrapper: unwrapped.strippedThink,
    };
  }

  const md = draftMarkdown!;
  const gr = grounding!;
  const checkIds = new Set(parsedChecks.map((c) => c.id));
  const placeholders = new Set(extractPlaceholderIds(md));

  const dangling = [...placeholders].filter((id) => !checkIds.has(id)).sort();
  if (dangling.length > 0) {
    semanticErrors.push(`draft_markdown references unknown check IDs: ${dangling.join(", ")}`);
  }

  const unreferencedNonStatic = parsedChecks
    .filter(
      (c) =>
        c.check_type !== "static_verification" &&
        gr !== "mixed_memory_and_checks" &&
        !placeholders.has(c.id),
    )
    .map((c) => c.id)
    .sort();
  if (unreferencedNonStatic.length > 0) {
    semanticErrors.push(
      `pending_checks contains unreferenced non-static check IDs: ${unreferencedNonStatic.join(", ")}`,
    );
  }

  if (gr === "user_text_only" && parsedChecks.length > 0) {
    semanticErrors.push(`answer_grounding '${gr}' requires empty pending_checks.`);
  }
  if (
    (gr === "deferred_to_checks" || gr === "mixed_memory_and_checks") &&
    parsedChecks.length === 0
  ) {
    semanticErrors.push(`answer_grounding '${gr}' requires at least one pending_check.`);
  }

  const isValid = schemaErrors.length === 0 && semanticErrors.length === 0;
  return {
    isValid,
    parsed: isValid
      ? {
          schema_version: "1.0",
          draft_markdown: md,
          answer_grounding: gr as AnswerGrounding,
          offline_uncertainty: uncertainty!,
          pending_checks: parsedChecks,
        }
      : null,
    schemaErrors,
    semanticErrors,
    usedMarkdownFence: unwrapped.usedFence,
    strippedThinkingWrapper: unwrapped.strippedThink,
  };
}

/**
 * Runtime-only structural repair seam for `OfflineDraftResponseV1`.
 *
 * Strictly separate from `validateOfflineDraft` (which MUST remain strict for
 * evals and GRPO rewards). Repairs only cross-field structural drift (such as a
 * valid `pending_checks` item whose `{{check:c1}}` placeholder was omitted from
 * `draft_markdown`, a dangling placeholder, or mismatched `answer_grounding`)
 * without fabricating factual answers.
 */
export function repairOfflineDraftOutput(rawOutput: string): DraftRepairResult {
  const initial = validateOfflineDraft(rawOutput);
  if (initial.isValid) {
    return { validation: initial, repaired: false, repairNotes: [] };
  }

  const unwrapped = unwrapRawJson(rawOutput);
  let parsedObj: unknown;
  try {
    parsedObj = JSON.parse(unwrapped.text);
  } catch {
    return { validation: initial, repaired: false, repairNotes: [] };
  }
  if (!isPlainObject(parsedObj)) {
    return { validation: initial, repaired: false, repairNotes: [] };
  }

  const rawMd = typeof parsedObj.draft_markdown === "string" ? parsedObj.draft_markdown.trim() : "";
  if (rawMd.length === 0) {
    return { validation: initial, repaired: false, repairNotes: [] };
  }

  const repairNotes: string[] = [];
  const cleanChecks: PendingCheck[] = [];
  const seenCheckIds = new Set<string>();
  if (Array.isArray(parsedObj.pending_checks)) {
    for (const item of parsedObj.pending_checks) {
      if (!isPlainObject(item)) continue;
      const id = typeof item.id === "string" ? item.id.trim() : "";
      const query = typeof item.query === "string" ? item.query.trim() : "";
      const checkType = typeof item.check_type === "string" ? item.check_type : "";
      const scope = typeof item.invalidation_scope === "string" ? item.invalidation_scope : "";
      const rawUnc = item.model_uncertainty;
      if (
        !CHECK_ID_RE.test(id) ||
        seenCheckIds.has(id) ||
        query.length < 3 ||
        query.length > 240 ||
        !ALLOWED_CHECK_TYPES.has(checkType) ||
        !ALLOWED_SCOPES.has(scope)
      ) {
        continue;
      }
      const modelUnc =
        typeof rawUnc === "number" && Number.isFinite(rawUnc)
          ? Math.min(1.0, Math.max(0.0, rawUnc))
          : 0.9;
      seenCheckIds.add(id);
      cleanChecks.push({
        id,
        query,
        check_type: checkType as CheckType,
        invalidation_scope: scope as InvalidationScope,
        model_uncertainty: modelUnc,
      });
    }
  }

  let draftMd = rawMd;
  const checkIdSet = new Set(cleanChecks.map((c) => c.id));

  // 1. Strip any dangling {{check:cX}} placeholder not backed by pending_checks.
  const strippedMd = draftMd
    .replace(PLACEHOLDER_RE, (full, id: string) => {
      if (checkIdSet.has(id)) return full;
      repairNotes.push(`Removed dangling placeholder '${id}' from draft_markdown.`);
      return "";
    })
    .replace(/\s{2,}/g, " ")
    .trim();
  if (strippedMd.length > 0) {
    draftMd = strippedMd;
  }

  // 2. Align answer_grounding with pending_checks count.
  const rawGrounding =
    typeof parsedObj.answer_grounding === "string" ? parsedObj.answer_grounding : "";
  let grounding: AnswerGrounding;
  if (cleanChecks.length === 0) {
    if (rawGrounding === "user_text_only" || rawGrounding === "unverified_memory") {
      grounding = rawGrounding;
    } else {
      grounding = "unverified_memory";
      repairNotes.push(
        `Adjusted answer_grounding '${rawGrounding || "missing"}' -> 'unverified_memory' for empty pending_checks.`,
      );
    }
  } else if (
    rawGrounding === "deferred_to_checks" ||
    rawGrounding === "mixed_memory_and_checks"
  ) {
    grounding = rawGrounding;
  } else {
    grounding = "mixed_memory_and_checks";
    repairNotes.push(
      `Adjusted answer_grounding '${rawGrounding || "missing"}' -> 'mixed_memory_and_checks' for non-empty pending_checks.`,
    );
  }

  // 3. Append missing placeholders for unreferenced non-static checks when deferred_to_checks.
  const currentPlaceholders = new Set(extractPlaceholderIds(draftMd));
  const missingNonStatic = cleanChecks
    .filter(
      (c) =>
        c.check_type !== "static_verification" &&
        grounding !== "mixed_memory_and_checks" &&
        !currentPlaceholders.has(c.id),
    )
    .map((c) => c.id);
  if (missingNonStatic.length > 0) {
    const suffix = missingNonStatic.map((id) => `{{check:${id}}}`).join(" ");
    draftMd = `${draftMd.trimEnd()} ${suffix}`;
    repairNotes.push(
      `Appended unreferenced non-static check placeholders to draft_markdown: ${missingNonStatic.join(", ")}.`,
    );
  }

  // 4. Clamp offline_uncertainty into [0.0, 1.0].
  const rawOfflineUnc = parsedObj.offline_uncertainty;
  const offlineUnc =
    typeof rawOfflineUnc === "number" && Number.isFinite(rawOfflineUnc)
      ? Math.min(1.0, Math.max(0.0, rawOfflineUnc))
      : cleanChecks.length > 0
        ? 0.9
        : 0.5;

  const repairedPayload: OfflineDraftResponse = {
    schema_version: "1.0",
    answer_grounding: grounding,
    offline_uncertainty: offlineUnc,
    pending_checks: cleanChecks,
    draft_markdown: draftMd,
  };
  const revalidated = validateOfflineDraft(JSON.stringify(repairedPayload));
  if (revalidated.isValid && revalidated.parsed) {
    return {
      validation: {
        ...revalidated,
        usedMarkdownFence: unwrapped.usedFence,
        strippedThinkingWrapper: unwrapped.strippedThink,
      },
      repaired: true,
      repairNotes,
    };
  }
  return { validation: initial, repaired: false, repairNotes: [] };
}

/**
 * Streaming prefix parser for Plan-First `OfflineDraftResponseV1` JSON streams.
 *
 * Returns the parsed `answer_grounding`, `offline_uncertainty`, and `pending_checks`
 * as soon as the `"pending_checks": [...]` array closes, BEFORE `draft_markdown`
 * finishes generating. Returns `null` while `pending_checks` is still streaming or
 * when a legacy draft-first model emits `draft_markdown` before `pending_checks`.
 */
export function extractCompletedPlanPrefix(rawJson: string): ParsedPlanPrefix | null {
  let text = rawJson.trimStart();
  if (text.startsWith("<think>")) {
    const closeIdx = text.indexOf("</think>");
    if (closeIdx < 0) return null;
    text = text.slice(closeIdx + "</think>".length).trimStart();
  }
  if (text.startsWith("```")) {
    const nl = text.indexOf("\n");
    if (nl < 0) return null;
    text = text.slice(nl + 1).trimStart();
  }
  const objStart = text.indexOf("{");
  if (objStart < 0) return null;

  // Locate top-level `"pending_checks"` key (ignoring string literals and nested objects).
  const keyToken = '"pending_checks"';
  const keyIdx = text.indexOf(keyToken, objStart);
  if (keyIdx < 0) return null;

  // If `"draft_markdown"` appeared earlier, this stream is draft-first, not plan-first.
  const draftIdx = text.indexOf('"draft_markdown"', objStart);
  if (draftIdx >= 0 && draftIdx < keyIdx) return null;

  let i = keyIdx + keyToken.length;
  const n = text.length;
  while (i < n && /\s/.test(text[i])) i += 1;
  if (i >= n || text[i] !== ":") return null;
  i += 1;
  while (i < n && /\s/.test(text[i])) i += 1;
  if (i >= n || text[i] !== "[") return null;

  // Scan to matching closing ']' while respecting JSON strings and escapes.
  let depth = 0;
  let inString = false;
  let escaped = false;
  let closeBracketIdx = -1;
  for (let j = i; j < n; j += 1) {
    const ch = text[j];
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === "\\") {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
    } else if (ch === '"') {
      inString = true;
    } else if (ch === "[") {
      depth += 1;
    } else if (ch === "]") {
      depth -= 1;
      if (depth === 0) {
        closeBracketIdx = j;
        break;
      }
    }
  }
  if (closeBracketIdx < 0) return null;

  const syntheticJson = `${text.slice(objStart, closeBracketIdx + 1)}}`;
  let parsed: unknown;
  try {
    parsed = JSON.parse(syntheticJson);
  } catch {
    return null;
  }
  if (!isPlainObject(parsed)) return null;

  const grounding = parsed.answer_grounding;
  const uncertainty = parsed.offline_uncertainty;
  const rawChecks = parsed.pending_checks;
  if (
    typeof grounding !== "string" ||
    !ALLOWED_GROUNDING.has(grounding) ||
    typeof uncertainty !== "number" ||
    !Number.isFinite(uncertainty) ||
    uncertainty < 0.0 ||
    uncertainty > 1.0 ||
    !Array.isArray(rawChecks)
  ) {
    return null;
  }

  const parsedChecks: PendingCheck[] = [];
  const seenIds = new Set<string>();
  for (const item of rawChecks) {
    if (!isPlainObject(item)) return null;
    const id = typeof item.id === "string" ? item.id.trim() : "";
    const query = typeof item.query === "string" ? item.query.trim() : "";
    const checkType = typeof item.check_type === "string" ? item.check_type : "";
    const scope = typeof item.invalidation_scope === "string" ? item.invalidation_scope : "";
    const modelUnc = item.model_uncertainty;
    if (
      !CHECK_ID_RE.test(id) ||
      seenIds.has(id) ||
      query.length < 3 ||
      query.length > 240 ||
      !ALLOWED_CHECK_TYPES.has(checkType) ||
      !ALLOWED_SCOPES.has(scope) ||
      typeof modelUnc !== "number" ||
      !Number.isFinite(modelUnc) ||
      modelUnc < 0.0 ||
      modelUnc > 1.0
    ) {
      return null;
    }
    seenIds.add(id);
    parsedChecks.push({
      id,
      query,
      check_type: checkType as CheckType,
      invalidation_scope: scope as InvalidationScope,
      model_uncertainty: modelUnc,
    });
  }

  return {
    answer_grounding: grounding as AnswerGrounding,
    offline_uncertainty: uncertainty,
    pending_checks: parsedChecks,
  };
}

export function buildOnlineSynthesisUserPayload(
  originalUserPrompt: string,
  retrievedFacts: readonly RetrievedCheckFact[],
): string {
  const factLines = retrievedFacts.map((f) => {
    if (f.status === "ok" && f.fact && f.fact.trim().length > 0) {
      const urls = f.source_urls.length > 0 ? ` (sources: ${f.source_urls.join(", ")})` : "";
      return `- [${f.check_id}] ${f.fact.trim()}${urls}`;
    }
    return `- [${f.check_id}] unavailable (${f.error ?? "no live results returned"})`;
  });
  return [
    `User prompt: ${originalUserPrompt}`,
    "",
    "Retrieved web facts:",
    ...factLines,
  ].join("\n");
}

/**
 * Strips any accidental `<think>...</think>` prefix from plain-markdown streamed
 * online synthesis output without altering markdown formatting.
 */
export function stripOnlineSynthesisThinking(rawText: string): string {
  const withoutFull = rawText.replace(FULL_THINK_RE, "");
  const closeIdx = withoutFull.toLowerCase().indexOf("</think>");
  if (closeIdx >= 0) {
    return withoutFull.slice(closeIdx + "</think>".length).trimStart();
  }
  const openIdx = withoutFull.toLowerCase().indexOf("<think>");
  if (openIdx >= 0) {
    return withoutFull.slice(0, openIdx).trimStart();
  }
  return withoutFull.trimStart();
}

/**
 * Extracts clean prose from an `online_direct` synthesis response produced under
 * `ONLINE_SYNTHESIS_JSON_SCHEMA` (`{"answer_markdown": "..."}`), with graceful
 * fallback to plain markdown if a backend fell back to unconstrained decoding.
 */
export function parseOnlineSynthesisResponse(rawOutput: string): string {
  const unwrapped = unwrapRawJson(rawOutput);
  try {
    const parsed: unknown = JSON.parse(unwrapped.text);
    if (isPlainObject(parsed)) {
      if (typeof parsed.answer_markdown === "string" && parsed.answer_markdown.trim().length > 0) {
        return parsed.answer_markdown.trim();
      }
      if (typeof parsed.updated_markdown === "string" && parsed.updated_markdown.trim().length > 0) {
        return parsed.updated_markdown.trim();
      }
      if (typeof parsed.draft_markdown === "string" && parsed.draft_markdown.trim().length > 0) {
        return parsed.draft_markdown.trim();
      }
    }
  } catch {
    // Fall back to streaming partial extractor or cleaned plain markdown.
  }
  const partial = extractPartialJsonStringField(unwrapped.text, "answer_markdown");
  if (partial && partial.trim().length > 0) {
    return partial.trim();
  }
  return stripOnlineSynthesisThinking(rawOutput).trim();
}

/**
 * Builds deterministic `ReconciliationResult` metadata for a plain-markdown
 * `online_direct` synthesis answer so citations, UI pills, and storage stay
 * unified with offline-reconciled turns without spending tokens on a JSON wrapper.
 */
export function buildDeterministicOnlineSynthesisResult(
  answerMarkdown: string,
  retrievedFacts: readonly RetrievedCheckFact[],
): ReconciliationResult {
  const changes: ReconciliationChange[] = [];
  const unresolvedCheckIds: string[] = [];

  for (const fact of retrievedFacts) {
    if (fact.status === "ok" && fact.fact && fact.fact.trim().length > 0) {
      const validUrls = fact.source_urls.filter((u) => isValidHttpUri(u));
      const cleanSummary = fact.fact.trim().slice(0, 260);
      changes.push({
        check_id: fact.check_id,
        outcome: "filled",
        summary: cleanSummary,
        source_urls: validUrls,
      });
    } else {
      unresolvedCheckIds.push(fact.check_id);
    }
  }

  return {
    schema_version: "1.0",
    status: unresolvedCheckIds.length > 0 ? "partially_resolved" : "updated_slots",
    updated_markdown: answerMarkdown.trim(),
    changes,
    unresolved_check_ids: unresolvedCheckIds,
  };
}

/**
 * Parses output produced under `OFFLINE_DRAFT_ONLINE_FAST_PATH_JSON_SCHEMA`.
 *
 * - Branch 2 (plan-only early exit): non-empty `pending_checks` and no `draft_markdown`
 *   -> returns `{ kind: "plan_only", plan }` so the coordinator skips drafting and
 *   dispatches live search immediately.
 * - Branch 1 (or fallback full draft): validates through `repairOfflineDraftOutput`.
 */
export function parseOnlineFastPathOutput(rawOutput: string): OnlineFastPathParseResult {
  const unwrapped = unwrapRawJson(rawOutput);
  try {
    const parsedObj: unknown = JSON.parse(unwrapped.text);
    if (
      isPlainObject(parsedObj) &&
      !("draft_markdown" in parsedObj) &&
      Array.isArray(parsedObj.pending_checks) &&
      parsedObj.pending_checks.length > 0
    ) {
      const plan = extractCompletedPlanPrefix(unwrapped.text);
      if (plan !== null && plan.pending_checks.length > 0) {
        return { kind: "plan_only", plan };
      }
    }
  } catch {
    // Fall through to standard draft validation / repair.
  }
  return { kind: "full_draft", repair: repairOfflineDraftOutput(rawOutput) };
}

export function validateReconciliation(
  rawOutput: string,
  expectedCheckIds?: ReadonlySet<string> | null,
): ReconciliationValidationResult {
  const unwrapped = unwrapRawJson(rawOutput);
  let parsedRaw: unknown;
  try {
    parsedRaw = JSON.parse(unwrapped.text);
  } catch (err) {
    return {
      isValid: false,
      parsed: null,
      schemaErrors: [`Invalid JSON object: ${err instanceof Error ? err.message : String(err)}`],
      semanticErrors: [],
      usedMarkdownFence: unwrapped.usedFence,
      strippedThinkingWrapper: unwrapped.strippedThink,
    };
  }
  if (!isPlainObject(parsedRaw)) {
    return {
      isValid: false,
      parsed: null,
      schemaErrors: ["Root JSON value must be an object."],
      semanticErrors: [],
      usedMarkdownFence: unwrapped.usedFence,
      strippedThinkingWrapper: unwrapped.strippedThink,
    };
  }

  const schemaErrors: string[] = [];
  const semanticErrors: string[] = [];
  const keys = Object.keys(parsedRaw);

  const missing = [...RECONCILE_REQUIRED_KEYS].filter((k) => !(k in parsedRaw)).sort();
  if (missing.length > 0) schemaErrors.push(`Missing required keys: ${missing.join(", ")}`);
  const extra = keys.filter((k) => !RECONCILE_REQUIRED_KEYS.has(k)).sort();
  if (extra.length > 0) schemaErrors.push(`Unexpected keys: ${extra.join(", ")}`);

  const version = strictString(parsedRaw.schema_version, "schema_version", schemaErrors);
  if (version !== null && version !== "1.0") {
    schemaErrors.push(`Unsupported schema_version: ${version}`);
  }
  const status = strictString(parsedRaw.status, "status", schemaErrors);
  if (status !== null && !ALLOWED_RECONCILE_STATUSES.has(status)) {
    schemaErrors.push(`Invalid status: ${status}`);
  }
  const updatedMd = strictString(parsedRaw.updated_markdown, "updated_markdown", schemaErrors);
  if (updatedMd !== null && updatedMd.trim().length === 0) {
    schemaErrors.push("updated_markdown must be non-empty.");
  }

  const rawChanges = parsedRaw.changes;
  if (!Array.isArray(rawChanges)) schemaErrors.push("changes must be an array.");

  const rawUnresolved = parsedRaw.unresolved_check_ids;
  if (!Array.isArray(rawUnresolved)) schemaErrors.push("unresolved_check_ids must be an array.");

  const parsedChanges: ReconciliationChange[] = [];
  const changedIds = new Set<string>();
  if (Array.isArray(rawChanges)) {
    rawChanges.forEach((item, idx) => {
      if (!isPlainObject(item)) {
        schemaErrors.push(`changes[${idx}] must be an object.`);
        return;
      }
      const cMissing = [...CHANGE_REQUIRED_KEYS].filter((k) => !(k in item)).sort();
      if (cMissing.length > 0) schemaErrors.push(`changes[${idx}] missing: ${cMissing.join(", ")}`);
      const cExtra = Object.keys(item).filter((k) => !CHANGE_ALLOWED_KEYS.has(k)).sort();
      if (cExtra.length > 0) schemaErrors.push(`changes[${idx}] extra keys: ${cExtra.join(", ")}`);

      const checkId = strictString(item.check_id, `changes[${idx}].check_id`, schemaErrors);
      if (checkId !== null && !CHECK_ID_RE.test(checkId)) {
        schemaErrors.push(`Invalid check_id: ${checkId}`);
      }
      if (checkId !== null) {
        if (changedIds.has(checkId)) semanticErrors.push(`Duplicate change check_id: ${checkId}`);
        changedIds.add(checkId);
      }

      const outcome = strictString(item.outcome, `changes[${idx}].outcome`, schemaErrors);
      if (outcome !== null && !ALLOWED_CHANGE_OUTCOMES.has(outcome)) {
        schemaErrors.push(`Invalid outcome: ${outcome}`);
      }

      const summary = strictString(item.summary, `changes[${idx}].summary`, schemaErrors);
      if (summary !== null && (summary.trim().length === 0 || summary.length > 300)) {
        schemaErrors.push(`changes[${idx}].summary must be 1..300 chars.`);
      }

      const urls: string[] = [];
      let urlsValid = true;
      if ("source_urls" in item && item.source_urls !== undefined) {
        if (!Array.isArray(item.source_urls)) {
          schemaErrors.push(`changes[${idx}].source_urls must be an array.`);
          urlsValid = false;
        } else {
          item.source_urls.forEach((uItem, uIdx) => {
            const u = strictString(
              uItem,
              `changes[${idx}].source_urls[${uIdx}]`,
              schemaErrors,
            );
            if (u === null) {
              urlsValid = false;
            } else if (!isValidHttpUri(u)) {
              schemaErrors.push(`changes[${idx}].source_urls[${uIdx}] must be an http/https URI.`);
              urlsValid = false;
            } else {
              urls.push(u);
            }
          });
        }
      }

      if (checkId !== null && outcome !== null && summary !== null && urlsValid) {
        parsedChanges.push({
          check_id: checkId,
          outcome: outcome as ChangeOutcome,
          summary: summary.trim(),
          source_urls: urls,
        });
      }
    });
  }

  const unresolvedIds: string[] = [];
  if (Array.isArray(rawUnresolved)) {
    rawUnresolved.forEach((item, idx) => {
      const id = strictString(item, `unresolved_check_ids[${idx}]`, schemaErrors);
      if (id !== null) {
        if (!CHECK_ID_RE.test(id)) schemaErrors.push(`Invalid unresolved check id: ${id}`);
        unresolvedIds.push(id);
      }
    });
  }

  if (schemaErrors.length > 0) {
    return {
      isValid: false,
      parsed: null,
      schemaErrors,
      semanticErrors,
      usedMarkdownFence: unwrapped.usedFence,
      strippedThinkingWrapper: unwrapped.strippedThink,
    };
  }

  const md = updatedMd!;
  const st = status! as ReconciliationStatus;
  const unresolvedSet = new Set(unresolvedIds);
  const overlap = [...changedIds].filter((id) => unresolvedSet.has(id)).sort();
  if (overlap.length > 0) {
    semanticErrors.push(`Checks listed in both changes and unresolved_check_ids: ${overlap.join(", ")}`);
  }

  const remainingPlaceholders = new Set(extractPlaceholderIds(md));
  const leftoverResolved = [...remainingPlaceholders].filter((id) => !unresolvedSet.has(id)).sort();
  if (leftoverResolved.length > 0) {
    semanticErrors.push(`updated_markdown still contains resolved placeholders: ${leftoverResolved.join(", ")}`);
  }

  const hasPremiseInvalidated = parsedChanges.some((c) => c.outcome === "premise_invalidated");
  if (hasPremiseInvalidated && st !== "rewritten_premise_changed" && st !== "partially_resolved") {
    semanticErrors.push(
      "premise_invalidated outcome requires status 'rewritten_premise_changed' or 'partially_resolved'.",
    );
  }
  if (unresolvedSet.size > 0 && st !== "partially_resolved") {
    semanticErrors.push("Non-empty unresolved_check_ids requires status 'partially_resolved'.");
  }
  if (unresolvedSet.size === 0 && st === "partially_resolved") {
    semanticErrors.push("status 'partially_resolved' requires at least one unresolved_check_id.");
  }

  if (expectedCheckIds) {
    const accounted = new Set([...changedIds, ...unresolvedSet]);
    const missingIds = [...expectedCheckIds].filter((id) => !accounted.has(id)).sort();
    if (missingIds.length > 0) {
      semanticErrors.push(`Missing check IDs in reconciliation output: ${missingIds.join(", ")}`);
    }
  }

  const isValid = schemaErrors.length === 0 && semanticErrors.length === 0;
  return {
    isValid,
    parsed: isValid
      ? {
          schema_version: "1.0",
          status: st,
          updated_markdown: md,
          changes: parsedChanges,
          unresolved_check_ids: unresolvedIds,
        }
      : null,
    schemaErrors,
    semanticErrors,
    usedMarkdownFence: unwrapped.usedFence,
    strippedThinkingWrapper: unwrapped.strippedThink,
  };
}

/**
 * Runtime-only cross-field repair seam for `ReconciliationResultV1`.
 *
 * Strictly separate from `validateReconciliation` (which MUST remain strict for
 * evals and GRPO rewards). Repairs only cross-field metadata mismatches while
 * staying 100% faithful to `updated_markdown` – any `{{check:cN}}` placeholder
 * left in `updated_markdown` is moved into `unresolved_check_ids` and removed
 * from `changes`, never fabricated.
 */
export function repairReconciliationOutput(
  rawOutput: string,
  expectedCheckIds?: Set<string> | null,
): ReconciliationRepairResult {
  const initial = validateReconciliation(rawOutput, expectedCheckIds);
  if (initial.isValid) {
    return { validation: initial, repaired: false, repairNotes: [] };
  }

  const unwrapped = unwrapRawJson(rawOutput);
  let parsedObj: unknown;
  try {
    parsedObj = JSON.parse(unwrapped.text);
  } catch {
    return { validation: initial, repaired: false, repairNotes: [] };
  }
  if (typeof parsedObj !== "object" || parsedObj === null || Array.isArray(parsedObj)) {
    return { validation: initial, repaired: false, repairNotes: [] };
  }

  const obj = parsedObj as Record<string, unknown>;
  const updatedMd = typeof obj.updated_markdown === "string" ? obj.updated_markdown : "";
  if (updatedMd.trim().length === 0) {
    return { validation: initial, repaired: false, repairNotes: [] };
  }

  const repairNotes: string[] = [];
  const unresolvedSet = new Set<string>();

  if (Array.isArray(obj.unresolved_check_ids)) {
    for (const item of obj.unresolved_check_ids) {
      if (typeof item === "string" && CHECK_ID_RE.test(item)) {
        unresolvedSet.add(item);
      }
    }
  }

  // Any {{check:cN}} still sitting in updated_markdown is provably unresolved.
  for (const placeholderId of extractPlaceholderIds(updatedMd)) {
    if (CHECK_ID_RE.test(placeholderId) && !unresolvedSet.has(placeholderId)) {
      unresolvedSet.add(placeholderId);
      repairNotes.push(`Moved leftover placeholder '${placeholderId}' into unresolved_check_ids.`);
    }
  }

  const cleanChanges: ReconciliationChange[] = [];
  const seenChangeIds = new Set<string>();
  if (Array.isArray(obj.changes)) {
    for (const item of obj.changes) {
      if (typeof item !== "object" || item === null || Array.isArray(item)) continue;
      const c = item as Record<string, unknown>;
      const checkId = typeof c.check_id === "string" ? c.check_id : "";
      const outcome = typeof c.outcome === "string" ? c.outcome : "";
      const summary = typeof c.summary === "string" ? c.summary.trim() : "";
      if (!CHECK_ID_RE.test(checkId) || !ALLOWED_CHANGE_OUTCOMES.has(outcome)) continue;
      if (summary.length === 0 || summary.length > 300) continue;
      if (unresolvedSet.has(checkId)) {
        repairNotes.push(`Removed unresolved check '${checkId}' from changes array.`);
        continue;
      }
      if (seenChangeIds.has(checkId)) continue;
      seenChangeIds.add(checkId);
      const urls: string[] = [];
      if (Array.isArray(c.source_urls)) {
        for (const u of c.source_urls) {
          if (typeof u === "string" && isValidHttpUri(u)) {
            urls.push(u);
          }
        }
      }
      cleanChanges.push({
        check_id: checkId,
        outcome: outcome as ChangeOutcome,
        summary,
        source_urls: urls,
      });
    }
  }

  if (expectedCheckIds) {
    for (const expectedId of [...expectedCheckIds].sort()) {
      if (!seenChangeIds.has(expectedId) && !unresolvedSet.has(expectedId)) {
        unresolvedSet.add(expectedId);
        repairNotes.push(`Marked unaccounted check '${expectedId}' as unresolved.`);
      }
    }
  }

  const rawStatus = typeof obj.status === "string" ? obj.status : "";
  const hasPremiseInvalidated = cleanChanges.some((c) => c.outcome === "premise_invalidated");
  let status: ReconciliationStatus;
  if (unresolvedSet.size > 0) {
    status = "partially_resolved";
    if (rawStatus !== "partially_resolved") {
      repairNotes.push(`Adjusted status '${rawStatus || "missing"}' -> 'partially_resolved'.`);
    }
  } else if (hasPremiseInvalidated) {
    status = "rewritten_premise_changed";
    if (rawStatus !== "rewritten_premise_changed") {
      repairNotes.push(`Adjusted status '${rawStatus || "missing"}' -> 'rewritten_premise_changed'.`);
    }
  } else if (
    rawStatus === "verified_no_changes" ||
    rawStatus === "updated_slots" ||
    rawStatus === "rewritten_premise_changed"
  ) {
    status = rawStatus;
  } else {
    status = "updated_slots";
    repairNotes.push(`Adjusted status '${rawStatus || "missing"}' -> 'updated_slots'.`);
  }

  const repairedPayload: ReconciliationResult = {
    schema_version: "1.0",
    status,
    updated_markdown: updatedMd,
    changes: cleanChanges,
    unresolved_check_ids: [...unresolvedSet].sort(),
  };

  const revalidated = validateReconciliation(JSON.stringify(repairedPayload), expectedCheckIds);
  if (revalidated.isValid && revalidated.parsed) {
    return {
      validation: {
        ...revalidated,
        usedMarkdownFence: unwrapped.usedFence,
        strippedThinkingWrapper: unwrapped.strippedThink,
      },
      repaired: true,
      repairNotes,
    };
  }
  return { validation: initial, repaired: false, repairNotes: [] };
}

export const PRIVACY_QUERY_REWRITE_SYSTEM_PROMPT = `You are blinding web search queries on-device so zero personal or private details leave the phone.
Return ONLY a valid JSON object matching {"rewrites": [{"id": "c1", "query": "..."}]}.

Rules:
1. Rewrite ONLY the blocked check IDs listed in blocked_checks.
2. Remove ALL personal or private details (people's names, emails, phone numbers, addresses, IBANs, order/invoice/account IDs, internal project or company names).
3. Keep the public factual lookup concise and specific (3 to 120 characters) so a public web search can still answer the underlying fact.
4. Never include any private entity from the original prompt in the rewritten query.`;

export const PRIVACY_QUERY_REWRITE_JSON_SCHEMA = JSON.stringify({
  type: "object",
  additionalProperties: false,
  required: ["rewrites"],
  properties: {
    rewrites: {
      type: "array",
      items: {
        type: "object",
        additionalProperties: false,
        required: ["id", "query"],
        properties: {
          id: { type: "string", pattern: "^c[0-9]+$" },
          query: { type: "string", minLength: 3, maxLength: 240 },
        },
      },
    },
  },
});

export function buildPrivacyQueryRewriteUserPayload(
  originalUserPrompt: string,
  blockedChecks: readonly PendingCheck[],
  blockReasonsById: Readonly<Record<string, readonly string[]>>,
): string {
  return JSON.stringify({
    original_user_prompt: originalUserPrompt,
    blocked_checks: blockedChecks.map((c) => ({
      id: c.id,
      original_query: c.query,
      check_type: c.check_type,
      block_reasons: blockReasonsById[c.id] ?? [],
    })),
  });
}

export function parsePrivacyQueryRewriteResponse(
  rawOutput: string,
): Record<string, string> {
  const unwrapped = unwrapRawJson(rawOutput);
  let parsed: unknown;
  try {
    parsed = JSON.parse(unwrapped.text);
  } catch {
    return {};
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    return {};
  }
  const rewrites = (parsed as Record<string, unknown>).rewrites;
  if (!Array.isArray(rewrites)) {
    return {};
  }
  const out: Record<string, string> = {};
  for (const item of rewrites) {
    if (typeof item !== "object" || item === null || Array.isArray(item)) continue;
    const obj = item as Record<string, unknown>;
    const id = typeof obj.id === "string" ? obj.id.trim() : "";
    const query = typeof obj.query === "string" ? obj.query.trim() : "";
    if (CHECK_ID_RE.test(id) && query.length >= 3 && query.length <= 240) {
      out[id] = query;
    }
  }
  return out;
}

/**
 * Incrementally extracts and unescapes the string value of `fieldName` from an
 * in-progress JSON object buffer so mobile UIs stream clean prose live while
 * GBNF JSON decoding is still running.
 */
export function extractPartialJsonStringField(rawJson: string, fieldName: string): string | null {
  const keyToken = `"${fieldName}"`;
  const keyIdx = rawJson.indexOf(keyToken);
  if (keyIdx < 0) return null;
  let i = keyIdx + keyToken.length;
  const n = rawJson.length;
  while (i < n && /\s/.test(rawJson[i])) i += 1;
  if (i >= n || rawJson[i] !== ":") return null;
  i += 1;
  while (i < n && /\s/.test(rawJson[i])) i += 1;
  if (i >= n || rawJson[i] !== '"') return null;
  i += 1;

  let out = "";
  while (i < n) {
    const ch = rawJson[i];
    if (ch === '"') break;
    if (ch === "\\") {
      if (i + 1 >= n) break;
      const esc = rawJson[i + 1];
      switch (esc) {
        case '"': out += '"'; i += 2; break;
        case "\\": out += "\\"; i += 2; break;
        case "/": out += "/"; i += 2; break;
        case "n": out += "\n"; i += 2; break;
        case "r": out += "\r"; i += 2; break;
        case "t": out += "\t"; i += 2; break;
        case "b": out += "\b"; i += 2; break;
        case "f": out += "\f"; i += 2; break;
        case "u": {
          if (i + 6 > n) { i = n; break; }
          const code = Number.parseInt(rawJson.slice(i + 2, i + 6), 16);
          if (!Number.isNaN(code)) out += String.fromCharCode(code);
          i += 6;
          break;
        }
        default: out += esc; i += 2; break;
      }
    } else {
      out += ch;
      i += 1;
    }
  }
  return out;
}
