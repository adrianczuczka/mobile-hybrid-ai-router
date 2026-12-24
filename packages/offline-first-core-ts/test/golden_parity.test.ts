import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  OFFLINE_DRAFT_ONLINE_FAST_PATH_JSON_SCHEMA,
  ONLINE_SYNTHESIS_JSON_SCHEMA,
  OfflineUncertaintyCalibrator,
  TTL_24H_MS,
  buildDeterministicOnlineSynthesisResult,
  buildLineDiff,
  extractCompletedPlanPrefix,
  extractPartialJsonStringField,
  extractPromptPrivateCandidates,
  gatePendingChecks,
  isStaleTtl24h,
  parseClaimSegments,
  parseOnlineFastPathOutput,
  parseOnlineSynthesisResponse,
  parsePrivacyQueryRewriteResponse,
  renderPlainTextWithClaimChips,
  repairOfflineDraftOutput,
  repairReconciliationOutput,
  resolveCheckChipState,
  stripOnlineSynthesisThinking,
  validateOfflineDraft,
  validateReconciliation,
  type PendingCheck,
} from "../src/index.ts";

interface GoldenDraftVector {
  name: string;
  user_prompt: string;
  raw_output: string;
  expected_valid: boolean;
  expected_stripped_think: boolean;
  expected_fenced: boolean;
  max_entropy?: number | null;
  prefix8_entropy?: number | null;
  expected_calibrated_prob?: number | null;
  expected_action?: string | null;
}

interface GoldenPrivacyVector {
  name: string;
  user_prompt: string;
  checks: Array<{ id: string; query: string }>;
  expected_allowed_ids: string[];
  expected_blocked_ids: string[];
  expected_candidates: string[];
}

interface GoldenReconcileVector {
  name: string;
  expected_check_ids: string[];
  raw_output: string;
  expected_valid: boolean;
}

interface GoldenVectorSuite {
  schema_version: string;
  calibrator_file: string;
  draft_vectors: GoldenDraftVector[];
  privacy_vectors: GoldenPrivacyVector[];
  reconcile_vectors: GoldenReconcileVector[];
}

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SHARED_DIR = path.resolve(__dirname, "../../../shared/offline_first");

function loadGoldenSuite(): GoldenVectorSuite {
  const raw = fs.readFileSync(path.join(SHARED_DIR, "golden_vectors_v1.json"), "utf8");
  return JSON.parse(raw) as GoldenVectorSuite;
}

function loadCalibrator(fileName: string): OfflineUncertaintyCalibrator {
  const raw = fs.readFileSync(path.join(SHARED_DIR, fileName), "utf8");
  return OfflineUncertaintyCalibrator.fromJsonText(raw);
}

test("draft_vectors match Python and Kotlin golden parity within 1e-12 and < 1.0 ms latency", () => {
  const suite = loadGoldenSuite();
  const calibrator = loadCalibrator(suite.calibrator_file);

  assert.ok(suite.draft_vectors.length >= 9, "Expected full golden draft_vectors suite");

  let entropyPresentCount = 0;
  let entropyAbsentCount = 0;
  let maxDelta = 0;

  for (const vec of suite.draft_vectors) {
    const res = validateOfflineDraft(vec.raw_output);
    assert.equal(res.isValid, vec.expected_valid, `valid mismatch on ${vec.name}`);
    assert.equal(
      res.strippedThinkingWrapper,
      vec.expected_stripped_think,
      `think strip mismatch on ${vec.name}`,
    );
    assert.equal(
      res.usedMarkdownFence,
      vec.expected_fenced,
      `fence mismatch on ${vec.name}`,
    );

    if (vec.expected_valid && vec.expected_calibrated_prob != null) {
      const parsed = res.parsed;
      assert.ok(parsed, `expected parsed draft on ${vec.name}`);
      if (!parsed) {
        throw new Error(`expected parsed draft on ${vec.name}`);
      }
      const maxEnt = vec.max_entropy ?? null;
      const prefixEnt = vec.prefix8_entropy ?? null;
      if (maxEnt !== null || prefixEnt !== null) {
        entropyPresentCount += 1;
      } else {
        entropyAbsentCount += 1;
      }

      // Warm up V8 JIT and regex caches before measuring steady-state latency.
      for (let i = 0; i < 50; i += 1) {
        calibrator.scoreDraft(parsed, vec.user_prompt, maxEnt, prefixEnt);
      }

      let totalMs = 0;
      let decision = calibrator.scoreDraft(parsed, vec.user_prompt, maxEnt, prefixEnt);
      for (let i = 0; i < 100; i += 1) {
        decision = calibrator.scoreDraft(parsed, vec.user_prompt, maxEnt, prefixEnt);
        totalMs += decision.latencyMs;
      }

      const meanMs = totalMs / 100;
      const delta = Math.abs(decision.calibratedProbability - vec.expected_calibrated_prob);
      maxDelta = Math.max(maxDelta, delta);

      assert.ok(
        delta <= 1e-12,
        `Calibrator parity exceeded 1e-12 on ${vec.name}: ts=${decision.calibratedProbability}, golden=${vec.expected_calibrated_prob}, delta=${delta}`,
      );
      assert.equal(decision.action, vec.expected_action, `action mismatch on ${vec.name}`);
      assert.ok(
        meanMs < 1.0,
        `Calibrator steady-state mean latency exceeded 1.0 ms on ${vec.name}: ${meanMs} ms`,
      );
    }
  }

  assert.ok(entropyPresentCount >= 4, "Expected >= 4 has_entropy=1 draft vectors");
  assert.ok(entropyAbsentCount >= 3, "Expected >= 3 has_entropy=0 fallback draft vectors");
  assert.ok(maxDelta <= 1e-12, `Max delta ${maxDelta} must be <= 1e-12`);
});

test("privacy_vectors match allowed IDs, blocked IDs, and extracted candidates", () => {
  const suite = loadGoldenSuite();
  assert.ok(suite.privacy_vectors.length >= 4, "Expected full golden privacy_vectors suite");

  for (const vec of suite.privacy_vectors) {
    const checks: PendingCheck[] = vec.checks.map((c) => ({
      id: c.id,
      query: c.query,
      check_type: "live_fact",
      invalidation_scope: "slot_fill",
      model_uncertainty: 0.9,
    }));

    const outcome = gatePendingChecks(checks, vec.user_prompt);
    assert.deepEqual(
      outcome.allowedChecks.map((c) => c.id),
      vec.expected_allowed_ids,
      `allowed IDs mismatch on ${vec.name}`,
    );
    assert.deepEqual(
      outcome.report.blockedCheckIds,
      vec.expected_blocked_ids,
      `blocked IDs mismatch on ${vec.name}`,
    );

    const candidates = extractPromptPrivateCandidates(vec.user_prompt);
    assert.deepEqual(
      new Set(candidates),
      new Set(vec.expected_candidates),
      `extracted candidates mismatch on ${vec.name}`,
    );
  }
});

test("reconcile_vectors match golden validity expectations", () => {
  const suite = loadGoldenSuite();
  assert.ok(suite.reconcile_vectors.length >= 7, "Expected full golden reconcile_vectors suite");

  for (const vec of suite.reconcile_vectors) {
    const res = validateReconciliation(vec.raw_output, new Set(vec.expected_check_ids));
    assert.equal(res.isValid, vec.expected_valid, `reconcile valid mismatch on ${vec.name}`);
  }
});

test("buildLineDiff produces exact LCS diff for slot fills and premise rewrites", () => {
  const before = "Hi Dana,\nMeet at Bistro Lumiere tonight.\nStatus: {{check:c1}}";
  const after = "Hi Dana,\nPick another Soho spot – Bistro Lumiere permanently closed.";
  const diff = buildLineDiff(before, after);

  assert.deepEqual(diff, [
    { kind: "unchanged", text: "Hi Dana," },
    { kind: "removed", text: "Meet at Bistro Lumiere tonight." },
    { kind: "removed", text: "Status: {{check:c1}}" },
    {
      kind: "added",
      text: "Pick another Soho spot – Bistro Lumiere permanently closed.",
    },
  ]);

  // Verify CRLF normalization and identical inputs
  const same = buildLineDiff("Line 1\r\nLine 2", "Line 1\nLine 2");
  assert.deepEqual(same, [
    { kind: "unchanged", text: "Line 1" },
    { kind: "unchanged", text: "Line 2" },
  ]);
});

test("extractPartialJsonStringField streams escaped prose incrementally", () => {
  assert.equal(extractPartialJsonStringField('{"schema_version":"1.0"', "draft_markdown"), null);

  const partial =
    '{"schema_version":"1.0","draft_markdown":"Line 1\\nRate: \\"2.25%\\" \\u2013 {{check:c1}}';
  assert.equal(
    extractPartialJsonStringField(partial, "draft_markdown"),
    'Line 1\nRate: "2.25%" – {{check:c1}}',
  );

  // Truncated escape sequence at buffer tail should not throw or leak backslash
  const truncatedEscape = '{"draft_markdown":"Hello\\';
  assert.equal(extractPartialJsonStringField(truncatedEscape, "draft_markdown"), "Hello");

  const truncatedUnicode = '{"draft_markdown":"Dash \\u20';
  assert.equal(extractPartialJsonStringField(truncatedUnicode, "draft_markdown"), "Dash ");

  // Completed field stops cleanly at closing quote
  const complete = '{"draft_markdown":"Done.","answer_grounding":"user_text_only"}';
  assert.equal(extractPartialJsonStringField(complete, "draft_markdown"), "Done.");
});

test("3-state claimRenderer strips raw {{check:}} tokens into Pending, No live results, Verified, and Blocked chips", () => {
  const checks = [
    {
      id: "c1",
      checkType: "live_fact",
      allowedByPrivacyGate: true,
      status: "pending",
    },
    {
      id: "c2",
      checkType: "static_verification",
      allowedByPrivacyGate: true,
      status: "synced",
    },
    {
      id: "c3",
      checkType: "live_fact",
      allowedByPrivacyGate: false,
      status: "blocked_privacy",
    },
    {
      id: "c4",
      checkType: "external_status",
      allowedByPrivacyGate: true,
      status: "no_results",
    },
    {
      id: "c5",
      checkType: "live_fact",
      allowedByPrivacyGate: true,
      status: "synced_override",
    },
  ];

  const markdown =
    "Rate: {{check:c1}}, fact: {{check:c2}}, private: {{check:c3}}, empty: {{check:c4}}, override: {{check:c5}}, unknown: {{check:c9}}.";
  const segments = parseClaimSegments(markdown, checks);
  const plain = renderPlainTextWithClaimChips(markdown, checks);

  assert.equal(plain.includes("{{check:"), false, "Raw {{check:}} token must never leak");
  assert.ok(plain.includes("[Pending check · c1]"));
  assert.ok(plain.includes("[Verified · c2]"));
  assert.ok(plain.includes("[Blocked by privacy · c3]"));
  assert.ok(plain.includes("[No live results · c4]"));
  assert.ok(plain.includes("[Verified · c5]"));
  assert.ok(plain.includes("[Pending check · c9]"));

  const claimSegments = segments.filter((s) => s.type === "claim");
  assert.equal(claimSegments.length, 6);
  assert.deepEqual(resolveCheckChipState("c1", checks), {
    checkId: "c1",
    label: "Pending check · c1",
    state: "pending",
  });
  assert.deepEqual(resolveCheckChipState("c2", checks), {
    checkId: "c2",
    label: "Verified · c2",
    state: "verified",
  });
  assert.deepEqual(resolveCheckChipState("c3", checks), {
    checkId: "c3",
    label: "Blocked by privacy · c3",
    state: "blocked_privacy",
  });
  assert.deepEqual(resolveCheckChipState("c4", checks), {
    checkId: "c4",
    label: "No live results · c4",
    state: "pending",
  });
  assert.deepEqual(resolveCheckChipState("c5", checks), {
    checkId: "c5",
    label: "Verified · c5",
    state: "verified",
  });
  assert.deepEqual(resolveCheckChipState("c9", checks), {
    checkId: "c9",
    label: "Pending check · c9",
    state: "pending",
  });

  // Also verify allowedByPrivacyGate=false alone triggers blocked_privacy even if status is pending
  assert.deepEqual(
    resolveCheckChipState("c10", [{ id: "c10", allowedByPrivacyGate: false, status: "pending" }]),
    {
      checkId: "c10",
      label: "Blocked by privacy · c10",
      state: "blocked_privacy",
    },
  );
});

test("isStaleTtl24h flags only unreconciled live_fact/external_status checks >= 24h old", () => {
  const nowMs = 1_800_000_000_000;
  const exactly24h = nowMs - TTL_24H_MS;
  const olderThan24h = nowMs - TTL_24H_MS - 60_000;
  const freshMs = nowMs - 60_000;

  assert.equal(
    isStaleTtl24h(
      {
        createdAtMs: olderThan24h,
        isReconciled: false,
        checks: [{ checkType: "live_fact" }],
      },
      nowMs,
    ),
    true,
  );
  assert.equal(
    isStaleTtl24h(
      {
        createdAtMs: exactly24h,
        isReconciled: false,
        checks: [{ check_type: "external_status" }],
      },
      nowMs,
    ),
    true,
  );
  assert.equal(
    isStaleTtl24h(
      {
        createdAtMs: freshMs,
        isReconciled: false,
        checks: [{ checkType: "live_fact" }],
      },
      nowMs,
    ),
    false,
  );
  assert.equal(
    isStaleTtl24h(
      {
        createdAtMs: olderThan24h,
        isReconciled: true,
        checks: [{ checkType: "live_fact" }],
      },
      nowMs,
    ),
    false,
  );
  assert.equal(
    isStaleTtl24h(
      {
        createdAtMs: olderThan24h,
        isReconciled: false,
        checks: [{ checkType: "static_verification" }, { checkType: "version_or_api" }],
      },
      nowMs,
    ),
    false,
  );
  assert.equal(
    isStaleTtl24h(
      {
        createdAtMs: 0,
        isReconciled: false,
        checks: [{ checkType: "live_fact" }],
      },
      nowMs,
    ),
    false,
  );
});

test("repairReconciliationOutput repairs leftover placeholders while keeping validateReconciliation strict", () => {
  const brokenOffTopicJson = JSON.stringify({
    schema_version: "1.0",
    status: "partially_resolved",
    updated_markdown:
      "As of my offline knowledge, a recent stable release is React Native 0.76; verifying online: {{check:c1}}.",
    changes: [
      {
        check_id: "c1",
        outcome: "premise_invalidated",
        summary: "Retrieved fact did not contain the version.",
        source_urls: ["https://en.wikipedia.org/wiki/React_Native"],
      },
    ],
    unresolved_check_ids: [],
  });

  // Strict validator MUST continue rejecting this for honest evals and GRPO rewards
  const strictRes = validateReconciliation(brokenOffTopicJson, new Set(["c1"]));
  assert.equal(strictRes.isValid, false);

  // Runtime repair moves leftover {{check:c1}} into unresolved_check_ids without fabricating facts
  const repaired = repairReconciliationOutput(brokenOffTopicJson, new Set(["c1"]));
  assert.equal(repaired.repaired, true);
  assert.equal(repaired.validation.isValid, true);
  assert.ok(repaired.validation.parsed);
  assert.equal(repaired.validation.parsed?.status, "partially_resolved");
  assert.deepEqual(repaired.validation.parsed?.changes, []);
  assert.deepEqual(repaired.validation.parsed?.unresolved_check_ids, ["c1"]);
  assert.ok(repaired.repairNotes.length >= 1);

  // Clean rewrite response parser ignores malformed entries and returns valid check IDs
  const parsedRewrites = parsePrivacyQueryRewriteResponse(
    JSON.stringify({
      rewrites: [
        { id: "c1", query: "current ECB deposit facility rate" },
        { id: "bad", query: "ignored" },
        { id: "c2", query: "x" },
      ],
    }),
  );
  assert.deepEqual(parsedRewrites, { c1: "current ECB deposit facility rate" });
});

test("mixed_memory_and_checks allows clean provisional prose without placeholder while deferred_to_checks stays strict", () => {
  const provisionalBaseline = JSON.stringify({
    schema_version: "1.0",
    answer_grounding: "mixed_memory_and_checks",
    offline_uncertainty: 0.92,
    pending_checks: [
      {
        id: "c1",
        query: "latest stable Kotlin version",
        check_type: "version_or_api",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.92,
      },
    ],
    draft_markdown:
      "As of my offline knowledge, the latest stable Kotlin release I know is 2.1, though I'll need to check online to be sure.",
  });
  assert.equal(validateOfflineDraft(provisionalBaseline).isValid, true);

  const missingPlaceholder = JSON.stringify({
    schema_version: "1.0",
    draft_markdown: "I'll look up the current ECB deposit rate once back online.",
    answer_grounding: "deferred_to_checks",
    offline_uncertainty: 0.92,
    pending_checks: [
      {
        id: "c1",
        query: "current ECB deposit facility rate",
        check_type: "live_fact",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.92,
      },
    ],
  });

  // Strict validator MUST reject unreferenced non-static check IDs on deferred_to_checks
  assert.equal(validateOfflineDraft(missingPlaceholder).isValid, false);

  // Runtime repair appends {{check:c1}} cleanly so the turn can verify online
  const repaired = repairOfflineDraftOutput(missingPlaceholder);
  assert.equal(repaired.repaired, true);
  assert.equal(repaired.validation.isValid, true);
  assert.ok(repaired.validation.parsed?.draft_markdown.includes("{{check:c1}}"));
  assert.equal(repaired.validation.parsed?.pending_checks.length, 1);
});

test("extractCompletedPlanPrefix detects completed pending_checks mid-stream and ignores draft-first", () => {
  const incomplete =
    '{"schema_version":"1.0","answer_grounding":"deferred_to_checks","offline_uncertainty":0.92,"pending_checks":[{"id":"c1","query":"latest [stable] Kotlin';
  assert.equal(extractCompletedPlanPrefix(incomplete), null);

  const planCompleteBeforeDraft =
    '{"schema_version":"1.0","answer_grounding":"deferred_to_checks","offline_uncertainty":0.92,"pending_checks":[{"id":"c1","query":"latest [stable] Kotlin version","check_type":"version_or_api","invalidation_scope":"slot_fill","model_uncertainty":0.92}],"draft_markdown":"As of';
  const parsed = extractCompletedPlanPrefix(planCompleteBeforeDraft);
  assert.ok(parsed);
  assert.equal(parsed?.answer_grounding, "deferred_to_checks");
  assert.equal(parsed?.pending_checks.length, 1);
  assert.equal(parsed?.pending_checks[0]?.query, "latest [stable] Kotlin version");

  // Draft-first streams must return null
  const draftFirst =
    '{"schema_version":"1.0","draft_markdown":"Hi","answer_grounding":"user_text_only","offline_uncertainty":0.05,"pending_checks":[]}';
  assert.equal(extractCompletedPlanPrefix(draftFirst), null);
});

test("parseOnlineFastPathOutput handles conditional GBNF Branch 2 plan-only and Branch 1 full local draft", () => {
  const schema = JSON.parse(OFFLINE_DRAFT_ONLINE_FAST_PATH_JSON_SCHEMA) as { anyOf: unknown[] };
  assert.equal(schema.anyOf.length, 2);

  // Branch 2: non-empty pending_checks closed immediately with no draft_markdown
  const branch2 = JSON.stringify({
    schema_version: "1.0",
    answer_grounding: "deferred_to_checks",
    offline_uncertainty: 0.94,
    pending_checks: [
      {
        id: "c1",
        query: "latest stable Kotlin version",
        check_type: "version_or_api",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.94,
      },
    ],
  });
  const res2 = parseOnlineFastPathOutput(branch2);
  assert.equal(res2.kind, "plan_only");
  if (res2.kind === "plan_only") {
    assert.equal(res2.plan.pending_checks.length, 1);
    assert.equal(res2.plan.pending_checks[0]?.id, "c1");
  }

  // Branch 1: pure local with empty pending_checks and full draft_markdown
  const branch1 = JSON.stringify({
    schema_version: "1.0",
    answer_grounding: "user_text_only",
    offline_uncertainty: 0.04,
    pending_checks: [],
    draft_markdown: "Here is your concise summary.",
  });
  const res1 = parseOnlineFastPathOutput(branch1);
  assert.equal(res1.kind, "full_draft");
  if (res1.kind === "full_draft") {
    assert.equal(res1.repair.validation.isValid, true);
    assert.equal(res1.repair.validation.parsed?.draft_markdown, "Here is your concise summary.");
  }

  // Online-direct deterministic metadata builder + thinking stripper
  assert.equal(stripOnlineSynthesisThinking("<think>reasoning</think>\nKotlin 2.5.0."), "Kotlin 2.5.0.");
  const synth = buildDeterministicOnlineSynthesisResult("The latest stable Kotlin release is 2.5.0.", [
    {
      check_id: "c1",
      status: "ok",
      fact: "Kotlin 2.5.0 is the latest stable release.",
      source_urls: ["https://kotlinlang.org/docs/releases.html"],
    },
  ]);
  assert.equal(synth.status, "updated_slots");
  assert.equal(synth.changes.length, 1);
  assert.deepEqual(synth.changes[0]?.source_urls, ["https://kotlinlang.org/docs/releases.html"]);
  assert.deepEqual(synth.unresolved_check_ids, []);
});

test("ONLINE_SYNTHESIS_JSON_SCHEMA and parseOnlineSynthesisResponse unwrap answer_markdown cleanly", () => {
  const schema = JSON.parse(ONLINE_SYNTHESIS_JSON_SCHEMA) as {
    required: string[];
    properties: Record<string, unknown>;
  };
  assert.deepEqual(schema.required, ["answer_markdown"]);
  assert.ok("answer_markdown" in schema.properties);

  assert.equal(
    parseOnlineSynthesisResponse('{"answer_markdown":"The latest stable Kotlin release is 2.5.0."}'),
    "The latest stable Kotlin release is 2.5.0.",
  );
  assert.equal(
    parseOnlineSynthesisResponse(
      '<think>check snippet</think>\n{"answer_markdown":"Kotlin 2.5.0 is the latest stable release."}',
    ),
    "Kotlin 2.5.0 is the latest stable release.",
  );
  // Truncated JSON string fallback extracts streamed text without leaking raw JSON braces
  assert.equal(
    parseOnlineSynthesisResponse('{"answer_markdown":"The latest stable Kotlin release is 2.5.0'),
    "The latest stable Kotlin release is 2.5.0",
  );
  // Plain text fallback passes prose through unchanged
  assert.equal(
    parseOnlineSynthesisResponse("The latest stable Kotlin release is 2.5.0."),
    "The latest stable Kotlin release is 2.5.0.",
  );
});
