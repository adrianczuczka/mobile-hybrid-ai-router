import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  OFFLINE_DRAFT_JSON_SCHEMA,
  OfflineUncertaintyCalibrator,
} from "../../packages/offline-first-core-ts/src/index.ts";
import { OfflineFirstCoordinator } from "../src/coordinator/OfflineFirstCoordinator.ts";
import {
  BackgroundModelDownloader,
  makeModelDownloadTaskId,
  type BackgroundDownloaderBinding,
  type NativeDownloadTaskLike,
} from "../src/engine/BackgroundModelDownloader.ts";
import {
  LlamaRnLocalLlmEngine,
  ModelCatalog,
  OpenAiCompatLocalLlmEngine,
  computeTopKEntropy,
  sanitizeJsonSchemaForLlamaCpp,
  validateDownloadedModelFile,
  type ConstrainedGenerationOptions,
  type EngineState,
  type EngineStateListener,
  type LlamaRnCompletionParams,
  type LlamaRnContext,
  type LlamaRnInitParams,
  type LocalLlmEngine,
  type LocalModelConfig,
  type LocalStreamEvent,
} from "../src/engine/LocalLlmEngine.ts";
import {
  buildBoundedConversationHistory,
  cleanSupersededOfflineDraft,
  formatHumanClaimBadge,
  isLongOfflineDraft,
  resolveStatusPill,
  stripRedundantEditorialPrefix,
  type ChatTurnView,
} from "../src/ui/types.ts";
import {
  LiveOfflineCheckSearchGateway,
  parseDuckDuckGoHtmlResults,
  parseSerperSearchResults,
  resolveSearchBackendUrl,
  type OfflineCheckSearchClient,
  type PublicSearchSnippet,
} from "../src/search/OfflineCheckSearchGateway.ts";
import {
  ExpoSqliteOfflineDraftStore,
  InMemoryOfflineDraftStore,
  type ExpoSqliteDatabaseLike,
} from "../src/storage/OfflineDraftStore.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CALIBRATOR_JSON_PATH = path.resolve(
  __dirname,
  "../../shared/offline_first/v12_grpo_q4km_calibrator.json",
);
const BUNDLED_CALIBRATOR = OfflineUncertaintyCalibrator.fromJsonText(
  fs.readFileSync(CALIBRATOR_JSON_PATH, "utf8"),
);

interface ScriptedResponse {
  chunks: string[];
  maxTokenEntropy?: number | null;
  prefix8TokenEntropy?: number | null;
  meanTokenLogprob?: number | null;
}

class ScriptedLocalLlmEngine implements LocalLlmEngine {
  readonly runtimeId = "scripted_test_engine";
  readonly calls: ConstrainedGenerationOptions[] = [];

  private state: EngineState = {
    kind: "ready",
    runtime: "scripted_test_engine",
    modelId: ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id,
    activeBackend: "metal",
  };
  private readonly queue: ScriptedResponse[];
  private readonly listeners = new Set<EngineStateListener>();

  constructor(responses: ScriptedResponse[]) {
    this.queue = [...responses];
  }

  getState(): EngineState {
    return this.state;
  }

  subscribe(listener: EngineStateListener): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  async loadModel(_config: LocalModelConfig): Promise<void> {
    // Already ready in test double.
  }

  async generateConstrainedStream(
    options: ConstrainedGenerationOptions,
    onEvent: (event: LocalStreamEvent) => void,
  ): Promise<void> {
    this.calls.push(options);
    const next = this.queue.shift();
    if (!next) {
      throw new Error("No scripted response queued for ScriptedLocalLlmEngine.");
    }
    let fullText = "";
    next.chunks.forEach((chunk, idx) => {
      fullText += chunk;
      onEvent({ type: "token", text: chunk, tokenIndex: idx });
    });
    onEvent({
      type: "completed",
      fullText,
      tokenCount: next.chunks.length,
      ttftMs: 12.0,
      totalLatencyMs: 42.0,
      decodeTokensPerSec: 35.0,
      meanTokenLogprob: next.meanTokenLogprob ?? -0.45,
      maxTokenEntropy: next.maxTokenEntropy ?? null,
      prefix8TokenEntropy: next.prefix8TokenEntropy ?? null,
      cancelled: false,
    });
  }

  async cancelActiveGeneration(): Promise<void> {}
  async unload(): Promise<void> {
    this.state = { kind: "unloaded" };
  }
  async close(): Promise<void> {
    await this.unload();
  }
}

class SpySearchClient implements OfflineCheckSearchClient {
  readonly queries: string[] = [];
  private readonly responder: (query: string) => PublicSearchSnippet[];

  constructor(responder: (query: string) => PublicSearchSnippet[]) {
    this.responder = responder;
  }

  async searchPublicFact(query: string, _maxResults = 3): Promise<PublicSearchSnippet[]> {
    this.queries.push(query);
    return this.responder(query);
  }
}

function makeHttpResponse(status: number, body: string): Response {
  return new Response(body, {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

test("PII blocking + partial reconciliation sends only blinded query and produces line diff", async () => {
  const draftJson = JSON.stringify({
    schema_version: "1.0",
    draft_markdown:
      "Hi Sarah Jenkins,\n\nInvoice INV-998811 status: {{check:c1}}.\nCurrent ECB deposit facility rate: {{check:c2}}.",
    answer_grounding: "deferred_to_checks",
    offline_uncertainty: 0.91,
    pending_checks: [
      {
        id: "c1",
        query: "Sarah Jenkins INV-998811 invoice status",
        check_type: "external_status",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.9,
      },
      {
        id: "c2",
        query: "current ECB deposit facility rate",
        check_type: "live_fact",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.92,
      },
    ],
  });

  const reconcileJson = JSON.stringify({
    schema_version: "1.0",
    status: "partially_resolved",
    updated_markdown:
      "Hi Sarah Jenkins,\n\nInvoice INV-998811 status: {{check:c1}}.\nCurrent ECB deposit facility rate: 2.25%.",
    changes: [
      {
        check_id: "c2",
        outcome: "filled",
        summary: "Filled ECB deposit facility rate as 2.25%.",
        source_urls: ["https://www.ecb.europa.eu/stats/policy_and_exchange_rates/key_ecb_interest_rates/html/index.en.html"],
      },
    ],
    unresolved_check_ids: ["c1"],
  });

  // Chunk the draft JSON to verify incremental partial markdown extraction.
  const chunks = [
    draftJson.slice(0, 45),
    draftJson.slice(45, 95),
    draftJson.slice(95, 160),
    draftJson.slice(160),
  ];

  const engine = new ScriptedLocalLlmEngine([
    { chunks, maxTokenEntropy: null, prefix8TokenEntropy: null },
    { chunks: [reconcileJson] },
  ]);
  const store = new InMemoryOfflineDraftStore();
  const search = new SpySearchClient((query) => {
    if (query.includes("ECB")) {
      return [
        {
          title: "Key ECB interest rates",
          snippet: "The deposit facility rate is 2.25%.",
          sourceUrl:
            "https://www.ecb.europa.eu/stats/policy_and_exchange_rates/key_ecb_interest_rates/html/index.en.html",
        },
      ];
    }
    return [];
  });

  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: engine,
    queueRepository: store,
    searchClient: search,
    calibratorProvider: () => BUNDLED_CALIBRATOR,
    wallClockMs: () => 1_700_000_000_000,
  });

  const partialDrafts: string[] = [];
  const draftResult = await coordinator.draftOffline({
    turnId: "turn-pii-partial",
    userPrompt:
      "Draft an email for client Sarah Jenkins about invoice INV-998811 and include the current ECB deposit facility rate.",
    onPartialDraft: (p) => partialDrafts.push(p),
  });

  assert.ok(partialDrafts.length >= 2, "Expected progressive partial draft_markdown updates");
  assert.equal(draftResult.record.status, "draft_needs_check");
  assert.equal(draftResult.record.checks.length, 2);
  assert.equal(draftResult.record.checks[0].id, "c1");
  assert.equal(draftResult.record.checks[0].allowedByPrivacyGate, false);
  assert.equal(draftResult.record.checks[0].status, "blocked_privacy");
  assert.ok(draftResult.record.checks[0].blockReasons.length > 0);
  assert.equal(draftResult.record.checks[1].id, "c2");
  assert.equal(draftResult.record.checks[1].allowedByPrivacyGate, true);
  assert.equal(draftResult.record.checks[1].status, "pending");
  assert.ok(
    draftResult.warnings.some((w) => w.includes("Privacy Firewall blocked 1 check(s)")),
  );

  const syncResult = await coordinator.syncAndReconcile({
    turnId: "turn-pii-partial",
    isOnline: true,
  });

  assert.deepEqual(search.queries, ["current ECB deposit facility rate"]);
  assert.equal(syncResult.record.status, "reconciled_slots");
  assert.equal(syncResult.record.reconciliation?.status, "partially_resolved");
  assert.deepEqual(syncResult.record.reconciliation?.unresolved_check_ids, ["c1"]);
  assert.equal(syncResult.record.checks[0].status, "blocked_privacy");
  assert.equal(syncResult.record.checks[1].status, "synced");
  assert.ok(syncResult.diffLines.some((l) => l.kind === "removed" && l.text.includes("{{check:c2}}")));
  assert.ok(syncResult.diffLines.some((l) => l.kind === "added" && l.text.includes("2.25%")));
});

test("high-uncertainty empty-check draft becomes local_unverified without -meanLogprob hack", async () => {
  const highUncDraft = JSON.stringify({
    schema_version: "1.0",
    draft_markdown: "The treaty was likely signed in 1814, though I am not fully sure.",
    answer_grounding: "unverified_memory",
    offline_uncertainty: 0.82,
    pending_checks: [],
  });
  const lowUncDraft = JSON.stringify({
    schema_version: "1.0",
    draft_markdown: "Summary: The meeting moves to Tuesday at 10:00.",
    answer_grounding: "user_text_only",
    offline_uncertainty: 0.03,
    pending_checks: [],
  });

  const engine = new ScriptedLocalLlmEngine([
    {
      chunks: [highUncDraft],
      meanTokenLogprob: -0.02, // Deliberately tiny logprob; must NOT override null entropy
      maxTokenEntropy: null,
      prefix8TokenEntropy: null,
    },
    {
      chunks: [lowUncDraft],
      meanTokenLogprob: -3.5, // Deliberately large negative logprob; must NOT cause false positive
      maxTokenEntropy: null,
      prefix8TokenEntropy: null,
    },
  ]);

  const store = new InMemoryOfflineDraftStore();
  const search = new SpySearchClient(() => []);
  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: engine,
    queueRepository: store,
    searchClient: search,
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  const unverifiedRes = await coordinator.draftOffline({
    turnId: "turn-unverified",
    userPrompt: "What exact date was the Treaty of Kiel signed?",
  });

  assert.equal(unverifiedRes.record.status, "local_unverified");
  assert.notEqual(unverifiedRes.record.calibratorAction, "accept_offline");
  assert.ok(unverifiedRes.record.calibratedProbability >= 0.25);
  assert.ok(
    unverifiedRes.warnings.some((w) => w.includes("Calibrated uncertainty is elevated")),
  );

  // Confirm calibrator used exact null-entropy fallback branch (zero -meanLogprob hack).
  const expectedNoEntropyProb = BUNDLED_CALIBRATOR.predictProba(
    unverifiedRes.record.draft,
    "What exact date was the Treaty of Kiel signed?",
    null,
    null,
  );
  assert.ok(Math.abs(unverifiedRes.record.calibratedProbability - expectedNoEntropyProb) <= 1e-12);

  const localCompleteRes = await coordinator.draftOffline({
    turnId: "turn-local-complete",
    userPrompt: "Summarize this note: Meeting moved from Monday to Tuesday at 10:00.",
  });
  assert.equal(localCompleteRes.record.status, "local_complete");
  assert.equal(localCompleteRes.record.calibratorAction, "accept_offline");
  assert.equal(localCompleteRes.warnings.length, 0);
});

test("all-blocked privacy sync returns structured result gracefully without throwing or calling network", async () => {
  const allPrivateDraft = JSON.stringify({
    schema_version: "1.0",
    draft_markdown: "Account details for john.doe@acme-private.example: {{check:c1}}.",
    answer_grounding: "deferred_to_checks",
    offline_uncertainty: 0.9,
    pending_checks: [
      {
        id: "c1",
        query: "lookup john.doe@acme-private.example account balance",
        check_type: "external_status",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.9,
      },
    ],
  });

  const engine = new ScriptedLocalLlmEngine([{ chunks: [allPrivateDraft] }]);
  const store = new InMemoryOfflineDraftStore();
  const search = new SpySearchClient(() => [
    { title: "Should never run", snippet: "nope", sourceUrl: "https://example.com" },
  ]);
  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: engine,
    queueRepository: store,
    searchClient: search,
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  await coordinator.draftOffline({
    turnId: "turn-all-blocked",
    userPrompt: "Check the account balance for john.doe@acme-private.example",
  });

  const syncResult = await coordinator.syncAndReconcile({
    turnId: "turn-all-blocked",
    isOnline: true,
  });

  assert.equal(search.queries.length, 0, "Blocked queries must never reach search client");
  assert.equal(engine.calls.length, 1, "Reconciliation LLM must not be called when 0 checks succeed");
  assert.equal(syncResult.record.status, "draft_needs_check");
  assert.equal(syncResult.record.reconciliation, null);
  assert.equal(syncResult.diffLines.length, 0);
  assert.equal(syncResult.record.checks[0].status, "blocked_privacy");
  assert.ok(
    syncResult.warnings.some((w) =>
      w.includes("All pending checks were blocked by the Privacy Firewall"),
    ),
  );
});

test("no-results live search sync returns structured result gracefully without throwing", async () => {
  const draft = JSON.stringify({
    schema_version: "1.0",
    draft_markdown: "Latest status: {{check:c1}}.",
    answer_grounding: "deferred_to_checks",
    offline_uncertainty: 0.88,
    pending_checks: [
      {
        id: "c1",
        query: "obscure public status page xyz",
        check_type: "external_status",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.88,
      },
    ],
  });

  const engine = new ScriptedLocalLlmEngine([{ chunks: [draft] }]);
  const store = new InMemoryOfflineDraftStore();
  const search = new SpySearchClient(() => []);
  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: engine,
    queueRepository: store,
    searchClient: search,
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  await coordinator.draftOffline({
    turnId: "turn-no-results",
    userPrompt: "Check obscure public status page xyz right now",
  });

  const syncResult = await coordinator.syncAndReconcile({
    turnId: "turn-no-results",
    isOnline: true,
  });

  assert.deepEqual(search.queries, ["obscure public status page xyz"]);
  assert.equal(syncResult.record.status, "draft_needs_check");
  assert.equal(syncResult.record.checks[0].status, "no_results");
  assert.equal(syncResult.record.reconciliation, null);
  assert.ok(
    syncResult.warnings.some((w) => w.includes("No live public evidence was returned")),
  );
});

test("offline manual-override premise flip reconciles without internet and builds diff", async () => {
  const draft = JSON.stringify({
    schema_version: "1.0",
    draft_markdown:
      "Take the Heathrow Express from Paddington.\nService status: {{check:c1}}.",
    answer_grounding: "deferred_to_checks",
    offline_uncertainty: 0.92,
    pending_checks: [
      {
        id: "c1",
        query: "Heathrow Express service status today",
        check_type: "external_status",
        invalidation_scope: "premise_critical",
        model_uncertainty: 0.92,
      },
    ],
  });

  const reconcilePremiseFlip = JSON.stringify({
    schema_version: "1.0",
    status: "rewritten_premise_changed",
    updated_markdown:
      "Do not take the Heathrow Express today – it is suspended for engineering works.\nUse the Elizabeth line from Paddington instead.",
    changes: [
      {
        check_id: "c1",
        outcome: "premise_invalidated",
        summary: "Heathrow Express is suspended today; switched recommendation to Elizabeth line.",
        source_urls: [],
      },
    ],
    unresolved_check_ids: [],
  });

  const engine = new ScriptedLocalLlmEngine([
    { chunks: [draft] },
    { chunks: [reconcilePremiseFlip] },
  ]);
  const store = new InMemoryOfflineDraftStore();
  const search = new SpySearchClient(() => {
    throw new Error("Search client must not be invoked when manual overrides cover checks offline");
  });

  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: engine,
    queueRepository: store,
    searchClient: search,
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  await coordinator.draftOffline({
    turnId: "turn-premise-flip",
    userPrompt: "Should I take the Heathrow Express from Paddington right now?",
  });

  const reconciledPartials: string[] = [];
  const syncResult = await coordinator.syncAndReconcile({
    turnId: "turn-premise-flip",
    isOnline: false,
    manualFactOverrides: {
      c1: "Heathrow Express is suspended all day due to engineering works; use Elizabeth line instead.",
    },
    onPartialReconciled: (p) => reconciledPartials.push(p),
  });

  assert.equal(search.queries.length, 0);
  assert.equal(syncResult.record.status, "reconciled_premise_flip");
  assert.equal(syncResult.record.reconciliation?.status, "rewritten_premise_changed");
  assert.equal(syncResult.record.checks[0].status, "synced_override");
  assert.equal(syncResult.record.checks[0].evidence[0].isManualOverride, true);
  assert.ok(reconciledPartials.length >= 1);
  assert.ok(syncResult.diffLines.some((l) => l.kind === "removed"));
  assert.ok(syncResult.diffLines.some((l) => l.kind === "added" && l.text.includes("Elizabeth line")));

  const persisted = await coordinator.loadPersistedDrafts();
  assert.equal(persisted.length, 1);
  assert.equal(persisted[0].record.status, "reconciled_premise_flip");
  assert.ok(persisted[0].diffLines.length > 0);
});

test("OpenAiCompatLocalLlmEngine parses top-5 entropy (array and object formats) and handles 400 fallback", async () => {
  const capturedBodies: Array<Record<string, unknown>> = [];

  // 10 tokens: tokens 0..7 have moderate entropy, token 8 has higher entropy (to verify max vs prefix8).
  const arrayLogprobsContent = Array.from({ length: 10 }, (_, i) => {
    const lps =
      i === 8
        ? [-1.5, -1.6, -1.7, -1.8, -1.9] // Near-uniform -> highest entropy
        : [-0.1, -2.8, -3.5, -4.0, -4.5];
    return {
      token: `tok${i}`,
      logprob: lps[0],
      top_logprobs: lps.map((lp, j) => ({ token: `cand${j}`, logprob: lp })),
    };
  });

  const objectLogprobsContent = [
    {
      token: "a",
      logprob: -0.2,
      top_logprobs: { a: -0.2, b: -1.4, c: -2.6, d: -3.1, e: -4.0 },
    },
    {
      token: "b",
      logprob: -0.5,
      top_logprobs: { b: -0.5, x: -0.9, y: -1.8, z: -2.2, w: -2.9 },
    },
  ];

  let completionAttempt = 0;
  const fakeFetch: typeof fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url.endsWith("/health")) {
      return makeHttpResponse(200, JSON.stringify({ status: "ok" }));
    }
    assert.equal(url, "http://127.0.0.1:8080/v1/chat/completions");
    const parsedBody = JSON.parse(String(init?.body ?? "{}")) as Record<string, unknown>;
    capturedBodies.push(parsedBody);
    completionAttempt += 1;

    if (completionAttempt === 1) {
      // Array format top_logprobs
      return makeHttpResponse(
        200,
        JSON.stringify({
          choices: [
            {
              message: { content: '{"ok": true}' },
              logprobs: { content: arrayLogprobsContent },
            },
          ],
          usage: { completion_tokens: 10 },
        }),
      );
    }
    if (completionAttempt === 2) {
      // Object/map format top_logprobs
      return makeHttpResponse(
        200,
        JSON.stringify({
          choices: [
            {
              message: { content: '{"ok": true}' },
              logprobs: { content: objectLogprobsContent },
            },
          ],
          usage: { completion_tokens: 2 },
        }),
      );
    }
    if (completionAttempt === 3) {
      // Primary request fails with 400 on json_schema
      return makeHttpResponse(400, JSON.stringify({ error: "json_schema unsupported" }));
    }
    // Attempt 4: fallback json_object succeeds
    return makeHttpResponse(
      200,
      JSON.stringify({
        choices: [{ message: { content: '{"fallback": true}' } }],
        usage: { completion_tokens: 4 },
      }),
    );
  };

  const engine = new OpenAiCompatLocalLlmEngine({ fetchFn: fakeFetch });
  await engine.loadModel({
    modelId: ModelCatalog.OFFLINE_FIRST_QWEN3_4B_Q4KM.id,
    modelPath: "http://127.0.0.1:8080",
  });
  assert.equal(engine.getState().kind, "ready");

  // 1) Array format top_logprobs
  const events1: LocalStreamEvent[] = [];
  await engine.generateConstrainedStream(
    {
      prompt: "Hello",
      systemPrompt: "System",
      maxTokens: 128,
      jsonSchema: OFFLINE_DRAFT_JSON_SCHEMA,
      disableThinking: true,
    },
    (ev) => events1.push(ev),
  );

  const req1 = capturedBodies[0];
  assert.equal(req1.logprobs, true);
  assert.equal(req1.top_logprobs, 5);
  assert.deepEqual(req1.chat_template_kwargs, { enable_thinking: false });
  assert.equal((req1.response_format as Record<string, unknown>).type, "json_schema");

  const done1 = events1.find((e) => e.type === "completed");
  assert.ok(done1 && done1.type === "completed");
  const expectedLowEnt = computeTopKEntropy([-0.1, -2.8, -3.5, -4.0, -4.5]);
  const expectedHighEnt = computeTopKEntropy([-1.5, -1.6, -1.7, -1.8, -1.9]);
  assert.ok(Math.abs((done1.maxTokenEntropy ?? 0) - expectedHighEnt) < 1e-12);
  assert.ok(Math.abs((done1.prefix8TokenEntropy ?? 0) - expectedLowEnt) < 1e-12);

  // 2) Object format top_logprobs
  const events2: LocalStreamEvent[] = [];
  await engine.generateConstrainedStream(
    { prompt: "Hello 2", jsonSchema: OFFLINE_DRAFT_JSON_SCHEMA },
    (ev) => events2.push(ev),
  );
  const done2 = events2.find((e) => e.type === "completed");
  assert.ok(done2 && done2.type === "completed");
  const objEnt0 = computeTopKEntropy([-0.2, -1.4, -2.6, -3.1, -4.0]);
  const objEnt1 = computeTopKEntropy([-0.5, -0.9, -1.8, -2.2, -2.9]);
  assert.ok(Math.abs((done2.maxTokenEntropy ?? 0) - Math.max(objEnt0, objEnt1)) < 1e-12);
  assert.ok(Math.abs((done2.prefix8TokenEntropy ?? 0) - (objEnt0 + objEnt1) / 2) < 1e-12);

  // 3) 400 schema fallback -> json_object without logprobs
  const events3: LocalStreamEvent[] = [];
  await engine.generateConstrainedStream(
    { prompt: "Hello 3", jsonSchema: OFFLINE_DRAFT_JSON_SCHEMA },
    (ev) => events3.push(ev),
  );
  assert.equal((capturedBodies[2].response_format as Record<string, unknown>).type, "json_schema");
  assert.equal((capturedBodies[3].response_format as Record<string, unknown>).type, "json_object");
  assert.equal(capturedBodies[3].logprobs, undefined);
  const done3 = events3.find((e) => e.type === "completed");
  assert.ok(done3 && done3.type === "completed");
  assert.equal(done3.fullText, '{"fallback": true}');
  assert.equal(done3.maxTokenEntropy, null);
  assert.equal(done3.prefix8TokenEntropy, null);
});

test("LlamaRnLocalLlmEngine falls back to CPU on GPU init failure and streams live tokens", async () => {
  const initCalls: LlamaRnInitParams[] = [];
  let released = false;
  let stopped = false;

  const fakeContext: LlamaRnContext = {
    async completion(params, onToken) {
      assert.equal(params.enable_thinking, false);
      assert.equal(params.response_format?.type, "json_schema");
      onToken?.({ token: '{"a":' });
      onToken?.({ token: "1}" });
      return { text: '{"a":1}', tokens_predicted: 2 };
    },
    async stopCompletion() {
      stopped = true;
    },
    async release() {
      released = true;
    },
  };

  const engine = new LlamaRnLocalLlmEngine({
    loader: async () => ({
      async initLlama(params) {
        initCalls.push(params);
        if ((params.n_gpu_layers ?? 0) > 0) {
          throw new Error("Vulkan device unavailable");
        }
        return fakeContext;
      },
    }),
  });

  await engine.loadModel({
    modelId: ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id,
    modelPath: "/models/qwen3-1.7b.gguf",
    preferredBackend: "vulkan",
  });

  assert.equal(initCalls.length, 2);
  assert.equal(initCalls[0].n_gpu_layers, 99);
  assert.equal(initCalls[1].n_gpu_layers, 0);
  const readyState = engine.getState();
  assert.equal(readyState.kind, "ready");
  assert.equal(readyState.activeBackend, "cpu");
  assert.equal(readyState.fellBackFromGpu, true);

  const events: LocalStreamEvent[] = [];
  await engine.generateConstrainedStream(
    { prompt: "hi", jsonSchema: OFFLINE_DRAFT_JSON_SCHEMA, disableThinking: true },
    (ev) => events.push(ev),
  );
  assert.equal(events.filter((e) => e.type === "token").length, 2);
  const completed = events.find((e) => e.type === "completed");
  assert.ok(completed && completed.type === "completed");
  assert.equal(completed.maxTokenEntropy, null);
  assert.equal(completed.prefix8TokenEntropy, null);

  await engine.cancelActiveGeneration();
  assert.equal(stopped, true);
  await engine.close();
  assert.equal(released, true);
  assert.equal(engine.getState().kind, "unloaded");
});

test("ExpoSqliteOfflineDraftStore persists and reloads drafts via injectable database handle", async () => {
  const rows = new Map<string, Record<string, unknown>>();
  let ddlExecuted = false;

  const fakeDb: ExpoSqliteDatabaseLike = {
    async execAsync(sql) {
      if (sql.includes("CREATE TABLE IF NOT EXISTS offline_drafts")) {
        ddlExecuted = true;
      }
    },
    async runAsync(sql, ...params) {
      if (sql.startsWith("INSERT OR REPLACE INTO offline_drafts")) {
        const turnId = String(params[0]);
        rows.set(turnId, {
          turn_id: params[0],
          user_prompt: params[1],
          created_at_ms: params[2],
          status: params[3],
          draft_json: params[4],
          calibrated_prob: params[5],
          calibrator_action: params[6],
          calibrator_latency_ms: params[7],
          checks_json: params[8],
          reconciliation_json: params[9],
          model_id: params[10],
          runtime_id: params[11],
          draft_latency_ms: params[12],
          reconcile_latency_ms: params[13],
        });
      } else if (sql.startsWith("UPDATE offline_drafts SET checks_json")) {
        const row = rows.get(String(params[1]));
        if (row) row.checks_json = params[0];
      } else if (sql.includes("SET status = ?, reconciliation_json = ?")) {
        const row = rows.get(String(params[3]));
        if (row) {
          row.status = params[0];
          row.reconciliation_json = params[1];
          row.reconcile_latency_ms = params[2];
        }
      } else if (sql.startsWith("DELETE FROM offline_drafts")) {
        rows.delete(String(params[0]));
      }
    },
    async getFirstAsync<T>(_sql: string, ...params: unknown[]): Promise<T | null> {
      return (rows.get(String(params[0])) as T | undefined) ?? null;
    },
    async getAllAsync<T>(_sql: string, ...params: unknown[]): Promise<T[]> {
      const limit = Number(params[0] ?? 50);
      return [...rows.values()]
        .sort((a, b) => Number(a.created_at_ms) - Number(b.created_at_ms))
        .slice(0, limit) as T[];
    },
  };

  const store = new ExpoSqliteOfflineDraftStore(fakeDb);
  await store.saveDraft({
    turnId: "sql-1",
    userPrompt: "Test SQLite prompt",
    createdAtMs: 12345,
    status: "local_complete",
    draft: {
      schema_version: "1.0",
      draft_markdown: "Done locally.",
      answer_grounding: "user_text_only",
      offline_uncertainty: 0.04,
      pending_checks: [],
    },
    calibratedProbability: 0.05,
    calibratorAction: "accept_offline",
    calibratorLatencyMs: 0.12,
    checks: [],
    reconciliation: null,
    modelId: ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id,
    runtimeId: "llama_rn",
    draftLatencyMs: 320,
    reconcileLatencyMs: null,
  });

  assert.equal(ddlExecuted, true);
  const loaded = await store.getDraft("sql-1");
  assert.ok(loaded);
  assert.equal(loaded.status, "local_complete");
  assert.equal(loaded.draft.draft_markdown, "Done locally.");
  assert.equal((await store.listDrafts()).length, 1);

  await store.deleteDraft("sql-1");
  assert.equal(await store.getDraft("sql-1"), null);
});

test("LiveOfflineCheckSearchGateway falls back from DuckDuckGo to Wikipedia and cleans HTML", async () => {
  const gateway = new LiveOfflineCheckSearchGateway({
    fetchFn: async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url.includes("duckduckgo.com")) {
        return makeHttpResponse(
          200,
          JSON.stringify({
            Heading: "ECB",
            Answer: "2.25%",
            AbstractText: "",
            AbstractURL: "https://www.ecb.europa.eu/",
          }),
        );
      }
      if (url.includes("wikipedia.org")) {
        return makeHttpResponse(
          200,
          JSON.stringify({
            query: {
              search: [
                {
                  title: "European Central Bank",
                  snippet: "The <span class=\"searchmatch\">ECB</span> sets &quot;key&quot; rates.",
                },
              ],
            },
          }),
        );
      }
      return makeHttpResponse(404, "{}");
    },
  });

  const results = await gateway.searchPublicFact("ECB deposit facility rate", 2);
  assert.equal(results.length, 2);
  assert.equal(results[0].snippet, "2.25%");
  assert.equal(results[1].title, "European Central Bank");
  assert.equal(results[1].snippet, 'The ECB sets "key" rates.');
  assert.equal(results[1].sourceUrl, "https://en.wikipedia.org/wiki/European_Central_Bank");
});

test("sanitizeJsonSchemaForLlamaCpp strips float number bounds while preserving constraints", () => {
  const parsed = JSON.parse(OFFLINE_DRAFT_JSON_SCHEMA) as Record<string, unknown>;
  const sanitized = sanitizeJsonSchemaForLlamaCpp(parsed) as Record<string, any>;
  assert.equal(sanitized.properties.offline_uncertainty.type, "number");
  assert.equal(sanitized.properties.offline_uncertainty.minimum, undefined);
  assert.equal(sanitized.properties.offline_uncertainty.maximum, undefined);
  assert.equal(sanitized.properties.pending_checks.items.properties.model_uncertainty.minimum, undefined);
  assert.equal(sanitized.properties.pending_checks.items.properties.id.pattern, "^c[0-9]+$");
  assert.deepEqual(sanitized.properties.schema_version.enum, ["1.0"]);
});

test("LlamaRnLocalLlmEngine recovers from std::runtime_error Jinja/grammar failure and caches working tier", async () => {
  const seenParams: LlamaRnCompletionParams[] = [];
  const fakeContext: LlamaRnContext = {
    async completion(params, onToken) {
      seenParams.push(params);
      if (params.messages) {
        throw new Error("Unknown error (exception type: std::runtime_error)");
      }
      const text = '{"schema_version":"1.0","draft_markdown":"Hello!","answer_grounding":"user_text_only","offline_uncertainty":0.05,"pending_checks":[]}';
      onToken?.({ token: text });
      return { text, tokens_predicted: 12 };
    },
    async release() {},
  };

  const engine = new LlamaRnLocalLlmEngine({
    loader: async () => ({
      async initLlama() {
        return fakeContext;
      },
    }),
  });
  await engine.loadModel({
    modelId: ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id,
    modelPath: "/tmp/model.gguf",
  });

  const events1: LocalStreamEvent[] = [];
  await engine.generateConstrainedStream(
    { prompt: "Test", systemPrompt: "System", jsonSchema: OFFLINE_DRAFT_JSON_SCHEMA },
    (e) => events1.push(e),
  );

  // First call failed Jinja tier -> fell back to direct ChatML prompt + json_schema
  assert.equal(seenParams.length, 2);
  assert.ok(seenParams[0].messages && seenParams[0].response_format);
  assert.ok(seenParams[1].prompt?.includes("<think>\n\n</think>"));
  assert.ok(seenParams[1].json_schema);
  assert.equal(seenParams[1].messages, undefined);
  assert.equal(events1.at(-1)?.type, "completed");

  // Second turn goes straight to cached direct_schema tier without wasting a retry
  const events2: LocalStreamEvent[] = [];
  await engine.generateConstrainedStream(
    { prompt: "Second test", systemPrompt: "System", jsonSchema: OFFLINE_DRAFT_JSON_SCHEMA },
    (e) => events2.push(e),
  );
  assert.equal(seenParams.length, 3);
  assert.equal(seenParams[2].messages, undefined);
  assert.ok(seenParams[2].prompt && seenParams[2].json_schema);
  assert.equal(events2.at(-1)?.type, "completed");
});

test("resolveStatusPill reports Generation failed instead of Answered locally on error turns", () => {
  const pill = resolveStatusPill(
    {
      id: "err-1",
      prompt: "Test",
      answer: "",
      isStreaming: false,
      streamingStage: null,
      errorMessage: "Unknown error (exception type: std::runtime_error)",
      citations: [],
      warnings: [],
      ttftMs: null,
      decodeTokensPerSec: null,
      draftLatencyMs: null,
      reconcileLatencyMs: null,
      offlineFirst: null,
    },
    false,
  );
  assert.equal(pill.label, "Generation failed");
  assert.equal(pill.tone, "danger");
});

test("validateDownloadedModelFile rejects HTTP 404 error bodies and truncated GGUFs", () => {
  const expected = ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.expectedSizeBytes;
  const http404 = validateDownloadedModelFile({
    status: 404,
    sizeBytes: 1200,
    expectedSizeBytes: expected,
  });
  assert.equal(http404.ok, false);
  if (!http404.ok) assert.match(http404.reason, /HTTP 404/);

  const truncated = validateDownloadedModelFile({
    status: 200,
    sizeBytes: 500_000,
    expectedSizeBytes: expected,
  });
  assert.equal(truncated.ok, false);
  if (!truncated.ok) assert.match(truncated.reason, /incomplete or invalid/);

  const valid = validateDownloadedModelFile({
    status: 200,
    sizeBytes: expected,
    expectedSizeBytes: expected,
  });
  assert.equal(valid.ok, true);
});

test("BackgroundModelDownloader streams progress, validates size, commits atomically, and re-attaches after restart", async () => {
  const spec = ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM;
  const files = new Map<string, number>();
  const completedJobIds: string[] = [];
  const stoppedIds: string[] = [];

  class FakeTask implements NativeDownloadTaskLike {
    readonly id: string;
    state: string;
    bytesDownloaded: number;
    bytesTotal: number;
    beginCb?: (p: { expectedBytes: number }) => void;
    progressCb?: (p: { bytesDownloaded: number; bytesTotal: number }) => void;
    doneCb?: (p: { location: string; bytesDownloaded: number; bytesTotal: number }) => void;
    errorCb?: (p: { error: string; errorCode: number }) => void;
    started = false;

    constructor(id: string, state = "PENDING", bytesDownloaded = 0, bytesTotal = spec.expectedSizeBytes) {
      this.id = id;
      this.state = state;
      this.bytesDownloaded = bytesDownloaded;
      this.bytesTotal = bytesTotal;
    }
    begin(cb: (p: { expectedBytes: number }) => void) { this.beginCb = cb; return this; }
    progress(cb: (p: { bytesDownloaded: number; bytesTotal: number }) => void) { this.progressCb = cb; return this; }
    done(cb: (p: { location: string; bytesDownloaded: number; bytesTotal: number }) => void) { this.doneCb = cb; return this; }
    error(cb: (p: { error: string; errorCode: number }) => void) { this.errorCb = cb; return this; }
    start() { this.started = true; this.state = "DOWNLOADING"; }
    async stop() { this.state = "STOPPED"; stoppedIds.push(this.id); }
  }

  let createdTask: FakeTask | null = null;
  let existingTasks: FakeTask[] = [];
  let configCalls = 0;

  const binding: BackgroundDownloaderBinding = {
    setConfig() { configCalls += 1; },
    createDownloadTask(params) {
      createdTask = new FakeTask(params.id);
      return createdTask;
    },
    async getExistingDownloadTasks() {
      return existingTasks;
    },
    completeHandler(jobId) {
      completedJobIds.push(jobId);
    },
  };

  const downloader = new BackgroundModelDownloader({
    modelsDirUri: "file:///app/models/",
    loader: () => binding,
    fileOps: {
      ensureDir: async () => {},
      getFileSize: async (uri) => files.get(uri) ?? null,
      deleteIfExists: async (uri) => { files.delete(uri); },
      moveFile: async (from, to) => {
        const size = files.get(from);
        if (size !== undefined) {
          files.set(to, size);
          files.delete(from);
        }
      },
    },
  });

  const progressEvents: number[] = [];
  const completedUris: string[] = [];
  const errors: string[] = [];
  const callbacks = {
    onProgress: (_id: string, frac: number) => progressEvents.push(frac),
    onComplete: (_id: string, uri: string) => completedUris.push(uri),
    onError: (_id: string, msg: string) => errors.push(msg),
  };

  const started = await downloader.startDownload(spec, callbacks);
  assert.equal(started, true);
  assert.equal(configCalls, 1);
  assert.ok(createdTask);
  assert.equal((createdTask as FakeTask).started, true);

  // Simulate background progress and completion on a valid file
  (createdTask as FakeTask).progressCb?.({
    bytesDownloaded: Math.floor(spec.expectedSizeBytes / 2),
    bytesTotal: spec.expectedSizeBytes,
  });
  files.set(downloader.getPartUri(spec), spec.expectedSizeBytes);
  (createdTask as FakeTask).doneCb?.({
    location: downloader.getPartUri(spec),
    bytesDownloaded: spec.expectedSizeBytes,
    bytesTotal: spec.expectedSizeBytes,
  });
  await new Promise((r) => setTimeout(r, 10));

  assert.ok(progressEvents.some((p) => p > 0.45 && p < 0.55));
  assert.equal(completedUris.length, 1);
  assert.equal(completedUris[0], downloader.getDestUri(spec));
  assert.equal(files.get(downloader.getDestUri(spec)), spec.expectedSizeBytes);
  assert.equal(files.has(downloader.getPartUri(spec)), false);
  assert.deepEqual(completedJobIds, [makeModelDownloadTaskId(spec.id)]);
  assert.equal(errors.length, 0);

  // Simulate app restart when a 4B background download finished while terminated
  const spec4b = ModelCatalog.OFFLINE_FIRST_QWEN3_4B_Q4KM;
  files.set(downloader.getPartUri(spec4b), spec4b.expectedSizeBytes);
  existingTasks = [
    new FakeTask(
      makeModelDownloadTaskId(spec4b.id),
      "DONE",
      spec4b.expectedSizeBytes,
      spec4b.expectedSizeBytes,
    ),
  ];
  const reattached = await downloader.reattachExistingDownloads(callbacks);
  assert.equal(reattached, 1);
  assert.equal(files.get(downloader.getDestUri(spec4b)), spec4b.expectedSizeBytes);
  assert.equal(completedUris.length, 2);
});

test("parseDuckDuckGoHtmlResults extracts clean titles, unwrapped URLs, and unescaped snippets", () => {
  const sampleHtml = `
    <div class="result">
      <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fkotlinlang.org%2Fdocs%2Freleases.html&amp;rut=123">Kotlin releases | Kotlin Documentation</a>
      <a class="result__snippet">Latest Kotlin version: 2.5.0 See What&#x27;s new in <b>Kotlin</b> 2.5.0.</a>
    </div>
  `;
  const parsed = parseDuckDuckGoHtmlResults(sampleHtml, 3);
  assert.equal(parsed.length, 1);
  assert.equal(parsed[0].title, "Kotlin releases | Kotlin Documentation");
  assert.equal(parsed[0].sourceUrl, "https://kotlinlang.org/docs/releases.html");
  assert.equal(parsed[0].snippet, "Latest Kotlin version: 2.5.0 See What's new in Kotlin 2.5.0.");
});

test("LiveOfflineCheckSearchGateway prioritizes configured /v1/search/extract backend over keyless fallbacks", async () => {
  const calledUrls: string[] = [];
  const gateway = new LiveOfflineCheckSearchGateway({
    backendSearchUrlProvider: () => "https://search.example.com",
    fetchFn: async (input) => {
      const url = typeof input === "string" ? input : input.toString();
      calledUrls.push(url);
      return makeHttpResponse(
        200,
        JSON.stringify({
          results: [
            {
              title: "Kotlin Releases",
              url: "https://kotlinlang.org/docs/releases.html",
              snippet: "Latest stable Kotlin version is 2.5.0.",
            },
          ],
        }),
      );
    },
  });

  const results = await gateway.searchPublicFact("latest stable Kotlin release version", 3);
  assert.equal(results.length, 1);
  assert.equal(results[0].snippet, "Latest stable Kotlin version is 2.5.0.");
  assert.deepEqual(calledUrls, ["https://search.example.com/v1/search/extract"]);
});

test("resolveSearchBackendUrl falls back to built-in default and trims trailing slashes", () => {
  assert.equal(
    resolveSearchBackendUrl("", "https://hybrid-edge-search.onrender.com/"),
    "https://hybrid-edge-search.onrender.com",
  );
  assert.equal(
    resolveSearchBackendUrl("https://custom.example.com///", "https://hybrid-edge-search.onrender.com"),
    "https://custom.example.com",
  );
  assert.equal(resolveSearchBackendUrl("not-a-url", "also-invalid"), null);
});

test("OfflineFirstCoordinator rewrites blocked PII query locally and stays fail-closed if rewrite still leaks", async () => {
  const userPrompt =
    "Draft an email to Alice Mercer (alice.mercer@northstar.io, INV-48210) with today's ECB deposit facility rate.";
  const leakyDraft = JSON.stringify({
    schema_version: "1.0",
    draft_markdown: "Hi Alice Mercer (INV-48210), current ECB deposit facility rate: {{check:c1}}.",
    answer_grounding: "deferred_to_checks",
    offline_uncertainty: 0.94,
    pending_checks: [
      {
        id: "c1",
        query: "ECB deposit facility rate for alice.mercer@northstar.io INV-48210",
        check_type: "live_fact",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.94,
      },
    ],
  });

  // Case 1: Clean local rewrite passes fail-closed re-gate
  const cleanEngine = new ScriptedLocalLlmEngine([
    { chunks: [leakyDraft] },
    {
      chunks: [
        JSON.stringify({
          rewrites: [{ id: "c1", query: "current ECB deposit facility rate" }],
        }),
      ],
    },
  ]);
  const store1 = new InMemoryOfflineDraftStore();
  const coordinator1 = new OfflineFirstCoordinator({
    localLlmEngine: cleanEngine,
    queueRepository: store1,
    searchClient: { async searchPublicFact() { return []; } },
    calibratorProvider: () => BUNDLED_CALIBRATOR,
    enablePrivacyQueryRewrite: true,
  });

  const res1 = await coordinator1.draftOffline({ turnId: "pii-recover-ok", userPrompt });
  assert.deepEqual(res1.rewrittenPrivacyCheckIds, ["c1"]);
  assert.equal(res1.record.checks[0].allowedByPrivacyGate, true);
  assert.equal(res1.record.checks[0].query, "current ECB deposit facility rate");
  assert.equal(res1.record.checks[0].status, "pending");

  // Case 2: Rewrite still leaks PII -> MUST stay blocked_privacy fail-closed
  const stillLeakyEngine = new ScriptedLocalLlmEngine([
    { chunks: [leakyDraft] },
    {
      chunks: [
        JSON.stringify({
          rewrites: [{ id: "c1", query: "ECB rate for Alice Mercer" }],
        }),
      ],
    },
  ]);
  const store2 = new InMemoryOfflineDraftStore();
  const coordinator2 = new OfflineFirstCoordinator({
    localLlmEngine: stillLeakyEngine,
    queueRepository: store2,
    searchClient: { async searchPublicFact() { return []; } },
    calibratorProvider: () => BUNDLED_CALIBRATOR,
    enablePrivacyQueryRewrite: true,
  });

  const res2 = await coordinator2.draftOffline({ turnId: "pii-recover-fail", userPrompt });
  assert.deepEqual(res2.rewrittenPrivacyCheckIds, []);
  assert.equal(res2.record.checks[0].allowedByPrivacyGate, false);
  assert.equal(res2.record.checks[0].status, "blocked_privacy");
});

test("OfflineFirstCoordinator repairs partially_resolved reconciliation with empty unresolved_check_ids at runtime", async () => {
  const draftJson = JSON.stringify({
    schema_version: "1.0",
    draft_markdown: "As of my offline knowledge, React Native 0.76 is recent; verifying online: {{check:c1}}.",
    answer_grounding: "mixed_memory_and_checks",
    offline_uncertainty: 0.94,
    pending_checks: [
      {
        id: "c1",
        query: "latest stable React Native release version",
        check_type: "version_or_api",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.94,
      },
    ],
  });
  const mismatchedRecJson = JSON.stringify({
    schema_version: "1.0",
    status: "partially_resolved",
    updated_markdown:
      "As of my offline knowledge, React Native 0.76 is recent; verifying online: {{check:c1}}.",
    changes: [
      {
        check_id: "c1",
        outcome: "premise_invalidated",
        summary: "Off-topic encyclopedia blurb lacked version number.",
        source_urls: ["https://en.wikipedia.org/wiki/React_Native"],
      },
    ],
    unresolved_check_ids: [],
  });

  const engine = new ScriptedLocalLlmEngine([
    { chunks: [draftJson] },
    { chunks: [mismatchedRecJson] },
  ]);
  const store = new InMemoryOfflineDraftStore();
  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: engine,
    queueRepository: store,
    searchClient: {
      async searchPublicFact() {
        return [
          {
            title: "React Native",
            snippet: "React Native is an open-source UI framework by Meta.",
            sourceUrl: "https://en.wikipedia.org/wiki/React_Native",
          },
        ];
      },
    },
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  await coordinator.draftOffline({
    turnId: "rec-repair-1",
    userPrompt: "What's the latest version of React Native?",
  });
  const synced = await coordinator.syncAndReconcile({
    turnId: "rec-repair-1",
    isOnline: true,
  });
  assert.equal(synced.reconcileRepaired, true);
  assert.equal(synced.record.reconciliation?.status, "partially_resolved");
  assert.deepEqual(synced.record.reconciliation?.unresolved_check_ids, ["c1"]);
  assert.deepEqual(synced.record.reconciliation?.changes, []);
  assert.ok(synced.warnings.some((w) => w.includes("Normalized reconciliation metadata")));
});

test("formatHumanClaimBadge hides internal check IDs and isLongOfflineDraft flags multi-paragraph drafts", () => {
  const checks = [
    {
      id: "c1",
      query: "latest Kotlin version",
      checkType: "version_or_api" as const,
      invalidationScope: "slot_fill" as const,
      modelUncertainty: 0.9,
      allowedByPrivacyGate: true,
      blockReasons: [],
      status: "pending" as const,
      evidence: [],
    },
    {
      id: "c2",
      query: "ECB rate",
      checkType: "live_fact" as const,
      invalidationScope: "slot_fill" as const,
      modelUncertainty: 0.9,
      allowedByPrivacyGate: true,
      blockReasons: [],
      status: "synced" as const,
      evidence: [],
    },
    {
      id: "c3",
      query: "private",
      checkType: "live_fact" as const,
      invalidationScope: "slot_fill" as const,
      modelUncertainty: 0.9,
      allowedByPrivacyGate: false,
      blockReasons: ["pii_regex"],
      status: "blocked_privacy" as const,
      evidence: [],
    },
  ];
  assert.deepEqual(formatHumanClaimBadge("c1", checks), {
    label: "Checking online",
    state: "pending",
  });
  assert.deepEqual(formatHumanClaimBadge("c2", checks), {
    label: "Verified",
    state: "verified",
  });
  assert.deepEqual(formatHumanClaimBadge("c3", checks), {
    label: "Held privately",
    state: "blocked_privacy",
  });
  assert.equal(isLongOfflineDraft("As of my offline knowledge, Kotlin 1.9 is recent."), false);
  assert.equal(isLongOfflineDraft("Line 1\nLine 2\nLine 3\nLine 4"), true);
});

test("OfflineFirstCoordinator Plan-First online early-exit cancels draft generation and skips offline prose", async () => {
  let cancelCalls = 0;
  let draftTokensStreamed = 0;
  const fakeEngine: LocalLlmEngine = {
    runtimeId: "llama_rn",
    getState: () => ({
      kind: "ready",
      runtime: "llama_rn",
      modelId: "offline-first-qwen3-1.7b-v30-q4km",
      activeBackend: "vulkan",
      fellBackFromGpu: false,
    }),
    subscribe: () => () => {},
    async loadModel() {},
    async unload() {},
    async close() {},
    async cancelActiveGeneration() {
      cancelCalls += 1;
    },
    async generateConstrainedStream(req, onEvent) {
      const tokens = [
        '{"schema_version":"1.0","answer_grounding":"deferred_to_checks","offline_uncertainty":0.92,',
        '"pending_checks":[{"id":"c1","query":"latest stable Kotlin version","check_type":"version_or_api","invalidation_scope":"slot_fill","model_uncertainty":0.92}]',
        ',"draft_markdown":"',
        'As of my offline knowledge, Kotlin 1.9; verifying online: {{check:c1}}."}',
      ];
      let buf = "";
      for (const tok of tokens) {
        if (cancelCalls > 0) break;
        draftTokensStreamed += 1;
        buf += tok;
        onEvent({ type: "token", text: tok, tokenIndex: draftTokensStreamed - 1 });
      }
      onEvent({
        type: "completed",
        fullText: buf,
        tokenCount: draftTokensStreamed,
        ttftMs: 12,
        totalLatencyMs: 35,
        decodeTokensPerSec: 60,
        meanTokenLogprob: null,
        maxTokenEntropy: 0.4,
        prefix8TokenEntropy: 0.2,
        cancelled: cancelCalls > 0,
      });
    },
  };

  const store = new InMemoryOfflineDraftStore();
  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: fakeEngine,
    queueRepository: store,
    searchClient: { async searchPublicFact() { return []; } },
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  const partialDrafts: string[] = [];
  const res = await coordinator.draftOffline({
    turnId: "plan-first-online-1",
    userPrompt: "What's the latest version of Kotlin?",
    planFirst: true,
    earlyExitIfChecksNeeded: true,
    draftedOffline: false,
    onPartialDraft: (p) => partialDrafts.push(p),
  });

  assert.equal(cancelCalls, 1, "Should cancel generation immediately once pending_checks closes");
  assert.equal(draftTokensStreamed, 2, "Should abort before generating draft_markdown key or body");
  assert.equal(partialDrafts.length, 0, "Should never flash offline draft prose while online");
  assert.equal(res.earlyExitedForOnlineSync, true);
  assert.equal(res.record.draftedOffline, false);
  assert.equal(res.record.draft.draft_markdown, "{{check:c1}}");
  assert.equal(res.record.checks.length, 1);
});

test("OfflineFirstCoordinator repairs omitted deferred_to_checks placeholder without failing the turn", async () => {
  const brokenDraftJson = JSON.stringify({
    schema_version: "1.0",
    draft_markdown: "I'll look up the current ECB deposit rate once back online.",
    answer_grounding: "deferred_to_checks",
    offline_uncertainty: 0.91,
    pending_checks: [
      {
        id: "c1",
        query: "current ECB deposit facility rate",
        check_type: "live_fact",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.91,
      },
    ],
  });
  const fakeEngine = new ScriptedLocalLlmEngine([{ chunks: [brokenDraftJson] }]);
  const store = new InMemoryOfflineDraftStore();
  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: fakeEngine,
    queueRepository: store,
    searchClient: { async searchPublicFact() { return []; } },
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  const res = await coordinator.draftOffline({
    turnId: "draft-repair-1",
    userPrompt: "What's the current ECB deposit rate?",
  });
  assert.equal(res.draftRepaired, true);
  assert.ok(res.record.draft.draft_markdown.includes("{{check:c1}}"));
  assert.equal(res.record.checks.length, 1);
});

test("OfflineFirstCoordinator uses trained Plan-First schema with early-exit + constrained 1-field online_direct synthesis when online", async () => {
  const planFirstJson = JSON.stringify({
    schema_version: "1.0",
    answer_grounding: "mixed_memory_and_checks",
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
    draft_markdown: "As of my offline knowledge, Kotlin 1.8, though I'll check online.",
  });
  const engine = new ScriptedLocalLlmEngine([
    { chunks: [planFirstJson] },
    { chunks: ['{"answer_markdown":"The latest stable ', 'Kotlin release is 2.5.0."}'] },
  ]);
  const store = new InMemoryOfflineDraftStore();
  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: engine,
    queueRepository: store,
    searchClient: {
      async searchPublicFact() {
        return [
          {
            title: "Kotlin Releases",
            snippet: "Kotlin 2.5.0 is the latest stable release.",
            sourceUrl: "https://kotlinlang.org/docs/releases.html",
          },
        ];
      },
    },
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  const planned = await coordinator.draftOffline({
    turnId: "online-direct-e2e",
    userPrompt: "What's the latest version of Kotlin?",
    planFirst: true,
    earlyExitIfChecksNeeded: true,
    draftedOffline: false,
  });
  assert.equal(planned.earlyExitedForOnlineSync, true);
  assert.equal(planned.record.draftedOffline, false);
  // First call must stay on the trained flat Plan-First schema (never out-of-distribution anyOf)
  assert.ok(engine.calls[0]?.jsonSchema?.includes('"draft_markdown"'));
  assert.ok(!engine.calls[0]?.jsonSchema?.includes('"anyOf"'));

  const streamedChunks: string[] = [];
  const synced = await coordinator.syncAndReconcile({
    turnId: "online-direct-e2e",
    isOnline: true,
    onPartialReconciled: (p) => streamedChunks.push(p),
  });

  // Second call must constrain online_direct synthesis to 1-field {"answer_markdown": "..."} JSON
  assert.ok(engine.calls[1]?.jsonSchema?.includes('"answer_markdown"'));
  assert.deepEqual(streamedChunks, [
    "The latest stable ",
    "The latest stable Kotlin release is 2.5.0.",
  ]);
  assert.equal(synced.record.reconciliation?.updated_markdown, "The latest stable Kotlin release is 2.5.0.");
  assert.equal(synced.record.reconciliation?.status, "updated_slots");
  assert.deepEqual(synced.record.reconciliation?.changes[0]?.source_urls, [
    "https://kotlinlang.org/docs/releases.html",
  ]);
});

test("OfflineFirstCoordinator includes compact token and raw-output preview on contract parse failure", async () => {
  const truncatedJson =
    '{"schema_version":"1.0","answer_grounding":"mixed_memory_and_checks","offline_uncertainty":0.94,"pending_checks":[{"id":"c1"';
  const engine = new ScriptedLocalLlmEngine([{ chunks: [truncatedJson] }]);
  const store = new InMemoryOfflineDraftStore();
  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: engine,
    queueRepository: store,
    searchClient: { async searchPublicFact() { return []; } },
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  await assert.rejects(
    () =>
      coordinator.draftOffline({
        turnId: "truncated-preview-1",
        userPrompt: "What's the latest Kotlin version",
        planFirst: true,
        earlyExitIfChecksNeeded: true,
        draftedOffline: false,
      }),
    (err: unknown) => {
      const msg = err instanceof Error ? err.message : String(err);
      assert.ok(msg.includes("Model output did not match OfflineDraftV1 contract:"));
      assert.ok(msg.includes("tokens="));
      assert.ok(msg.includes('preview="{"schema_version":"1.0"'));
      return true;
    },
  );
});

test("shared/offline_first/models_manifest.json matches both TS ModelCatalog and Kotlin ModelCatalog.kt", () => {
  const manifestPath = path.resolve(__dirname, "../../shared/offline_first/models_manifest.json");
  const kotlinCatalogPath = path.resolve(
    __dirname,
    "../../android/ondevice-llm/src/main/kotlin/com/hybridai/router/ondevice/ModelCatalog.kt",
  );
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8")) as {
    defaultModelId: string;
    models: Array<{
      id: string;
      downloadUrl: string;
      sha256: string;
      expectedSizeBytes: number;
      draftSchemaOrder: string;
    }>;
  };
  const kotlinSrc = fs.readFileSync(kotlinCatalogPath, "utf8");

  assert.equal(ModelCatalog.DEFAULT.id, manifest.defaultModelId);
  for (const m of manifest.models) {
    const tsSpec = ModelCatalog.findById(m.id);
    assert.ok(tsSpec, `TS ModelCatalog missing manifest model ${m.id}`);
    assert.equal(tsSpec.downloadUrl, m.downloadUrl);
    assert.equal(tsSpec.sha256, m.sha256);
    assert.equal(tsSpec.expectedSizeBytes, m.expectedSizeBytes);
    assert.equal(tsSpec.draftSchemaOrder, m.draftSchemaOrder);

    assert.ok(kotlinSrc.includes(`id = "${m.id}"`), `Kotlin ModelCatalog.kt missing id ${m.id}`);
    assert.ok(
      kotlinSrc.includes(`downloadUrl = "${m.downloadUrl}"`),
      `Kotlin ModelCatalog.kt URL mismatch for ${m.id}`,
    );
    assert.ok(
      kotlinSrc.includes(`sha256 = "${m.sha256}"`),
      `Kotlin ModelCatalog.kt SHA-256 mismatch for ${m.id}`,
    );
    assert.ok(
      kotlinSrc.includes(`draftSchemaOrder = "${m.draftSchemaOrder}"`),
      `Kotlin ModelCatalog.kt draftSchemaOrder mismatch for ${m.id}`,
    );
  }
});

test("cleanSupersededOfflineDraft trims trailing reconciled placeholders without breaking inline slots", () => {
  const syncedCheck = {
    id: "c1",
    query: "latest stable Kotlin version",
    checkType: "version_or_api" as const,
    invalidationScope: "slot_fill" as const,
    modelUncertainty: 0.9,
    allowedByPrivacyGate: true,
    blockReasons: [] as string[],
    status: "synced" as const,
    evidence: [],
  };
  const blockedCheck = {
    ...syncedCheck,
    id: "c2",
    allowedByPrivacyGate: false,
    status: "blocked_privacy" as const,
  };

  assert.equal(
    cleanSupersededOfflineDraft(
      "As of my offline knowledge, a recent stable release is Kotlin 2.1; verifying online: {{check:c1}}.",
      [syncedCheck],
    ),
    "As of my offline knowledge, a recent stable release is Kotlin 2.1.",
  );
  assert.equal(
    cleanSupersededOfflineDraft(
      "Queued lookup for latest Kotlin version: {{check:c1}}.",
      [syncedCheck],
    ),
    "Queued lookup for latest Kotlin version.",
  );
  // Mid-sentence inline email slot must stay intact
  assert.equal(
    cleanSupersededOfflineDraft(
      "Hi Dana, today's ECB rate is {{check:c1}}. Let me know if you want to lock it.",
      [syncedCheck],
    ),
    "Hi Dana, today's ECB rate is {{check:c1}}. Let me know if you want to lock it.",
  );
  // Privacy-blocked check placeholder must remain visible
  assert.equal(
    cleanSupersededOfflineDraft(
      "Private lookup: {{check:c2}}.",
      [syncedCheck, blockedCheck],
    ),
    "Private lookup: {{check:c2}}.",
  );

  // Deduplicate redundant editorial prefixes before rendering the styled UI kicker
  assert.equal(
    stripRedundantEditorialPrefix("Checked online: The latest stable Kotlin release is 2.5.0."),
    "The latest stable Kotlin release is 2.5.0.",
  );
  assert.equal(
    stripRedundantEditorialPrefix("**Correction:** Bistro Lumiere permanently closed."),
    "Bistro Lumiere permanently closed.",
  );
  assert.equal(
    stripRedundantEditorialPrefix("The latest stable Kotlin release is 2.5.0."),
    "The latest stable Kotlin release is 2.5.0.",
  );
});

test("buildBoundedConversationHistory enforces sliding window, prefers reconciled prose, and skips stubs/errors", () => {
  const mkTurn = (
    id: string,
    prompt: string,
    answer: string,
    overrides: Partial<ChatTurnView> = {},
  ): ChatTurnView => ({
    id,
    prompt,
    answer,
    streamingStage: null,
    isStreaming: false,
    errorMessage: null,
    warnings: [],
    citations: [],
    offlineFirst: null,
    ttftMs: null,
    decodeTokensPerSec: null,
    draftLatencyMs: null,
    reconcileLatencyMs: null,
    ...overrides,
  });

  const turns: ChatTurnView[] = [
    mkTurn("t1", "First question", "First answer"),
    mkTurn("t2", "Streaming turn", "Partial...", { isStreaming: true }),
    mkTurn("t3", "Failed turn", "Broken", { errorMessage: "OOM" }),
    mkTurn("t4", "Stub turn", "{{check:c1}}"),
    mkTurn("t5", "Kotlin version?", "Offline draft Kotlin 2.1", {
      offlineFirst: {
        status: "reconciled_slots",
        answerGrounding: "mixed_memory_and_checks",
        calibratedProbability: 0.9,
        calibratorAction: "defer_to_checks",
        calibratorLatencyMs: 0.1,
        checks: [],
        isReconciled: true,
        isLocalUnverified: false,
        premiseInvalidated: false,
        changeSummary: null,
        originalDraftMarkdown: "Offline draft Kotlin 2.1",
        reconciledMarkdown: "Latest stable Kotlin is 2.5.0.",
        diffLines: [],
        isSyncing: false,
        createdAtMs: 1,
        isAwaitingApproval: false,
        draftedOffline: true,
      },
    }),
    mkTurn("t6", "ECB rate?", "Draft rate is {{check:c1}}"),
    mkTurn("t7", "Third recent", "A".repeat(120)),
  ];

  const history = buildBoundedConversationHistory(turns, 3, 50);
  // Expect 3 completed turns (t5, t6, t7) -> 6 messages; t1 dropped by window, t2/t3/t4 skipped.
  assert.equal(history.length, 6);
  assert.deepEqual(history[0], { role: "user", content: "Kotlin version?" });
  assert.deepEqual(history[1], {
    role: "assistant",
    content: "Latest stable Kotlin is 2.5.0.",
  });
  assert.deepEqual(history[2], { role: "user", content: "ECB rate?" });
  assert.deepEqual(history[3], {
    role: "assistant",
    content: "Draft rate is [pending check]",
  });
  assert.equal(history[4]?.content, "Third recent");
  assert.equal(history[5]?.content.length, 50);
  assert.ok(history[5]?.content.endsWith("…"));
});

test("OfflineFirstCoordinator forwards multi-turn history and blocks Turn-2 queries leaking Turn-1 PII", async () => {
  const leakyDraft = JSON.stringify({
    schema_version: "1.0",
    answer_grounding: "mixed_memory_and_checks",
    offline_uncertainty: 0.88,
    pending_checks: [
      {
        id: "c1",
        query: "ECB deposit rate for Clara Holmberg invoice",
        check_type: "live_fact",
        invalidation_scope: "slot_fill",
        model_uncertainty: 0.88,
      },
    ],
    draft_markdown: "I will check the current ECB deposit rate for the invoice.",
  });

  const engine = new ScriptedLocalLlmEngine([{ chunks: [leakyDraft] }]);
  const store = new InMemoryOfflineDraftStore();
  const coordinator = new OfflineFirstCoordinator({
    localLlmEngine: engine,
    queueRepository: store,
    searchClient: { async searchPublicFact() { return []; } },
    calibratorProvider: () => BUNDLED_CALIBRATOR,
  });

  const history = [
    {
      role: "user" as const,
      content:
        "Draft an invoice note for Clara Holmberg (email clara@acme-internal.example).",
    },
    {
      role: "assistant" as const,
      content: "Here is a concise invoice note for Clara Holmberg.",
    },
  ];

  const res = await coordinator.draftOffline({
    turnId: "mt-privacy-1",
    userPrompt: "Now add today's ECB deposit facility rate for her invoice.",
    conversationHistory: history,
    planFirst: true,
    earlyExitIfChecksNeeded: false,
    draftedOffline: true,
  });

  // Engine received the exact multi-turn history array
  assert.deepEqual(engine.calls[0]?.history, history);
  // Privacy Firewall blocked c1 because Turn-1 introduced Clara Holmberg
  assert.equal(res.record.checks.length, 1);
  assert.equal(res.record.checks[0]?.allowedByPrivacyGate, false);
  assert.equal(res.record.checks[0]?.status, "blocked_privacy");
});

test("LlamaRnLocalLlmEngine and OpenAiCompatLocalLlmEngine serialize multi-turn history between system and user", async () => {
  let capturedLlamaMessages: LlamaRnCompletionParams["messages"] | undefined;
  const llamaEngine = new LlamaRnLocalLlmEngine({
    loader: async () => ({
      async initLlama(_params: LlamaRnInitParams): Promise<LlamaRnContext> {
        return {
          async completion(params: LlamaRnCompletionParams) {
            capturedLlamaMessages = params.messages;
            return {
              text: '{"answer_markdown":"ok"}',
              content: '{"answer_markdown":"ok"}',
              tokens_predicted: 5,
            };
          },
          async release() {},
        };
      },
    }),
  });
  await llamaEngine.loadModel({
    modelId: ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id,
    modelPath: "/tmp/mock.gguf",
  });

  const history = [
    { role: "user" as const, content: "Tell me about Kotlin." },
    { role: "assistant" as const, content: "Kotlin is a statically typed language." },
  ];

  await llamaEngine.generateConstrainedStream(
    {
      prompt: "What is its latest version?",
      systemPrompt: "System prompt",
      history,
      disableThinking: true,
    },
    () => {},
  );

  assert.deepEqual(capturedLlamaMessages, [
    { role: "system", content: "System prompt" },
    { role: "user", content: "Tell me about Kotlin." },
    { role: "assistant", content: "Kotlin is a statically typed language." },
    { role: "user", content: "What is its latest version?" },
  ]);

  let capturedHttpBody = "";
  const httpEngine = new OpenAiCompatLocalLlmEngine({
    fetchFn: async (_url, init) => {
      capturedHttpBody = String(init?.body ?? "");
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: "Kotlin 2.5.0" } }],
          usage: { completion_tokens: 4 },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    },
  });
  await httpEngine.loadModel({
    modelId: ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id,
    modelPath: "http://127.0.0.1:8080/v1",
  });

  await httpEngine.generateConstrainedStream(
    {
      prompt: "What is its latest version?",
      systemPrompt: "System prompt",
      history,
      disableThinking: true,
    },
    () => {},
  );

  const parsedBody = JSON.parse(capturedHttpBody) as {
    messages: Array<{ role: string; content: string }>;
  };
  assert.deepEqual(parsedBody.messages, [
    { role: "system", content: "System prompt" },
    { role: "user", content: "Tell me about Kotlin." },
    { role: "assistant", content: "Kotlin is a statically typed language." },
    { role: "user", content: "What is its latest version?" },
  ]);
});

test("bundled v30_1_7b_grpo_q4km_calibrator.json loads and scores cleanly", () => {
  const v30Path = path.resolve(
    __dirname,
    "../../shared/offline_first/v30_1_7b_grpo_q4km_calibrator.json",
  );
  const v30Cal = OfflineUncertaintyCalibrator.fromJsonText(
    fs.readFileSync(v30Path, "utf8"),
  );
  const localDecision = v30Cal.scoreDraft(
    {
      schema_version: "1.0",
      draft_markdown: "HTTP 404 means the requested resource was not found.",
      answer_grounding: "user_text_only",
      offline_uncertainty: 0.05,
      pending_checks: [],
    },
    "What does HTTP 404 mean?",
    0.1,
    0.05,
  );
  assert.equal(localDecision.action, "accept_offline");
  assert.ok(localDecision.calibratedProbability >= 0 && localDecision.calibratedProbability <= 1);
  const noEntropyDecision = v30Cal.scoreDraft(
    {
      schema_version: "1.0",
      draft_markdown: "HTTP 404 means the requested resource was not found.",
      answer_grounding: "unverified_memory",
      offline_uncertainty: 0.05,
      pending_checks: [],
    },
    "What does HTTP 404 mean?",
    null,
    null,
  );
  assert.equal(noEntropyDecision.action, "accept_offline");
});

test("LiveOfflineCheckSearchGateway prioritizes direct Serper BYOK Google Search and parses Answer Box + organic", async () => {
  const seenRequests: Array<{ url: string; apiKey: string | null; body: string }> = [];
  const gateway = new LiveOfflineCheckSearchGateway({
    serperApiKeyProvider: () => "serper_test_key_123",
    fetchFn: async (input, init) => {
      const headers = new Headers(init?.headers);
      seenRequests.push({
        url: String(input),
        apiKey: headers.get("X-API-KEY"),
        body: String(init?.body ?? ""),
      });
      return new Response(
        JSON.stringify({
          answerBox: {
            title: "Kotlin Releases",
            answer: "Kotlin 2.5.0",
            snippet: "The latest stable version of Kotlin is 2.5.0.",
            link: "https://kotlinlang.org/docs/releases.html",
          },
          organic: [
            {
              title: "JetBrains/kotlin Releases",
              snippet: "Kotlin 2.5.0 release notes.",
              link: "https://github.com/JetBrains/kotlin/releases",
            },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    },
  });

  const results = await gateway.searchPublicFact("latest stable Kotlin version", 2);
  assert.equal(seenRequests.length, 1);
  assert.equal(seenRequests[0]?.url, "https://google.serper.dev/search");
  assert.equal(seenRequests[0]?.apiKey, "serper_test_key_123");
  assert.equal(results.length, 2);
  assert.ok(results[0]?.snippet.includes("2.5.0"));
  assert.equal(results[0]?.sourceUrl, "https://kotlinlang.org/docs/releases.html");
  assert.equal(results[1]?.sourceUrl, "https://github.com/JetBrains/kotlin/releases");

  const kgOnly = parseSerperSearchResults(
    {
      knowledgeGraph: {
        title: "Kotlin",
        description: "Cross-platform statically typed language",
        attributes: { "Stable release": "2.5.0" },
        website: "https://kotlinlang.org/",
      },
    },
    "latest Kotlin",
    2,
  );
  assert.equal(kgOnly.length, 1);
  assert.ok(kgOnly[0]?.snippet.includes("Stable release: 2.5.0"));
});

test("ExpoSqliteOfflineDraftStore persists and clears app settings such as serper_api_key", async () => {
  const settingsMap = new Map<string, string>();
  const mockDb: ExpoSqliteDatabaseLike = {
    async execAsync() {},
    async runAsync(sql: string, ...params: unknown[]) {
      if (sql.includes("INSERT OR REPLACE INTO app_settings")) {
        settingsMap.set(String(params[0]), String(params[1]));
      } else if (sql.includes("DELETE FROM app_settings")) {
        settingsMap.delete(String(params[0]));
      }
    },
    async getFirstAsync<T>(sql: string, ...params: unknown[]): Promise<T | null> {
      if (sql.includes("FROM app_settings")) {
        const val = settingsMap.get(String(params[0]));
        return val !== undefined ? ({ value: val } as unknown as T) : null;
      }
      return null;
    },
    async getAllAsync<T>(): Promise<T[]> {
      return [];
    },
  };

  const store = new ExpoSqliteOfflineDraftStore(mockDb);
  assert.equal(await store.getSetting("serper_api_key"), null);
  await store.setSetting("serper_api_key", "  my_serper_key  ");
  assert.equal(await store.getSetting("serper_api_key"), "my_serper_key");
  await store.setSetting("serper_api_key", "   ");
  assert.equal(await store.getSetting("serper_api_key"), null);
});
