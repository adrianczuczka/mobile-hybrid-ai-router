import {
  DRAFT_PLAN_FIRST_SYSTEM_PROMPT,
  DRAFT_SYSTEM_PROMPT,
  OFFLINE_DRAFT_JSON_SCHEMA,
  OFFLINE_DRAFT_PLAN_FIRST_JSON_SCHEMA,
  ONLINE_SYNTHESIS_JSON_SCHEMA,
  ONLINE_SYNTHESIS_SYSTEM_PROMPT,
  PRIVACY_QUERY_REWRITE_JSON_SCHEMA,
  PRIVACY_QUERY_REWRITE_SYSTEM_PROMPT,
  RECONCILIATION_JSON_SCHEMA,
  RECONCILIATION_SYSTEM_PROMPT,
  buildDeterministicOnlineSynthesisResult,
  buildLineDiff,
  buildOnlineSynthesisUserPayload,
  buildPrivacyQueryRewriteUserPayload,
  buildReconciliationUserPayload,
  extractCompletedPlanPrefix,
  extractPartialJsonStringField,
  gatePendingChecks,
  parseOnlineFastPathOutput,
  parseOnlineSynthesisResponse,
  parsePrivacyQueryRewriteResponse,
  repairOfflineDraftOutput,
  repairReconciliationOutput,
} from "../../../packages/offline-first-core-ts/src/index.ts";
import type {
  CalibrationAction,
  CalibrationDecision,
  DiffLine,
  OfflineDraftResponse,
  OfflineUncertaintyCalibrator,
  ParsedPlanPrefix,
  PendingCheck,
  PrivacyGateOutcome,
  ReconciliationResult,
  RetrievedCheckFact,
  SynthesisMode,
} from "../../../packages/offline-first-core-ts/src/index.ts";
import type {
  ChatHistoryMessage,
  LocalLlmEngine,
  LocalStreamEvent,
} from "../engine/LocalLlmEngine.ts";
import type { OfflineCheckSearchClient } from "../search/OfflineCheckSearchGateway.ts";
import {
  buildStoredChecks,
  type OfflineDraftRecord,
  type OfflineDraftStatus,
  type OfflineQueueRepository,
  type RetrievedEvidenceItem,
  type StoredCheckState,
} from "../storage/OfflineDraftStore.ts";

export interface OfflineFirstTurnResult {
  record: OfflineDraftRecord;
  diffLines: DiffLine[];
  warnings: string[];
  ttftMs: number | null;
  tokenCount: number | null;
  decodeTokensPerSec: number | null;
  draftRepaired?: boolean;
  reconcileRepaired?: boolean;
  earlyExitedForOnlineSync?: boolean;
  rewrittenPrivacyCheckIds?: string[];
}

export interface DraftOfflineOptions {
  turnId: string;
  userPrompt: string;
  /**
   * Optional bounded sliding window of prior completed user/assistant turns
   * for multi-turn context. Prior user messages are also folded into the
   * fail-closed Privacy Firewall screen so Turn-1 private entities cannot leak
   * into Turn-2 outbound search queries.
   */
  conversationHistory?: readonly ChatHistoryMessage[];
  /**
   * When true, uses Plan-First JSON Schema key order (`pending_checks` before
   * `draft_markdown`). Only enable for models trained on Plan-First order (v2.0+).
   */
  planFirst?: boolean;
  /**
   * When true (online with automatic verification enabled):
   * - On Plan-First models, aborts draft generation immediately once non-empty
   *   `pending_checks` finish streaming (~15-30 tokens) to skip generating a
   *   throwaway offline draft before live search.
   * - On legacy Draft-First models, suppresses flashing partial offline-draft
   *   prose while online verification is about to run.
   */
  earlyExitIfChecksNeeded?: boolean;
  /** Whether the user drafted this turn while offline (or awaiting manual approval). */
  draftedOffline?: boolean;
  onStage?: (stage: string) => void;
  onPartialDraft?: (partialMarkdown: string) => void;
}

export interface SyncAndReconcileOptions {
  turnId: string;
  isOnline: boolean;
  /**
   * Controls post-search local generation:
   * - `"online_direct"`: streams unconstrained plain markdown grounded in
   *   `retrieved_facts` (no JSON envelope overhead) with deterministic citation metadata.
   * - `"reconcile_offline_draft"`: runs `ReconciliationResultV1` JSON with `changes[]`
   *   and premise-invalidation detection against the persisted offline draft.
   * Defaults to `"online_direct"` when `record.draftedOffline === false`, else
   * `"reconcile_offline_draft"`.
   */
  synthesisMode?: SynthesisMode;
  conversationHistory?: readonly ChatHistoryMessage[];
  manualFactOverrides?: Record<string, string>;
  editedQueries?: Record<string, string>;
  onStage?: (stage: string) => void;
  onPartialReconciled?: (partialMarkdown: string) => void;
}

export interface OfflineFirstCoordinatorOptions {
  localLlmEngine: LocalLlmEngine;
  queueRepository: OfflineQueueRepository;
  searchClient: OfflineCheckSearchClient;
  calibratorProvider: () => OfflineUncertaintyCalibrator | null;
  nowMs?: () => number;
  wallClockMs?: () => number;
  /**
   * When enabled, performs at most ONE local on-device LLM rewrite for any
   * pending check blocked by the Privacy Firewall, then re-runs the exact same
   * fail-closed gate on the rewritten query. Off by default for deterministic
   * single-turn unit tests; enabled in production mobile apps.
   */
  enablePrivacyQueryRewrite?: boolean;
}

function buildPrivacyContextPrompt(
  userPrompt: string,
  history?: readonly ChatHistoryMessage[],
): string {
  if (!history || history.length === 0) return userPrompt;
  const priorUserTurns = history
    .filter((m) => m.role === "user" && m.content.trim().length > 0)
    .map((m) => m.content.trim());
  if (priorUserTurns.length === 0) return userPrompt;
  return [...priorUserTurns, userPrompt].join("\n");
}

function defaultNowMs(): number {
  if (
    typeof globalThis.performance !== "undefined" &&
    typeof globalThis.performance.now === "function"
  ) {
    return globalThis.performance.now();
  }
  return Date.now();
}

function formatContractErrorPreview(
  rawOutput: string,
  tokenCount: number | null,
): string {
  const singleLine = rawOutput.replace(/\s+/g, " ").trim();
  const preview =
    singleLine.length > 100 ? `${singleLine.slice(0, 100)}…` : singleLine;
  const tokPart = tokenCount !== null ? `tokens=${tokenCount}, ` : "";
  return `(${tokPart}preview="${preview}")`;
}

/**
 * End-to-end Offline-First coordinator for React Native (iOS & Android):
 *
 * 1. Drafts offline with GBNF JSON Schema constrained decoding (`OfflineDraftResponse`),
 *    `< 1 ms` dual-branch uncertainty calibration, and fail-closed privacy firewall gating.
 * 2. Persists drafts locally (`OfflineQueueRepository`) so pending checks survive restarts.
 * 3. Syncs and reconciles when online (or with local manual fact overrides for premise-flip
 *    testing), sending only privacy-approved blinded queries to live search and running local
 *    GBNF reconciliation with a line-level visual diff.
 */
export class OfflineFirstCoordinator {
  private localLlmEngine: LocalLlmEngine;
  private readonly queueRepository: OfflineQueueRepository;
  private readonly searchClient: OfflineCheckSearchClient;
  private readonly calibratorProvider: () => OfflineUncertaintyCalibrator | null;
  private readonly nowMs: () => number;
  private readonly wallClockMs: () => number;
  private readonly enablePrivacyQueryRewrite: boolean;

  constructor(options: OfflineFirstCoordinatorOptions) {
    this.localLlmEngine = options.localLlmEngine;
    this.queueRepository = options.queueRepository;
    this.searchClient = options.searchClient;
    this.calibratorProvider = options.calibratorProvider;
    this.nowMs = options.nowMs ?? defaultNowMs;
    this.wallClockMs = options.wallClockMs ?? Date.now;
    this.enablePrivacyQueryRewrite = options.enablePrivacyQueryRewrite ?? false;
  }

  getLocalLlmEngine(): LocalLlmEngine {
    return this.localLlmEngine;
  }

  setLocalLlmEngine(engine: LocalLlmEngine): void {
    this.localLlmEngine = engine;
  }

  async draftOffline(options: DraftOfflineOptions): Promise<OfflineFirstTurnResult> {
    const {
      turnId,
      userPrompt,
      conversationHistory,
      planFirst = false,
      earlyExitIfChecksNeeded = false,
      draftedOffline = true,
      onStage,
      onPartialDraft,
    } = options;
    const engine = this.localLlmEngine;
    const engineState = engine.getState();

    if (engineState.kind !== "ready" && engineState.kind !== "generating") {
      throw new Error(
        "No local model loaded for Offline-First mode. Open Settings, pick " +
          "'llama.rn (Metal / Vulkan)' or 'llama-server (HTTP)', and load a model.",
      );
    }
    const modelId = engineState.modelId;

    onStage?.(earlyExitIfChecksNeeded ? "Planning on-device..." : "Reading prompt on-device...");
    const startMs = this.nowMs();
    const stream: {
      completedText: string | null;
      errorMessage: string | null;
      maxEntropy: number | null;
      prefix8Entropy: number | null;
      completedTtftMs: number | null;
      completedTokens: number | null;
      completedTokPerSec: number | null;
      streamedTokens: number;
      rawBuffer: string;
      lastEmittedPartial: string;
      planPrefixChecked: boolean;
      earlyExitPlan: ParsedPlanPrefix | null;
      earlyExitCancelSent: boolean;
    } = {
      completedText: null,
      errorMessage: null,
      maxEntropy: null,
      prefix8Entropy: null,
      completedTtftMs: null,
      completedTokens: null,
      completedTokPerSec: null,
      streamedTokens: 0,
      rawBuffer: "",
      lastEmittedPartial: "",
      planPrefixChecked: false,
      earlyExitPlan: null,
      earlyExitCancelSent: false,
    };

    const enableOnlinePlanEarlyExit = planFirst && earlyExitIfChecksNeeded;
    const suppressDraftStreamOnLegacyOnline = !planFirst && earlyExitIfChecksNeeded;

    // Always decode under the exact flat Plan-First schema the model was fine-tuned on.
    // On-device testing showed an out-of-distribution `anyOf` schema without `draft_markdown`
    // caused Qwen3-1.7B v3.0 to loop inside `pending_checks` until `maxTokens` truncation.
    // Instead, stream under `OFFLINE_DRAFT_PLAN_FIRST_JSON_SCHEMA` and cancel immediately
    // once a non-empty `pending_checks` array closes (~25-45 tokens).
    await engine.generateConstrainedStream(
      {
        prompt: userPrompt,
        systemPrompt: planFirst ? DRAFT_PLAN_FIRST_SYSTEM_PROMPT : DRAFT_SYSTEM_PROMPT,
        history: conversationHistory,
        maxTokens: 640,
        jsonSchema: planFirst
          ? OFFLINE_DRAFT_PLAN_FIRST_JSON_SCHEMA
          : OFFLINE_DRAFT_JSON_SCHEMA,
        disableThinking: true,
      },
      (event: LocalStreamEvent) => {
        if (event.type === "token") {
          stream.streamedTokens += 1;
          stream.rawBuffer += event.text;

          if (enableOnlinePlanEarlyExit) {
            if (!stream.planPrefixChecked) {
              const prefix = extractCompletedPlanPrefix(stream.rawBuffer);
              if (prefix !== null) {
                stream.planPrefixChecked = true;
                if (prefix.pending_checks.length > 0) {
                  stream.earlyExitPlan = prefix;
                  onStage?.("Checks planned – fetching live sources...");
                  if (!stream.earlyExitCancelSent) {
                    stream.earlyExitCancelSent = true;
                    void engine.cancelActiveGeneration().catch(() => {});
                  }
                  return;
                }
              }
            } else if (stream.earlyExitPlan !== null) {
              return;
            }
          }

          if (stream.earlyExitPlan === null && !suppressDraftStreamOnLegacyOnline) {
            const partial = extractPartialJsonStringField(stream.rawBuffer, "draft_markdown");
            if (partial && partial !== stream.lastEmittedPartial) {
              stream.lastEmittedPartial = partial;
              onPartialDraft?.(partial);
            }
          }
          if (stream.earlyExitPlan === null && (stream.streamedTokens === 1 || stream.streamedTokens % 8 === 0)) {
            onStage?.(
              earlyExitIfChecksNeeded && !stream.planPrefixChecked
                ? `Planning on-device (${stream.streamedTokens} tokens)...`
                : `Drafting on-device (${stream.streamedTokens} tokens)...`,
            );
          }
        } else if (event.type === "completed") {
          stream.completedText = event.fullText;
          // Pass nullable top-5 entropies directly to the dual-branch calibrator without any
          // `-meanLogprob` heuristic substitution.
          stream.maxEntropy = event.maxTokenEntropy;
          stream.prefix8Entropy = event.prefix8TokenEntropy;
          stream.completedTtftMs = event.ttftMs;
          stream.completedTokens = event.tokenCount;
          stream.completedTokPerSec = event.decodeTokensPerSec;
        } else if (event.type === "error") {
          if (stream.earlyExitPlan === null) {
            stream.errorMessage = event.message;
          }
        }
      },
    );

    if (stream.errorMessage !== null) {
      throw new Error(stream.errorMessage);
    }

    const draftLatencyMs = Math.max(0.1, this.nowMs() - startMs);
    let draft: OfflineDraftResponse;
    let draftRepaired = false;
    let earlyExitedForOnlineSync = false;

    const rawOutput = stream.completedText?.trim() ?? "";
    const reportedTokens = stream.completedTokens ?? stream.streamedTokens;
    if (stream.earlyExitPlan !== null) {
      earlyExitedForOnlineSync = true;
      const stubMarkdown = stream.earlyExitPlan.pending_checks
        .map((c) => `{{check:${c.id}}}`)
        .join(" ");
      draft = {
        schema_version: "1.0",
        answer_grounding: stream.earlyExitPlan.answer_grounding,
        offline_uncertainty: stream.earlyExitPlan.offline_uncertainty,
        pending_checks: stream.earlyExitPlan.pending_checks,
        draft_markdown: stubMarkdown,
      };
    } else if (enableOnlinePlanEarlyExit && rawOutput.length > 0) {
      const fastPathParsed = parseOnlineFastPathOutput(rawOutput);
      if (fastPathParsed.kind === "plan_only") {
        earlyExitedForOnlineSync = true;
        const plan = fastPathParsed.plan;
        draft = {
          schema_version: "1.0",
          answer_grounding: plan.answer_grounding,
          offline_uncertainty: plan.offline_uncertainty,
          pending_checks: plan.pending_checks,
          draft_markdown: plan.pending_checks.map((c) => `{{check:${c.id}}}`).join(" "),
        };
      } else {
        const validation = fastPathParsed.repair.validation;
        if (!validation.parsed) {
          const reasons = [...validation.schemaErrors, ...validation.semanticErrors].join("; ");
          throw new Error(
            `Model output did not match OfflineDraftV1 contract: ${reasons} ` +
              formatContractErrorPreview(rawOutput, reportedTokens),
          );
        }
        draft = validation.parsed;
        draftRepaired = fastPathParsed.repair.repaired;
      }
    } else {
      if (!rawOutput) {
        throw new Error("Local model returned an empty response.");
      }
      const repairedDraft = repairOfflineDraftOutput(rawOutput);
      const validation = repairedDraft.validation;
      if (!validation.parsed) {
        const reasons = [...validation.schemaErrors, ...validation.semanticErrors].join("; ");
        throw new Error(
          `Model output did not match OfflineDraftV1 contract: ${reasons} ` +
            formatContractErrorPreview(rawOutput, reportedTokens),
        );
      }
      draft = validation.parsed;
      draftRepaired = repairedDraft.repaired;
    }

    onStage?.("Scoring calibrated uncertainty & privacy firewall...");
    const calDecision = this.scoreWithCalibrator(
      draft,
      userPrompt,
      stream.maxEntropy,
      stream.prefix8Entropy,
    );
    const privacyContextPrompt = buildPrivacyContextPrompt(
      userPrompt,
      conversationHistory,
    );
    let gateOutcome = gatePendingChecks(draft.pending_checks, privacyContextPrompt);
    const rewrittenPrivacyCheckIds: string[] = [];

    if (
      this.enablePrivacyQueryRewrite &&
      gateOutcome.report.blockedCheckIds.length > 0
    ) {
      onStage?.("Blinding private search query locally on-device...");
      const recovery = await this.tryRewriteBlockedChecks(
        engine,
        privacyContextPrompt,
        draft.pending_checks,
        gateOutcome,
      );
      if (recovery.rewrittenIds.length > 0) {
        draft = { ...draft, pending_checks: recovery.updatedChecks };
        gateOutcome = recovery.finalGateOutcome;
        rewrittenPrivacyCheckIds.push(...recovery.rewrittenIds);
      }
    }

    // If we early-exited for online search but the Privacy Firewall blocked EVERY check
    // (nothing can safely leave the phone), generate a full local draft as a private fallback.
    if (
      earlyExitedForOnlineSync &&
      gateOutcome.allowedChecks.length === 0
    ) {
      return this.draftOffline({
        turnId,
        userPrompt,
        conversationHistory,
        planFirst,
        earlyExitIfChecksNeeded: false,
        draftedOffline: true,
        onStage,
        onPartialDraft,
      });
    }

    const storedChecks = buildStoredChecks(draft.pending_checks, gateOutcome);

    let status: OfflineDraftStatus;
    if (draft.pending_checks.length > 0) {
      status = "draft_needs_check";
    } else if (calDecision.action === "accept_offline") {
      status = "local_complete";
    } else {
      status = "local_unverified";
    }

    const warnings: string[] = [];
    if (status === "local_unverified") {
      const pct = Math.trunc(calDecision.calibratedProbability * 100.0);
      warnings.push(
        `Calibrated uncertainty is elevated (${pct}%, action=${calDecision.action}); ` +
          "treat this local answer as unverified until checked online.",
      );
    }
    if (rewrittenPrivacyCheckIds.length > 0) {
      warnings.push(
        `Privacy Firewall safely blinded query locally for: ${rewrittenPrivacyCheckIds.join(", ")}.`,
      );
    }
    if (gateOutcome.report.blockedCheckIds.length > 0) {
      warnings.push(
        `Privacy Firewall blocked ${gateOutcome.report.blockedCheckIds.length} check(s) ` +
          `containing private context: ${gateOutcome.report.blockedCheckIds.join(", ")}.`,
      );
    }

    const record: OfflineDraftRecord = {
      turnId,
      userPrompt,
      createdAtMs: this.wallClockMs(),
      status,
      draft,
      calibratedProbability: calDecision.calibratedProbability,
      calibratorAction: calDecision.action,
      calibratorLatencyMs: calDecision.latencyMs,
      checks: storedChecks,
      reconciliation: null,
      modelId,
      runtimeId: engine.runtimeId,
      draftLatencyMs,
      reconcileLatencyMs: null,
      draftedOffline,
    };

    await this.queueRepository.saveDraft(record);
    return {
      record,
      diffLines: [],
      warnings,
      ttftMs: stream.completedTtftMs,
      tokenCount: stream.completedTokens ?? stream.streamedTokens,
      decodeTokensPerSec: stream.completedTokPerSec,
      draftRepaired,
      earlyExitedForOnlineSync,
      rewrittenPrivacyCheckIds,
    };
  }

  async syncAndReconcile(
    options: SyncAndReconcileOptions,
  ): Promise<OfflineFirstTurnResult> {
    const { turnId, isOnline, onStage, onPartialReconciled } = options;
    const manualFactOverrides = options.manualFactOverrides ?? {};
    const editedQueries = options.editedQueries ?? {};

    const existing = await this.queueRepository.getDraft(turnId);
    if (!existing) {
      throw new Error(`Offline draft '${turnId}' not found in local queue.`);
    }
    if (existing.draft.pending_checks.length === 0) {
      throw new Error("This draft has no pending checks to reconcile.");
    }

    const effectivePendingChecks = existing.draft.pending_checks.map((check) => {
      const edited = editedQueries[check.id]?.trim();
      return edited ? { ...check, query: edited.slice(0, 240) } : check;
    });

    const hasOverridesForAll = existing.checks.every(
      (c) => !c.allowedByPrivacyGate || Boolean(manualFactOverrides[c.id]?.trim()),
    );
    if (!isOnline && !hasOverridesForAll) {
      throw new Error(
        "Device is offline. Reconnect to fetch live facts, or use 'Test Premise Flip' " +
          "to supply a local override fact.",
      );
    }

    // Defense-in-depth: re-run fail-closed privacy gate immediately before any network call.
    onStage?.("Auditing pending checks with fail-closed Privacy Firewall...");
    const privacyContextPrompt = buildPrivacyContextPrompt(
      existing.userPrompt,
      options.conversationHistory,
    );
    const gateOutcome = gatePendingChecks(
      effectivePendingChecks,
      privacyContextPrompt,
    );
    const allowedById = new Map(gateOutcome.allowedChecks.map((c) => [c.id, c]));

    const updatedChecks: StoredCheckState[] = [];
    const retrievedFacts: RetrievedCheckFact[] = [];
    const warnings: string[] = [];

    for (const check of effectivePendingChecks) {
      const allowedCheck = allowedById.get(check.id);
      const overrideFact = manualFactOverrides[check.id]?.trim() || null;

      if (!allowedCheck && !overrideFact) {
        const reasons: string[] = [];
        for (const v of gateOutcome.report.violations) {
          if (v.checkId !== check.id) continue;
          const label = `${v.rule}: ${v.detail}`;
          if (!reasons.includes(label)) reasons.push(label);
        }
        warnings.push(
          `Blocked check ${check.id} from leaving device (${reasons.join(", ")}).`,
        );
        updatedChecks.push({
          id: check.id,
          query: check.query,
          checkType: check.check_type,
          invalidationScope: check.invalidation_scope,
          modelUncertainty: check.model_uncertainty,
          allowedByPrivacyGate: false,
          blockReasons: reasons,
          status: "blocked_privacy",
          evidence: [],
        });
        retrievedFacts.push({
          check_id: check.id,
          status: "unavailable",
          fact: null,
          source_urls: [],
          error: "Blocked by on-device Privacy Firewall.",
        });
        continue;
      }

      if (overrideFact !== null) {
        const item: RetrievedEvidenceItem = {
          checkId: check.id,
          query: check.query,
          title: `Manual Fact Override (${check.id})`,
          snippet: overrideFact,
          sourceUrl: "",
          isManualOverride: true,
        };
        retrievedFacts.push({
          check_id: check.id,
          status: "ok",
          fact: overrideFact,
          source_urls: [],
        });
        updatedChecks.push({
          id: check.id,
          query: check.query,
          checkType: check.check_type,
          invalidationScope: check.invalidation_scope,
          modelUncertainty: check.model_uncertainty,
          allowedByPrivacyGate: Boolean(allowedCheck),
          blockReasons: [],
          status: "synced_override",
          evidence: [item],
        });
      } else {
        const approved = allowedCheck!;
        onStage?.(`Fetching blinded public fact for ${check.id}: "${approved.query}"...`);
        const snippets = await this.searchClient.searchPublicFact(approved.query, 2);
        const items: RetrievedEvidenceItem[] = snippets.map((s) => ({
          checkId: check.id,
          query: approved.query,
          title: s.title.slice(0, 80),
          snippet: s.snippet.slice(0, 220),
          sourceUrl: s.sourceUrl,
          isManualOverride: false,
        }));

        if (items.length === 0) {
          warnings.push(`No live snippet returned for ${check.id} ("${approved.query}").`);
          retrievedFacts.push({
            check_id: check.id,
            status: "unavailable",
            fact: null,
            source_urls: [],
            error: "No live results returned.",
          });
        } else {
          const combinedSnippet = items
            .map((it) => `${it.title}: ${it.snippet}`)
            .join(" | ");
          retrievedFacts.push({
            check_id: check.id,
            status: "ok",
            fact: combinedSnippet,
            source_urls: items
              .map((it) => it.sourceUrl)
              .filter((u) => u.trim().length > 0),
          });
        }

        updatedChecks.push({
          id: check.id,
          query: approved.query,
          checkType: check.check_type,
          invalidationScope: check.invalidation_scope,
          modelUncertainty: check.model_uncertainty,
          allowedByPrivacyGate: true,
          blockReasons: [],
          status: items.length > 0 ? "synced" : "no_results",
          evidence: items,
        });
      }
    }

    await this.queueRepository.updateEvidence(turnId, updatedChecks);

    if (!retrievedFacts.some((f) => f.status === "ok")) {
      const allBlocked = updatedChecks.every((c) => !c.allowedByPrivacyGate);
      const fallbackWarning = allBlocked
        ? "All pending checks were blocked by the Privacy Firewall; draft kept locally without network calls."
        : "No live public evidence was returned for the allowed checks; draft kept locally.";
      const finalWarnings = [...new Set([...warnings, fallbackWarning])];
      const isPlaceholderStub =
        existing.draft.draft_markdown.replace(/\{\{check:c[0-9]+\}\}/g, "").trim().length === 0;
      const fallbackDraft = isPlaceholderStub
        ? {
            ...existing.draft,
            draft_markdown: `Live search did not return matching results yet: ${existing.draft.draft_markdown}. Tap the status pill below to retry or edit the search query.`,
          }
        : existing.draft;
      const updatedRecord: OfflineDraftRecord = {
        ...existing,
        draft: fallbackDraft,
        checks: updatedChecks,
      };
      if (isPlaceholderStub) {
        await this.queueRepository.saveDraft(updatedRecord);
      }
      return {
        record: updatedRecord,
        diffLines: [],
        warnings: finalWarnings,
        ttftMs: null,
        tokenCount: null,
        decodeTokensPerSec: null,
      };
    }

    const engine = this.localLlmEngine;
    const engineState = engine.getState();
    if (engineState.kind !== "ready" && engineState.kind !== "generating") {
      throw new Error(
        "No local model loaded to reconcile retrieved facts. Load a local model in Settings first.",
      );
    }

    const synthesisMode: SynthesisMode =
      options.synthesisMode ??
      (existing.draftedOffline === false ? "online_direct" : "reconcile_offline_draft");
    const isOnlineDirect = synthesisMode === "online_direct";

    onStage?.(
      isOnlineDirect
        ? "Writing verified answer on-device..."
        : "Reconciling draft locally on-device (GBNF JSON)...",
    );
    const recPrompt = isOnlineDirect
      ? buildOnlineSynthesisUserPayload(existing.userPrompt, retrievedFacts)
      : buildReconciliationUserPayload(
          existing.userPrompt,
          existing.draft,
          retrievedFacts,
        );

    const startMs = this.nowMs();
    const recStream: {
      completedText: string | null;
      errorMessage: string | null;
      streamedTokens: number;
      ttftMs: number | null;
      tokens: number | null;
      tokPerSec: number | null;
      rawBuffer: string;
      lastEmittedReconciled: string;
    } = {
      completedText: null,
      errorMessage: null,
      streamedTokens: 0,
      ttftMs: null,
      tokens: null,
      tokPerSec: null,
      rawBuffer: "",
      lastEmittedReconciled: "",
    };

    await engine.generateConstrainedStream(
      {
        prompt: recPrompt,
        systemPrompt: isOnlineDirect
          ? ONLINE_SYNTHESIS_SYSTEM_PROMPT
          : RECONCILIATION_SYSTEM_PROMPT,
        history: isOnlineDirect ? options.conversationHistory : undefined,
        maxTokens: 512,
        jsonSchema: isOnlineDirect
          ? ONLINE_SYNTHESIS_JSON_SCHEMA
          : RECONCILIATION_JSON_SCHEMA,
        disableThinking: true,
      },
      (event: LocalStreamEvent) => {
        if (event.type === "token") {
          recStream.streamedTokens += 1;
          recStream.rawBuffer += event.text;
          const partial = extractPartialJsonStringField(
            recStream.rawBuffer,
            isOnlineDirect ? "answer_markdown" : "updated_markdown",
          );
          if (partial && partial !== recStream.lastEmittedReconciled) {
            recStream.lastEmittedReconciled = partial;
            onPartialReconciled?.(partial);
          }
          if (recStream.streamedTokens === 1 || recStream.streamedTokens % 8 === 0) {
            onStage?.(
              isOnlineDirect
                ? `Writing verified answer (${recStream.streamedTokens} tokens)...`
                : `Reconciling on-device (${recStream.streamedTokens} tokens)...`,
            );
          }
        } else if (event.type === "completed") {
          recStream.completedText = event.fullText;
          recStream.ttftMs = event.ttftMs;
          recStream.tokens = event.tokenCount;
          recStream.tokPerSec = event.decodeTokensPerSec;
        } else if (event.type === "error") {
          recStream.errorMessage = event.message;
        }
      },
    );

    if (recStream.errorMessage !== null) {
      throw new Error(recStream.errorMessage);
    }
    const rawOutput = recStream.completedText?.trim();
    if (!rawOutput) {
      throw new Error("Local model returned an empty reconciliation response.");
    }

    const reconcileLatencyMs = Math.max(0.1, this.nowMs() - startMs);
    let reconciliation: ReconciliationResult;
    let reconcileRepaired = false;

    if (isOnlineDirect) {
      const cleanMarkdown = parseOnlineSynthesisResponse(rawOutput);
      if (!cleanMarkdown) {
        throw new Error("Local model returned an empty verified answer.");
      }
      reconciliation = buildDeterministicOnlineSynthesisResult(
        cleanMarkdown,
        retrievedFacts,
      );
    } else {
      const expectedIds = new Set(existing.draft.pending_checks.map((c) => c.id));
      const repairResult = repairReconciliationOutput(rawOutput, expectedIds);
      const recValidation = repairResult.validation;
      if (!recValidation.parsed) {
        const reasons = [...recValidation.schemaErrors, ...recValidation.semanticErrors].join("; ");
        throw new Error(
          `Reconciliation output failed ReconciliationResultV1 validation: ${reasons} ` +
            formatContractErrorPreview(
              rawOutput,
              recStream.tokens ?? recStream.streamedTokens,
            ),
        );
      }
      if (repairResult.repaired && repairResult.repairNotes.length > 0) {
        warnings.push(
          `Normalized reconciliation metadata (${repairResult.repairNotes.join(" ")})`,
        );
      }
      reconciliation = recValidation.parsed;
      reconcileRepaired = repairResult.repaired;
    }

    const nextStatus: OfflineDraftStatus =
      reconciliation.status === "rewritten_premise_changed"
        ? "reconciled_premise_flip"
        : "reconciled_slots";

    await this.queueRepository.saveReconciliation(
      turnId,
      reconciliation,
      nextStatus,
      reconcileLatencyMs,
    );

    const updatedRecord: OfflineDraftRecord = {
      ...existing,
      status: nextStatus,
      checks: updatedChecks,
      reconciliation,
      reconcileLatencyMs,
    };
    const diffLines = buildLineDiff(
      existing.draft.draft_markdown,
      reconciliation.updated_markdown,
    );

    return {
      record: updatedRecord,
      diffLines,
      warnings,
      ttftMs: recStream.ttftMs,
      tokenCount: recStream.tokens ?? recStream.streamedTokens,
      decodeTokensPerSec: recStream.tokPerSec,
      reconcileRepaired,
    };
  }

  async loadPersistedDrafts(limit = 25): Promise<OfflineFirstTurnResult[]> {
    const records = await this.queueRepository.listDrafts(limit);
    return records.map((record) => {
      const diffLines = record.reconciliation
        ? buildLineDiff(record.draft.draft_markdown, record.reconciliation.updated_markdown)
        : [];
      return {
        record,
        diffLines,
        warnings: [],
        ttftMs: null,
        tokenCount: null,
        decodeTokensPerSec: null,
      };
    });
  }

  async deleteDraft(turnId: string): Promise<void> {
    await this.queueRepository.deleteDraft(turnId);
  }

  private async tryRewriteBlockedChecks(
    engine: LocalLlmEngine,
    userPrompt: string,
    originalChecks: readonly PendingCheck[],
    initialGate: PrivacyGateOutcome,
  ): Promise<{
    updatedChecks: PendingCheck[];
    finalGateOutcome: PrivacyGateOutcome;
    rewrittenIds: string[];
  }> {
    const blockedIdSet = new Set(initialGate.report.blockedCheckIds);
    const blockedChecks = originalChecks.filter((c) => blockedIdSet.has(c.id));
    if (blockedChecks.length === 0) {
      return {
        updatedChecks: [...originalChecks],
        finalGateOutcome: initialGate,
        rewrittenIds: [],
      };
    }

    const blockReasonsById: Record<string, string[]> = {};
    for (const v of initialGate.report.violations) {
      if (!blockedIdSet.has(v.checkId)) continue;
      const list = blockReasonsById[v.checkId] ?? [];
      const label = `${v.rule}: ${v.detail}`;
      if (!list.includes(label)) list.push(label);
      blockReasonsById[v.checkId] = list;
    }

    let rawRewrite: string | null = null;
    try {
      await engine.generateConstrainedStream(
        {
          prompt: buildPrivacyQueryRewriteUserPayload(
            userPrompt,
            blockedChecks,
            blockReasonsById,
          ),
          systemPrompt: PRIVACY_QUERY_REWRITE_SYSTEM_PROMPT,
          maxTokens: 256,
          jsonSchema: PRIVACY_QUERY_REWRITE_JSON_SCHEMA,
          disableThinking: true,
        },
        (event: LocalStreamEvent) => {
          if (event.type === "completed") {
            rawRewrite = event.fullText;
          }
        },
      );
    } catch {
      return {
        updatedChecks: [...originalChecks],
        finalGateOutcome: initialGate,
        rewrittenIds: [],
      };
    }

    if (!rawRewrite) {
      return {
        updatedChecks: [...originalChecks],
        finalGateOutcome: initialGate,
        rewrittenIds: [],
      };
    }

    const rewrites = parsePrivacyQueryRewriteResponse(rawRewrite);
    const rewrittenIds: string[] = [];
    const updatedChecks = originalChecks.map((check) => {
      if (!blockedIdSet.has(check.id)) return check;
      const candidateQuery = rewrites[check.id];
      if (!candidateQuery || candidateQuery === check.query) return check;
      const candidateCheck: PendingCheck = { ...check, query: candidateQuery };
      // Fail-closed re-gate: accept ONLY if the exact same privacy gate passes.
      const reGate = gatePendingChecks([candidateCheck], userPrompt);
      if (reGate.allowedChecks.length === 1) {
        rewrittenIds.push(check.id);
        return candidateCheck;
      }
      return check;
    });

    if (rewrittenIds.length === 0) {
      return {
        updatedChecks: [...originalChecks],
        finalGateOutcome: initialGate,
        rewrittenIds: [],
      };
    }

    return {
      updatedChecks,
      finalGateOutcome: gatePendingChecks(updatedChecks, userPrompt),
      rewrittenIds,
    };
  }

  private scoreWithCalibrator(
    draft: OfflineDraftResponse,
    userPrompt: string,
    maxEntropy: number | null,
    prefix8Entropy: number | null,
  ): CalibrationDecision {
    const calibrator = this.calibratorProvider();
    if (calibrator) {
      return calibrator.scoreDraft(draft, userPrompt, maxEntropy, prefix8Entropy);
    }
    const prob = Math.min(1.0, Math.max(0.0, draft.offline_uncertainty));
    let action: CalibrationAction = "accept_offline";
    if (prob >= 0.65 || draft.pending_checks.length > 0) {
      action = "defer_to_checks";
    } else if (prob >= 0.25) {
      action = "background_verify";
    }
    return {
      rawProbability: prob,
      calibratedProbability: prob,
      action,
      latencyMs: 0.0,
    };
  }
}
