/**
 * UI view-model types and pure presentation helpers for Offline-First chat turns.
 */
import {
  isStaleTtl24h,
  resolveCheckChipState,
  type AnswerGrounding,
  type CalibrationAction,
  type ClaimChipState,
  type DiffLine,
} from "../../../packages/offline-first-core-ts/src/index.ts";
import type { OfflineFirstTurnResult } from "../coordinator/OfflineFirstCoordinator.ts";
import type { LocalModelSpec } from "../engine/LocalLlmEngine.ts";
import type {
  OfflineDraftStatus,
  StoredCheckState,
} from "../storage/OfflineDraftStore.ts";

export type RuntimeMode = "llama_rn" | "llama_server_http";

export interface CitationItem {
  index: number;
  title: string;
  url: string;
  domain: string;
  snippet: string;
}

export interface OfflineTurnView {
  status: OfflineDraftStatus;
  answerGrounding: AnswerGrounding;
  calibratedProbability: number;
  calibratorAction: CalibrationAction;
  calibratorLatencyMs: number;
  checks: StoredCheckState[];
  isReconciled: boolean;
  isLocalUnverified: boolean;
  premiseInvalidated: boolean;
  changeSummary: string | null;
  originalDraftMarkdown: string;
  reconciledMarkdown: string | null;
  diffLines: DiffLine[];
  isSyncing: boolean;
  createdAtMs: number;
  isAwaitingApproval: boolean;
  draftedOffline: boolean;
}

export interface ChatTurnView {
  id: string;
  prompt: string;
  answer: string;
  streamingStage: string | null;
  isStreaming: boolean;
  errorMessage: string | null;
  warnings: string[];
  citations: CitationItem[];
  offlineFirst: OfflineTurnView | null;
  ttftMs: number | null;
  decodeTokensPerSec: number | null;
  draftLatencyMs: number | null;
  reconcileLatencyMs: number | null;
}

export interface ModelItemView {
  spec: LocalModelSpec;
  localPath: string;
  isInstalled: boolean;
  isDownloading: boolean;
  downloadProgress: number | null;
  isLoaded: boolean;
  isLoading: boolean;
}

export type StatusPillTone = "verified" | "pending" | "danger" | "primary";

export interface StatusPillSpec {
  label: string;
  tone: StatusPillTone;
}

/**
 * Extracts a clean hostname from an HTTP(S) URL for compact source chips.
 */
export function extractDomain(rawUrl: string): string {
  const trimmed = rawUrl.trim();
  if (!trimmed) return "";
  try {
    const parsed = new URL(trimmed);
    return parsed.hostname.replace(/^www\./i, "");
  } catch {
    return trimmed;
  }
}

/**
 * Validates that a citation URL uses `http:` or `https:` with no control characters.
 */
export function isSafeHttpUrl(rawUrl: string): boolean {
  const trimmed = rawUrl.trim();
  if (!trimmed) return false;
  for (let i = 0; i < trimmed.length; i += 1) {
    const code = trimmed.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return false;
  }
  try {
    const parsed = new URL(trimmed);
    return (
      (parsed.protocol === "http:" || parsed.protocol === "https:") &&
      parsed.hostname.length > 0
    );
  } catch {
    return false;
  }
}

/**
 * Collects unique public source citations from stored check evidence and reconciliation changes.
 */
export function extractCitations(
  checks: readonly StoredCheckState[],
  extraUrls: readonly string[] = [],
): CitationItem[] {
  const seen = new Set<string>();
  const citations: CitationItem[] = [];

  for (const check of checks) {
    for (const item of check.evidence) {
      const url = item.sourceUrl.trim();
      if (!url || !isSafeHttpUrl(url) || seen.has(url)) continue;
      seen.add(url);
      citations.push({
        index: citations.length + 1,
        title: item.title || extractDomain(url),
        url,
        domain: extractDomain(url),
        snippet: item.snippet,
      });
    }
  }

  for (const rawUrl of extraUrls) {
    const url = rawUrl.trim();
    if (!url || !isSafeHttpUrl(url) || seen.has(url)) continue;
    seen.add(url);
    citations.push({
      index: citations.length + 1,
      title: extractDomain(url),
      url,
      domain: extractDomain(url),
      snippet: "",
    });
  }

  return citations;
}

/**
 * Converts a coordinator result (`OfflineFirstTurnResult`) into a render-ready `ChatTurnView`.
 */
export function toChatTurnView(
  result: OfflineFirstTurnResult,
  options: { isAwaitingApproval?: boolean } = {},
): ChatTurnView {
  const { record, diffLines, warnings, ttftMs, decodeTokensPerSec } = result;
  const rec = record.reconciliation;
  const isReconciled = rec !== null;
  const premiseInvalidated =
    record.status === "reconciled_premise_flip" ||
    rec?.status === "rewritten_premise_changed" ||
    Boolean(rec?.changes.some((c) => c.outcome === "premise_invalidated"));

  const changeSummary =
    rec && rec.changes.length > 0
      ? rec.changes
          .map((c) => c.summary.trim())
          .filter(Boolean)
          .join(" ")
      : null;

  const extraUrls = rec ? rec.changes.flatMap((c) => c.source_urls) : [];
  const citations = extractCitations(record.checks, extraUrls);
  const answer = rec ? rec.updated_markdown : record.draft.draft_markdown;
  const hasAllowedPending = record.checks.some(
    (c) => c.allowedByPrivacyGate && c.status === "pending",
  );

  return {
    id: record.turnId,
    prompt: record.userPrompt,
    answer,
    streamingStage: null,
    isStreaming: false,
    errorMessage: null,
    warnings,
    citations,
    ttftMs,
    decodeTokensPerSec,
    draftLatencyMs: record.draftLatencyMs,
    reconcileLatencyMs: record.reconcileLatencyMs,
    offlineFirst: {
      status: record.status,
      answerGrounding: record.draft.answer_grounding,
      calibratedProbability: record.calibratedProbability,
      calibratorAction: record.calibratorAction,
      calibratorLatencyMs: record.calibratorLatencyMs,
      checks: record.checks,
      isReconciled,
      isLocalUnverified: record.status === "local_unverified",
      premiseInvalidated,
      changeSummary,
      originalDraftMarkdown: record.draft.draft_markdown,
      reconciledMarkdown: rec ? rec.updated_markdown : null,
      diffLines,
      isSyncing: false,
      createdAtMs: record.createdAtMs,
      isAwaitingApproval: Boolean(
        options.isAwaitingApproval && !isReconciled && hasAllowedPending,
      ),
      draftedOffline: record.draftedOffline ?? true,
    },
  };
}

/**
 * Computes the quiet single-line status pill label and semantic dot tone for a turn,
 * mirroring Material 3 Android H1.3 UX.
 */
export function resolveStatusPill(
  turn: ChatTurnView,
  isOnline: boolean,
  nowMs: number = Date.now(),
): StatusPillSpec {
  const offline = turn.offlineFirst;
  if (!offline) {
    if (turn.errorMessage && turn.errorMessage.trim().length > 0) {
      return { label: "Generation failed", tone: "danger" };
    }
    return { label: "Answered locally", tone: "verified" };
  }

  const allowedChecks = offline.checks.filter((c) => c.allowedByPrivacyGate);
  const hasAllowed = allowedChecks.length > 0;
  const allAllowedNoResults =
    hasAllowed && allowedChecks.every((c) => c.status === "no_results");
  const count = offline.checks.length;
  const noun = count === 1 ? "check" : "checks";
  const isStale = isStaleTtl24h(
    {
      createdAtMs: offline.createdAtMs,
      isReconciled: offline.isReconciled,
      checks: offline.checks,
    },
    nowMs,
  );

  if (offline.isSyncing) {
    return {
      label: offline.draftedOffline
        ? "Updating with live facts"
        : "Searching online",
      tone: "primary",
    };
  }
  if (offline.premiseInvalidated && offline.isReconciled) {
    return { label: "Rewritten · premise changed", tone: "danger" };
  }
  if (offline.isReconciled) {
    const src = turn.citations.length;
    const verb = offline.draftedOffline ? "Updated" : "Verified";
    if (src > 0) {
      return {
        label: `${verb} · ${src} ${src === 1 ? "source" : "sources"}`,
        tone: "verified",
      };
    }
    return { label: verb, tone: "verified" };
  }
  if (offline.isLocalUnverified) {
    const pct = Math.trunc(offline.calibratedProbability * 100.0);
    return { label: `Unverified locally · ${pct}% uncertain`, tone: "pending" };
  }
  if (count === 0) {
    return { label: "Answered locally", tone: "verified" };
  }
  if (!hasAllowed) {
    return { label: "Held locally · privacy guard", tone: "danger" };
  }
  if (isStale) {
    return { label: `Stale (>24h) · ${count} ${noun}`, tone: "pending" };
  }
  if (offline.isAwaitingApproval) {
    return { label: `Awaiting approval · ${count} ${noun}`, tone: "pending" };
  }
  if (allAllowedNoResults) {
    return { label: "No live results · tap details", tone: "pending" };
  }
  if (!isOnline) {
    return { label: `Waiting for connection · ${count} ${noun}`, tone: "pending" };
  }
  return { label: `Queued · ${count} ${noun}`, tone: "primary" };
}

/**
 * Formats a concise badge label for the Message Details header chip.
 */
export function resolveDetailsBadge(
  turn: ChatTurnView,
): { label: string; tone: StatusPillTone } {
  const offline = turn.offlineFirst;
  if (!offline) {
    if (turn.errorMessage && turn.errorMessage.trim().length > 0) {
      return { label: "Error", tone: "danger" };
    }
    return { label: "Local", tone: "verified" };
  }
  if (offline.premiseInvalidated && offline.isReconciled) {
    return { label: "Reconciled · Premise Changed", tone: "danger" };
  }
  if (offline.isReconciled) {
    return { label: "Reconciled · Slots Filled", tone: "verified" };
  }
  if (offline.isLocalUnverified) {
    return { label: "Local · Unverified", tone: "pending" };
  }
  if (offline.checks.length === 0) {
    return { label: "Local", tone: "verified" };
  }
  if (offline.checks.every((c) => !c.allowedByPrivacyGate)) {
    return { label: "Privacy · Local", tone: "danger" };
  }
  return { label: "Offline Draft · Needs Sync", tone: "pending" };
}

/**
 * Formats a human-readable inline claim badge label for main chat prose
 * without exposing internal check IDs like `c1` (IDs remain in the Inspector).
 */
export function formatHumanClaimBadge(
  checkId: string,
  checks: readonly StoredCheckState[],
): { label: string; state: ClaimChipState } {
  const resolved = resolveCheckChipState(checkId, checks);
  if (resolved.state === "blocked_privacy") {
    return { label: "Held privately", state: "blocked_privacy" };
  }
  if (resolved.state === "verified") {
    return { label: "Verified", state: "verified" };
  }
  const match = checks.find((c) => c.id === checkId);
  if (match?.status === "no_results") {
    return { label: "No live results", state: "pending" };
  }
  return { label: "Checking online", state: "pending" };
}

/**
 * Determines whether a superseded offline draft should auto-collapse behind
 * an expandable header once the live update card is appended underneath.
 */
export function isLongOfflineDraft(markdown: string): boolean {
  const trimmed = markdown.trim();
  if (trimmed.length > 260) return true;
  return trimmed.split("\n").length > 3;
}
