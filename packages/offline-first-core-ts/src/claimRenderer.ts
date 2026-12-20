/**
 * 3-state claim chip resolver and 24-hour TTL staleness helper mirroring
 * Kotlin `MarkdownText.kt` (`resolveCheckChipState`) and `RouterUiState.kt` (`isStaleTtl`).
 *
 * Strips raw `{{check:cN}}` placeholders into typed segments and human-readable
 * chip labels so UIs never render raw template syntax.
 */

export type ClaimChipState = "pending" | "verified" | "blocked_privacy";

export interface ClaimCheckStateLike {
  id: string;
  allowedByPrivacyGate?: boolean;
  status?: string;
  checkType?: string;
  check_type?: string;
}

export type ClaimChecksLookup =
  | ReadonlyMap<string, ClaimCheckStateLike>
  | Readonly<Record<string, ClaimCheckStateLike>>
  | readonly ClaimCheckStateLike[];

export interface ResolvedClaimChip {
  checkId: string;
  label: string;
  state: ClaimChipState;
}

export type ClaimSegment =
  | { type: "text"; text: string }
  | { type: "claim"; checkId: string; label: string; state: ClaimChipState };

export interface StaleTtlInput {
  createdAtMs: number;
  isReconciled: boolean;
  checks: readonly Pick<ClaimCheckStateLike, "checkType" | "check_type">[];
}

export const TTL_24H_MS = 24 * 60 * 60 * 1000;

const CHECK_PLACEHOLDER_RE = /\{\{check:([A-Za-z0-9_-]+)\}\}/g;

function buildLookupMap(
  checks?: ClaimChecksLookup | null,
): ReadonlyMap<string, ClaimCheckStateLike> {
  if (!checks) return new Map();
  if (checks instanceof Map) return checks;
  if (Array.isArray(checks)) {
    const map = new Map<string, ClaimCheckStateLike>();
    for (const item of checks) {
      map.set(item.id, item);
    }
    return map;
  }
  const map = new Map<string, ClaimCheckStateLike>();
  for (const [key, value] of Object.entries(checks)) {
    map.set(key, value);
  }
  return map;
}

/**
 * Resolves a single `checkId` into a 3-state claim chip (`pending`, `verified`,
 * or `blocked_privacy`) with a human-readable label:
 * - `Blocked by privacy · <id>` (`blocked_privacy`)
 * - `Verified · <id>` (`verified`)
 * - `No live results · <id>` (`pending`)
 * - `Pending check · <id>` (`pending`)
 */
export function resolveCheckChipState(
  checkId: string,
  checks?: ClaimChecksLookup | null,
): ResolvedClaimChip {
  const map = buildLookupMap(checks);
  const check = map.get(checkId);

  if (check && (check.allowedByPrivacyGate === false || check.status === "blocked_privacy")) {
    return {
      checkId,
      label: `Blocked by privacy · ${checkId}`,
      state: "blocked_privacy",
    };
  }
  if (check && (check.status === "synced" || check.status === "synced_override")) {
    return {
      checkId,
      label: `Verified · ${checkId}`,
      state: "verified",
    };
  }
  if (check && check.status === "no_results") {
    return {
      checkId,
      label: `No live results · ${checkId}`,
      state: "pending",
    };
  }
  return {
    checkId,
    label: `Pending check · ${checkId}`,
    state: "pending",
  };
}

/**
 * Splits markdown or prose containing `{{check:cN}}` placeholders into an ordered
 * array of plain-text and resolved 3-state claim chip segments.
 */
export function parseClaimSegments(
  text: string,
  checks?: ClaimChecksLookup | null,
): ClaimSegment[] {
  const map = buildLookupMap(checks);
  const segments: ClaimSegment[] = [];
  let cursor = 0;

  for (const match of text.matchAll(CHECK_PLACEHOLDER_RE)) {
    const matchIndex = match.index ?? 0;
    if (matchIndex > cursor) {
      segments.push({ type: "text", text: text.slice(cursor, matchIndex) });
    }
    const checkId = match[1];
    const resolved = resolveCheckChipState(checkId, map);
    segments.push({
      type: "claim",
      checkId: resolved.checkId,
      label: resolved.label,
      state: resolved.state,
    });
    cursor = matchIndex + match[0].length;
  }

  if (cursor < text.length) {
    segments.push({ type: "text", text: text.slice(cursor) });
  }
  return segments;
}

/**
 * Replaces every `{{check:cN}}` placeholder with `[<resolved label>]` for
 * plain-text display, clipboard copy, or accessibility strings.
 */
export function renderPlainTextWithClaimChips(
  text: string,
  checks?: ClaimChecksLookup | null,
): string {
  return parseClaimSegments(text, checks)
    .map((seg) => (seg.type === "text" ? seg.text : `[${seg.label}]`))
    .join("");
}

/**
 * Returns `true` when an unreconciled draft contains at least one time-sensitive
 * check (`live_fact` or `external_status`) and is at least 24 hours old.
 */
export function isStaleTtl24h(
  input: StaleTtlInput,
  nowMs: number = Date.now(),
): boolean {
  if (
    input.isReconciled ||
    !Number.isFinite(input.createdAtMs) ||
    !Number.isFinite(nowMs) ||
    input.createdAtMs <= 0
  ) {
    return false;
  }
  const hasTimeSensitiveCheck = input.checks.some((check) => {
    const checkType = check.checkType ?? check.check_type;
    return checkType === "live_fact" || checkType === "external_status";
  });
  return hasTimeSensitiveCheck && nowMs - input.createdAtMs >= TTL_24H_MS;
}
