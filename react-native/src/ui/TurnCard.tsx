/**
 * Calm, borderless assistant turn card and soft right-aligned user bubble mirroring
 * Material 3 Android H1.3 UX on iOS and Android.
 *
 * Uses `parseClaimSegments` and `resolveCheckChipState` from
 * `@hybrid-edge-ai/offline-first-core` so raw `{{check:cN}}` placeholders never appear.
 */
import React, { useEffect, useMemo, useState } from "react";
import {
  ActivityIndicator,
  ScrollView,
  StyleSheet,
  Text,
  View,
  type StyleProp,
  type TextStyle,
} from "react-native";
import * as Clipboard from "expo-clipboard";
import {
  extractPlaceholderIds,
  isStaleTtl24h,
  parseClaimSegments,
  renderPlainTextWithClaimChips,
  type ClaimChipState,
} from "@hybrid-edge-ai/offline-first-core";
import type { StoredCheckState } from "../storage/OfflineDraftStore";
import { MessageDetailsModal } from "./MessageDetailsModal";
import { AppButton, AppChip, AppText, type AppChipTone } from "./primitives";
import { TOUCH_TARGETS, useAppTheme, type AppTheme } from "./theme";
import {
  cleanSupersededOfflineDraft,
  formatHumanClaimBadge,
  isLongOfflineDraft,
  resolveStatusPill,
  stripRedundantEditorialPrefix,
  type ChatTurnView,
  type StatusPillTone,
} from "./types";

export interface TurnCardProps {
  turn: ChatTurnView;
  isOnline: boolean;
  isQueryRunning: boolean;
  onSyncOfflineTurn: (
    turnId: string,
    manualOverrides: Record<string, string>,
    editedQueries?: Record<string, string>,
  ) => void;
  onApproveOfflineSync: (turnId: string) => void;
  onRetrySync: (turnId: string) => void;
  onOpenModels: () => void;
  onRegenerate: (turnId: string) => void;
  onDelete: (turnId: string) => void;
  onShowFeedback: (message: string) => void;
}

type MarkdownBlock =
  | { kind: "heading"; level: number; text: string }
  | { kind: "paragraph"; text: string }
  | { kind: "bullet"; marker: string; text: string }
  | { kind: "quote"; text: string }
  | { kind: "code"; language: string; code: string };

const HEADING_RE = /^(#{1,3})\s+(.*)$/;
const ORDERED_LIST_RE = /^(\d+\.)\s+(.*)$/;
const INLINE_STYLE_RE = /`([^`]+)`|\*\*([^*]+)\*\*|\*([^*]+)\*/g;

function parseMarkdownBlocks(raw: string): MarkdownBlock[] {
  const lines = raw.replace(/\r\n/g, "\n").split("\n");
  const out: MarkdownBlock[] = [];
  const paragraphBuf: string[] = [];
  let inCode = false;
  let codeLang = "";
  const codeBuf: string[] = [];

  const flushParagraph = (): void => {
    if (paragraphBuf.length > 0) {
      out.push({ kind: "paragraph", text: paragraphBuf.join("\n") });
      paragraphBuf.length = 0;
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith("```")) {
      if (inCode) {
        out.push({ kind: "code", language: codeLang, code: codeBuf.join("\n") });
        codeBuf.length = 0;
        codeLang = "";
        inCode = false;
      } else {
        flushParagraph();
        inCode = true;
        codeLang = trimmed.slice(3).trim();
      }
      continue;
    }

    if (inCode) {
      codeBuf.push(line);
      continue;
    }

    if (trimmed.length === 0) {
      flushParagraph();
      continue;
    }

    const headingMatch = HEADING_RE.exec(trimmed);
    if (headingMatch) {
      flushParagraph();
      out.push({
        kind: "heading",
        level: headingMatch[1].length,
        text: headingMatch[2],
      });
      continue;
    }

    if (
      trimmed.startsWith("- ") ||
      trimmed.startsWith("* ") ||
      trimmed.startsWith("• ")
    ) {
      flushParagraph();
      out.push({ kind: "bullet", marker: "•", text: trimmed.slice(2).trim() });
      continue;
    }

    const orderedMatch = ORDERED_LIST_RE.exec(trimmed);
    if (orderedMatch) {
      flushParagraph();
      out.push({
        kind: "bullet",
        marker: orderedMatch[1],
        text: orderedMatch[2],
      });
      continue;
    }

    if (trimmed.startsWith("> ")) {
      flushParagraph();
      out.push({ kind: "quote", text: trimmed.slice(2).trim() });
      continue;
    }

    paragraphBuf.push(line);
  }

  if (inCode && codeBuf.length > 0) {
    out.push({ kind: "code", language: codeLang, code: codeBuf.join("\n") });
  }
  flushParagraph();
  return out;
}

function resolveClaimChipTone(state: ClaimChipState): AppChipTone {
  switch (state) {
    case "verified":
      return "verified";
    case "blocked_privacy":
      return "danger";
    case "pending":
    default:
      return "pending";
  }
}

function resolveClaimColors(
  state: ClaimChipState,
  theme: AppTheme,
): { bg: string; fg: string } {
  switch (state) {
    case "verified":
      return { bg: theme.colors.verifiedBg, fg: theme.colors.verifiedFg };
    case "blocked_privacy":
      return { bg: theme.colors.dangerBg, fg: theme.colors.dangerFg };
    case "pending":
    default:
      return { bg: theme.colors.pendingBg, fg: theme.colors.pendingFg };
  }
}

function resolveDotColor(tone: StatusPillTone, theme: AppTheme): string {
  switch (tone) {
    case "verified":
      return theme.colors.verifiedDot;
    case "pending":
      return theme.colors.pendingDot;
    case "danger":
      return theme.colors.dangerDot;
    case "primary":
      return theme.colors.primary;
  }
}

function renderFormattedTextRuns(
  plainText: string,
  theme: AppTheme,
  keyPrefix: string,
): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  let cursor = 0;
  let idx = 0;

  for (const match of plainText.matchAll(INLINE_STYLE_RE)) {
    const start = match.index ?? 0;
    if (start > cursor) {
      nodes.push(plainText.slice(cursor, start));
    }
    const codeText = match[1];
    const boldText = match[2];
    const italicText = match[3];
    if (codeText !== undefined) {
      nodes.push(
        <Text
          key={`${keyPrefix}-code-${idx}`}
          style={{
            backgroundColor: theme.colors.surfaceHighest,
            color: theme.colors.textPrimary,
            fontFamily: theme.typography.monoSmall.fontFamily,
          }}
        >
          {` ${codeText} `}
        </Text>,
      );
    } else if (boldText !== undefined) {
      nodes.push(
        <Text key={`${keyPrefix}-bold-${idx}`} style={{ fontWeight: "600" }}>
          {boldText}
        </Text>,
      );
    } else if (italicText !== undefined) {
      nodes.push(
        <Text key={`${keyPrefix}-em-${idx}`} style={{ fontStyle: "italic" }}>
          {italicText}
        </Text>,
      );
    }
    cursor = start + match[0].length;
    idx += 1;
  }

  if (cursor < plainText.length) {
    nodes.push(plainText.slice(cursor));
  }
  return nodes;
}

interface InlineKicker {
  label: string;
  color: string;
}

interface InlineClaimTextProps {
  text: string;
  checks: readonly StoredCheckState[];
  theme: AppTheme;
  baseStyle: StyleProp<TextStyle>;
  leadingKicker?: InlineKicker;
  onPressClaim: () => void;
}

function InlineClaimText({
  text,
  checks,
  theme,
  baseStyle,
  leadingKicker,
  onPressClaim,
}: InlineClaimTextProps): React.JSX.Element {
  const segments = useMemo(() => parseClaimSegments(text, checks), [text, checks]);

  return (
    <Text selectable style={baseStyle}>
      {leadingKicker ? (
        <Text style={{ color: leadingKicker.color, fontWeight: "600" }}>
          {`${leadingKicker.label} `}
        </Text>
      ) : null}
      {segments.map((seg, idx) => {
        if (seg.type === "claim") {
          const badge = formatHumanClaimBadge(seg.checkId, checks);
          const colors = resolveClaimColors(badge.state, theme);
          return (
            <Text
              key={`claim-${seg.checkId}-${idx}`}
              onPress={onPressClaim}
              accessibilityRole="button"
              style={[
                theme.typography.labelSmall,
                {
                  backgroundColor: colors.bg,
                  color: colors.fg,
                  fontWeight: "600",
                },
              ]}
            >
              {` ${badge.label} `}
            </Text>
          );
        }
        return (
          <React.Fragment key={`txt-${idx}`}>
            {renderFormattedTextRuns(seg.text, theme, `seg-${idx}`)}
          </React.Fragment>
        );
      })}
    </Text>
  );
}

interface AssistantProseProps {
  markdown: string;
  checks: readonly StoredCheckState[];
  theme: AppTheme;
  muted?: boolean;
  leadingKicker?: InlineKicker;
  onPressClaim: () => void;
  onCopyCode: (code: string) => void;
}

function AssistantProse({
  markdown,
  checks,
  theme,
  muted = false,
  leadingKicker,
  onPressClaim,
  onCopyCode,
}: AssistantProseProps): React.JSX.Element {
  const blocks = useMemo(() => parseMarkdownBlocks(markdown), [markdown]);
  const primaryTextColor = muted
    ? theme.colors.textSecondary
    : theme.colors.textPrimary;
  const bodyVariant = theme.typography.bodyLarge;
  const inlineKickerOnFirstParagraph = Boolean(
    leadingKicker && blocks.length > 0 && blocks[0].kind === "paragraph",
  );

  return (
    <View style={styles.proseColumn}>
      {leadingKicker && !inlineKickerOnFirstParagraph && (
        <AppText variant="labelLarge" color={leadingKicker.color}>
          {leadingKicker.label}
        </AppText>
      )}
      {blocks.map((block, idx) => {
        if (block.kind === "code") {
          return (
            <View
              key={`blk-${idx}`}
              style={[
                styles.codeCard,
                {
                  backgroundColor: theme.colors.surfaceHighest,
                  borderRadius: theme.radii.md,
                },
              ]}
            >
              <View
                style={[
                  styles.codeHeader,
                  { backgroundColor: theme.colors.surfaceHigh },
                ]}
              >
                <Text
                  style={[
                    theme.typography.monoSmall,
                    { color: theme.colors.textSecondary },
                  ]}
                >
                  {block.language || "code"}
                </Text>
                <AppButton
                  label="Copy"
                  onPress={() => onCopyCode(block.code)}
                  variant="ghost"
                  accessibilityLabel="Copy code"
                  textColor={theme.colors.primary}
                />
              </View>
              <ScrollView horizontal showsHorizontalScrollIndicator={false}>
                <Text
                  selectable
                  style={[
                    theme.typography.monoSmall,
                    styles.codeBody,
                    { color: theme.colors.textPrimary },
                  ]}
                >
                  {block.code}
                </Text>
              </ScrollView>
            </View>
          );
        }

        if (block.kind === "heading") {
          const headingStyle =
            block.level === 1
              ? theme.typography.titleMedium
              : block.level === 2
                ? theme.typography.titleSmall
                : theme.typography.labelLarge;
          return (
            <InlineClaimText
              key={`blk-${idx}`}
              text={block.text}
              checks={checks}
              theme={theme}
              onPressClaim={onPressClaim}
              baseStyle={[
                headingStyle,
                styles.headingText,
                { color: primaryTextColor },
              ]}
            />
          );
        }

        if (block.kind === "bullet") {
          return (
            <View key={`blk-${idx}`} style={styles.bulletRow}>
              <Text
                style={[
                  theme.typography.bodyLarge,
                  { color: theme.colors.primary, fontWeight: "600" },
                ]}
              >
                {block.marker}
              </Text>
              <View style={styles.flexOne}>
                <InlineClaimText
                  text={block.text}
                  checks={checks}
                  theme={theme}
                  onPressClaim={onPressClaim}
                  baseStyle={[
                    bodyVariant,
                    { color: primaryTextColor },
                  ]}
                />
              </View>
            </View>
          );
        }

        if (block.kind === "quote") {
          return (
            <View key={`blk-${idx}`} style={styles.quoteRow}>
              <View
                style={[
                  styles.quoteBar,
                  { backgroundColor: theme.colors.primary },
                ]}
              />
              <View style={styles.flexOne}>
                <InlineClaimText
                  text={block.text}
                  checks={checks}
                  theme={theme}
                  onPressClaim={onPressClaim}
                  baseStyle={[
                    theme.typography.bodyMedium,
                    {
                      color: theme.colors.textSecondary,
                      fontStyle: "italic",
                    },
                  ]}
                />
              </View>
            </View>
          );
        }

        return (
          <InlineClaimText
            key={`blk-${idx}`}
            text={block.text}
            checks={checks}
            theme={theme}
            leadingKicker={
              idx === 0 && inlineKickerOnFirstParagraph ? leadingKicker : undefined
            }
            onPressClaim={onPressClaim}
            baseStyle={[
              bodyVariant,
              { color: primaryTextColor },
            ]}
          />
        );
      })}
    </View>
  );
}

export function TurnCard({
  turn,
  isOnline,
  isQueryRunning,
  onSyncOfflineTurn,
  onApproveOfflineSync,
  onRetrySync,
  onOpenModels,
  onRegenerate,
  onDelete,
  onShowFeedback,
}: TurnCardProps): React.JSX.Element {
  const theme = useAppTheme();
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [copiedFeedback, setCopiedFeedback] = useState(false);
  const [showFullOfflineDraft, setShowFullOfflineDraft] = useState(false);

  useEffect(() => {
    if (!copiedFeedback) return;
    const timer = setTimeout(() => setCopiedFeedback(false), 1_600);
    return () => clearTimeout(timer);
  }, [copiedFeedback]);

  const offlineMeta = turn.offlineFirst;
  const checks = offlineMeta?.checks ?? [];
  const isActiveWork = turn.isStreaming || Boolean(offlineMeta?.isSyncing);

  // Append-only timeline for offline-drafted turns: preserve the original offline
  // draft verbatim once live reconciliation starts or completes, and render the live
  // result below it. For online-direct turns (`draftedOffline === false`), stream and
  // display only the live verified answer without flashing a stale offline draft.
  const isOnlineDirectTurn = Boolean(offlineMeta && !offlineMeta.draftedOffline);
  const reconciledMarkdown = offlineMeta?.reconciledMarkdown?.trim()
    ? offlineMeta.reconciledMarkdown
    : offlineMeta?.isReconciled
      ? turn.answer
      : null;
  const hideSupersededDraftForOnlineDirect = Boolean(
    isOnlineDirectTurn &&
      (offlineMeta?.isSyncing ||
        offlineMeta?.isReconciled ||
        reconciledMarkdown !== null),
  );
  const hasAppendedLiveUpdate = Boolean(
    offlineMeta &&
      !isOnlineDirectTurn &&
      reconciledMarkdown !== null &&
      offlineMeta.originalDraftMarkdown.trim().length > 0 &&
      reconciledMarkdown.trim() !== offlineMeta.originalDraftMarkdown.trim(),
  );
  const rawDraftMarkdownForTop = hideSupersededDraftForOnlineDirect
    ? (reconciledMarkdown ?? "")
    : offlineMeta
      ? offlineMeta.originalDraftMarkdown
      : turn.answer;
  const draftMarkdownForTop = hasAppendedLiveUpdate
    ? cleanSupersededOfflineDraft(rawDraftMarkdownForTop, checks)
    : rawDraftMarkdownForTop;
  const editorialFollowUpBody = useMemo(
    () =>
      reconciledMarkdown ? stripRedundantEditorialPrefix(reconciledMarkdown) : null,
    [reconciledMarkdown],
  );
  const collapseLongOriginal = Boolean(
    hasAppendedLiveUpdate &&
      isLongOfflineDraft(draftMarkdownForTop) &&
      !showFullOfflineDraft,
  );
  const latestAnswerForCopy = reconciledMarkdown ?? turn.answer;

  // Avoid duplicating chips already rendered inline inside the visible markdown.
  const extraNonInlineChecks = useMemo(() => {
    if (!offlineMeta || turn.isStreaming || checks.length === 0) return [];
    const visibleMarkdown = hasAppendedLiveUpdate
      ? `${draftMarkdownForTop}\n${reconciledMarkdown ?? ""}`
      : draftMarkdownForTop;
    const inlineIds = new Set(extractPlaceholderIds(visibleMarkdown));
    return checks.filter((c) => {
      if (
        (hasAppendedLiveUpdate || hideSupersededDraftForOnlineDirect) &&
        c.status !== "blocked_privacy"
      ) {
        // Reconciled status pill or update card header already displays Verified + source count
        return false;
      }
      return !inlineIds.has(c.id);
    });
  }, [
    offlineMeta,
    turn.isStreaming,
    checks,
    hasAppendedLiveUpdate,
    hideSupersededDraftForOnlineDirect,
    draftMarkdownForTop,
    reconciledMarkdown,
  ]);

  const isUnverifiedMemory = Boolean(
    offlineMeta &&
      !turn.isStreaming &&
      !offlineMeta.isReconciled &&
      (offlineMeta.isLocalUnverified ||
        offlineMeta.answerGrounding === "unverified_memory"),
  );

  const isStale = Boolean(
    offlineMeta &&
      !turn.isStreaming &&
      isStaleTtl24h({
        createdAtMs: offlineMeta.createdAtMs,
        isReconciled: offlineMeta.isReconciled,
        checks: offlineMeta.checks,
      }),
  );

  const allowedPendingChecks = useMemo(
    () =>
      checks.filter(
        (c) => c.allowedByPrivacyGate && c.status === "pending",
      ),
    [checks],
  );

  const statusPill = useMemo(
    () => resolveStatusPill(turn, isOnline),
    [turn, isOnline],
  );
  const dotColor = resolveDotColor(statusPill.tone, theme);

  const handleCopyText = async (
    rawMarkdown: string,
    feedbackLabel: string,
  ): Promise<void> => {
    const cleanText = renderPlainTextWithClaimChips(rawMarkdown, checks);
    await Clipboard.setStringAsync(cleanText);
    setCopiedFeedback(true);
    onShowFeedback(feedbackLabel);
  };

  const handleCopyCode = async (code: string): Promise<void> => {
    await Clipboard.setStringAsync(code);
    onShowFeedback("Code copied");
  };

  const needsModelSetup = Boolean(
    turn.errorMessage &&
      /no local model|settings|llama-server|load an on-device/i.test(
        turn.errorMessage,
      ),
  );

  return (
    <View style={styles.turnContainer}>
      {/* Right-aligned soft user bubble */}
      <View style={styles.userRow}>
        <View
          style={[
            styles.userBubble,
            { backgroundColor: theme.colors.surfaceHigh },
          ]}
        >
          <Text
            selectable
            style={[
              theme.typography.bodyLarge,
              { color: theme.colors.textPrimary },
            ]}
          >
            {turn.prompt}
          </Text>
        </View>
      </View>

      {/* Borderless assistant prose directly on canvas */}
      <View style={styles.assistantColumn}>
        {isActiveWork && (
          <View style={styles.progressRow}>
            <ActivityIndicator size="small" color={theme.colors.primary} />
            <Text
              style={[
                theme.typography.labelSmall,
                { color: theme.colors.textSecondary },
              ]}
            >
              {turn.streamingStage?.trim() ||
                (offlineMeta?.isSyncing
                  ? "Updating with live facts..."
                  : "Thinking...")}
            </Text>
          </View>
        )}

        {/* Distinct grounding eyebrow and 24-hour TTL staleness badge */}
        {(isUnverifiedMemory || isStale) && (
          <View style={styles.chipWrap}>
            {isUnverifiedMemory && (
              <AppChip
                label="Unverified memory · verify when online"
                onPress={() => setInspectorOpen(true)}
                tone="pending"
                size="compact"
                accessibilityLabel="Unverified memory, verify when online"
              />
            )}
            {isStale && (
              <AppChip
                label="Stale (>24h) · refresh when online"
                onPress={() => setInspectorOpen(true)}
                tone="stale"
                size="compact"
                labelWeight="600"
                accessibilityLabel="Stale over 24 hours, refresh when online"
              />
            )}
          </View>
        )}

        {/* Original offline draft (preserved verbatim – never silently overwritten) */}
        {draftMarkdownForTop.trim().length > 0 &&
          (hasAppendedLiveUpdate ? (
            <View style={styles.supersededDraftBox}>
              {isLongOfflineDraft(draftMarkdownForTop) && (
                <View style={styles.supersededHeaderRow}>
                  <AppButton
                    label={showFullOfflineDraft ? "Hide original draft" : "Show original draft"}
                    onPress={() => setShowFullOfflineDraft((v) => !v)}
                    variant="ghost"
                    accessibilityLabel={
                      showFullOfflineDraft
                        ? "Hide original offline draft"
                        : "Show original offline draft"
                    }
                    textColor={theme.colors.textSecondary}
                  />
                </View>
              )}
              {!collapseLongOriginal && (
                <AssistantProse
                  markdown={draftMarkdownForTop}
                  checks={checks}
                  theme={theme}
                  muted
                  onPressClaim={() => setInspectorOpen(true)}
                  onCopyCode={(code) => void handleCopyCode(code)}
                />
              )}
            </View>
          ) : isUnverifiedMemory ? (
            <View style={styles.unverifiedProseRow}>
              <View
                style={[
                  styles.unverifiedAccentBar,
                  { backgroundColor: theme.colors.unverifiedAccent },
                ]}
              />
              <View style={styles.flexOne}>
                <AssistantProse
                  markdown={draftMarkdownForTop}
                  checks={checks}
                  theme={theme}
                  onPressClaim={() => setInspectorOpen(true)}
                  onCopyCode={(code) => void handleCopyCode(code)}
                />
              </View>
            </View>
          ) : (
            <AssistantProse
              markdown={draftMarkdownForTop}
              checks={checks}
              theme={theme}
              onPressClaim={() => setInspectorOpen(true)}
              onCopyCode={(code) => void handleCopyCode(code)}
            />
          ))}

        {/* Editorial appended follow-up paragraph (borderless for routine updates; thin red left rule for premise corrections) */}
        {hasAppendedLiveUpdate && editorialFollowUpBody && offlineMeta && (
          offlineMeta.premiseInvalidated ? (
            <View
              accessibilityLiveRegion="polite"
              style={styles.correctionProseRow}
            >
              <View
                style={[
                  styles.correctionAccentBar,
                  { backgroundColor: theme.colors.dangerDot },
                ]}
              />
              <View style={styles.correctionContent}>
                <AssistantProse
                  markdown={editorialFollowUpBody}
                  checks={checks}
                  theme={theme}
                  leadingKicker={{
                    label: offlineMeta.isSyncing ? "Checking online:" : "Correction:",
                    color: offlineMeta.isSyncing
                      ? theme.colors.primary
                      : theme.colors.dangerDot,
                  }}
                  onPressClaim={() => setInspectorOpen(true)}
                  onCopyCode={(code) => void handleCopyCode(code)}
                />
                {offlineMeta.isReconciled && (
                  <View style={styles.bannerActions}>
                    <AppButton
                      label="View changes"
                      onPress={() => setInspectorOpen(true)}
                      variant="dangerOutline"
                    />
                    <AppButton
                      label="Copy updated"
                      onPress={() =>
                        void handleCopyText(
                          editorialFollowUpBody,
                          "Copied updated answer",
                        )
                      }
                      variant="dangerSolid"
                      accessibilityLabel="Copy updated answer"
                    />
                  </View>
                )}
              </View>
            </View>
          ) : (
            <View accessibilityLiveRegion="polite" style={styles.followUpParagraph}>
              <AssistantProse
                markdown={editorialFollowUpBody}
                checks={checks}
                theme={theme}
                leadingKicker={{
                  label: offlineMeta.isSyncing ? "Checking online:" : "Checked online:",
                  color: offlineMeta.isSyncing
                    ? theme.colors.primary
                    : theme.colors.verifiedFg,
                }}
                onPressClaim={() => setInspectorOpen(true)}
                onCopyCode={(code) => void handleCopyCode(code)}
              />
            </View>
          )
        )}

        {/* Show chips ONLY for checks not already rendered inline (no duplicate chips) */}
        {extraNonInlineChecks.length > 0 && (
          <View style={styles.chipWrap}>
            {extraNonInlineChecks.map((check) => {
              const badge = formatHumanClaimBadge(check.id, checks);
              return (
                <AppChip
                  key={check.id}
                  label={badge.label}
                  onPress={() => setInspectorOpen(true)}
                  tone={resolveClaimChipTone(badge.state)}
                  size="compact"
                  accessibilityLabel={`Inspect ${badge.label}`}
                />
              );
            })}
          </View>
        )}

        {/* Opt-in review-before-send inline approval bar */}
        {offlineMeta &&
          !turn.isStreaming &&
          !offlineMeta.isReconciled &&
          !offlineMeta.isSyncing &&
          offlineMeta.isAwaitingApproval &&
          allowedPendingChecks.length > 0 && (
            <View
              style={[
                styles.approvalCard,
                {
                  backgroundColor: theme.colors.surfaceHigh,
                  borderRadius: theme.radii.md,
                },
              ]}
            >
              <Text
                style={[
                  theme.typography.labelLarge,
                  { color: theme.colors.textPrimary },
                ]}
              >
                Review {allowedPendingChecks.length} blinded{" "}
                {allowedPendingChecks.length === 1 ? "check" : "checks"} before
                sending
              </Text>
              {allowedPendingChecks.map((check) => (
                <Text
                  key={check.id}
                  style={[
                    theme.typography.monoSmall,
                    { color: theme.colors.textSecondary },
                  ]}
                >
                  • {check.id}: &ldquo;{check.query}&rdquo;
                </Text>
              ))}
              <View style={styles.bannerActions}>
                <AppButton
                  label={isOnline ? "Approve & Sync" : "Connect to Sync"}
                  onPress={() => onApproveOfflineSync(turn.id)}
                  disabled={!isOnline || isQueryRunning}
                  variant="primary"
                  accessibilityLabel={isOnline ? "Approve and Sync" : "Connect to Sync"}
                />
                <AppButton
                  label="Inspect"
                  onPress={() => setInspectorOpen(true)}
                  variant="outline"
                  accessibilityLabel="Inspect checks"
                />
              </View>
            </View>
          )}

        {/* Inline error recovery card */}
        {turn.errorMessage && turn.errorMessage.trim().length > 0 && (
          <View
            accessibilityRole="alert"
            accessibilityLiveRegion="polite"
            style={[
              styles.bannerCard,
              {
                backgroundColor: theme.colors.dangerBg,
                borderColor: theme.colors.dangerBorder,
                borderRadius: theme.radii.md,
              },
            ]}
          >
            <AppText variant="bodySmall" color={theme.colors.dangerFg}>
              {turn.errorMessage}
            </AppText>
            {!turn.isStreaming && !isQueryRunning && (
              <View style={styles.bannerActions}>
                {needsModelSetup && (
                  <AppButton
                    label="Open Models"
                    onPress={onOpenModels}
                    variant="dangerSolid"
                  />
                )}
                <AppButton
                  label="Retry"
                  onPress={() => {
                    if (offlineMeta && !offlineMeta.isReconciled) {
                      onRetrySync(turn.id);
                    } else {
                      onRegenerate(turn.id);
                    }
                  }}
                  variant="dangerOutline"
                />
              </View>
            )}
          </View>
        )}

        {/* Quiet single status pill + subtle Copy action */}
        {!turn.isStreaming && (
          <View style={styles.footerRow}>
            <AppChip
              label={`${statusPill.label} ›`}
              onPress={() => setInspectorOpen(true)}
              tone="neutral"
              size="standard"
              leadingDotColor={dotColor}
              labelVariant="labelSmall"
              labelColor={theme.colors.textSecondary}
              accessibilityLabel={`Open details: ${statusPill.label}`}
              style={styles.statusPillFlex}
            />

            {latestAnswerForCopy.trim().length > 0 && (
              <AppButton
                label={copiedFeedback ? "Copied ✓" : "Copy"}
                onPress={() =>
                  void handleCopyText(latestAnswerForCopy, "Copied")
                }
                variant="ghost"
                accessibilityLabel="Copy answer"
                textColor={
                  copiedFeedback
                    ? theme.colors.primary
                    : theme.colors.textSecondary
                }
              />
            )}
          </View>
        )}
      </View>

      <MessageDetailsModal
        visible={inspectorOpen}
        turn={turn}
        isOnline={isOnline}
        isQueryRunning={isQueryRunning}
        onClose={() => setInspectorOpen(false)}
        onSyncOfflineTurn={onSyncOfflineTurn}
        onRetrySync={onRetrySync}
        onRegenerate={onRegenerate}
        onDelete={onDelete}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  turnContainer: {
    width: "100%",
    gap: 12,
  },
  userRow: {
    width: "100%",
    alignItems: "flex-end",
  },
  userBubble: {
    maxWidth: "84%",
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
    borderBottomLeftRadius: 20,
    borderBottomRightRadius: 6,
    paddingHorizontal: 15,
    paddingVertical: 10,
  },
  assistantColumn: {
    width: "100%",
    paddingHorizontal: 4,
    gap: 10,
  },
  progressRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  bannerCard: {
    width: "100%",
    padding: 14,
    borderWidth: StyleSheet.hairlineWidth,
    gap: 10,
  },
  bannerActions: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
    marginTop: 2,
  },
  chipWrap: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  unverifiedProseRow: {
    flexDirection: "row",
    gap: 10,
  },
  unverifiedAccentBar: {
    width: 3,
    borderRadius: 999,
  },
  supersededDraftBox: {
    gap: 4,
  },
  supersededHeaderRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "flex-start",
    gap: 8,
  },
  followUpParagraph: {
    width: "100%",
    marginTop: 2,
  },
  correctionProseRow: {
    flexDirection: "row",
    gap: 10,
    marginTop: 2,
  },
  correctionAccentBar: {
    width: 3,
    borderRadius: 999,
  },
  correctionContent: {
    flex: 1,
    gap: 8,
  },
  flexOne: {
    flex: 1,
  },
  proseColumn: {
    gap: 8,
  },
  headingText: {
    marginTop: 4,
  },
  bulletRow: {
    flexDirection: "row",
    alignItems: "flex-start",
    paddingLeft: 4,
    gap: 8,
  },
  quoteRow: {
    flexDirection: "row",
    gap: 10,
    paddingVertical: 2,
  },
  quoteBar: {
    width: 3,
    borderRadius: 999,
    opacity: 0.65,
  },
  codeCard: {
    overflow: "hidden",
    marginVertical: 2,
  },
  codeHeader: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingLeft: 14,
    paddingRight: 4,
    minHeight: TOUCH_TARGETS.minSize,
  },
  codeBody: {
    padding: 14,
  },
  approvalCard: {
    width: "100%",
    padding: 14,
    gap: 10,
  },
  footerRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 8,
  },
  statusPillFlex: {
    flexShrink: 1,
  },
});
