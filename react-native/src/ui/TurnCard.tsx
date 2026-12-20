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
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
  type StyleProp,
  type TextStyle,
} from "react-native";
import * as Clipboard from "expo-clipboard";
import {
  isStaleTtl24h,
  parseClaimSegments,
  renderPlainTextWithClaimChips,
  resolveCheckChipState,
  type ClaimChipState,
} from "@hybrid-edge-ai/offline-first-core";
import type { StoredCheckState } from "../storage/OfflineDraftStore";
import { MessageDetailsModal } from "./MessageDetailsModal";
import { TOUCH_TARGETS, useAppTheme, type AppTheme } from "./theme";
import {
  resolveStatusPill,
  type ChatTurnView,
  type StatusPillTone,
} from "./types";

export interface TurnCardProps {
  turn: ChatTurnView;
  isOnline: boolean;
  isQueryRunning: boolean;
  onSyncOfflineTurn: (turnId: string, manualOverrides: Record<string, string>) => void;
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

interface InlineClaimTextProps {
  text: string;
  checks: readonly StoredCheckState[];
  theme: AppTheme;
  baseStyle: StyleProp<TextStyle>;
  onPressClaim: () => void;
}

function InlineClaimText({
  text,
  checks,
  theme,
  baseStyle,
  onPressClaim,
}: InlineClaimTextProps): React.JSX.Element {
  const segments = useMemo(() => parseClaimSegments(text, checks), [text, checks]);

  return (
    <Text selectable style={baseStyle}>
      {segments.map((seg, idx) => {
        if (seg.type === "claim") {
          const colors = resolveClaimColors(seg.state, theme);
          return (
            <Text
              key={`claim-${seg.checkId}-${idx}`}
              onPress={onPressClaim}
              accessibilityRole="button"
              style={[
                theme.typography.monoSmall,
                {
                  backgroundColor: colors.bg,
                  color: colors.fg,
                  fontWeight: "600",
                },
              ]}
            >
              {` [${seg.label}] `}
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
  onPressClaim: () => void;
  onCopyCode: (code: string) => void;
}

function AssistantProse({
  markdown,
  checks,
  theme,
  onPressClaim,
  onCopyCode,
}: AssistantProseProps): React.JSX.Element {
  const blocks = useMemo(() => parseMarkdownBlocks(markdown), [markdown]);

  return (
    <View style={styles.proseColumn}>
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
                <Pressable
                  onPress={() => onCopyCode(block.code)}
                  hitSlop={TOUCH_TARGETS.compactHitSlop}
                  accessibilityRole="button"
                  accessibilityLabel="Copy code"
                  style={styles.codeCopyButton}
                >
                  <Text
                    style={[
                      theme.typography.labelMedium,
                      { color: theme.colors.primary },
                    ]}
                  >
                    Copy
                  </Text>
                </Pressable>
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
                { color: theme.colors.textPrimary },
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
                    theme.typography.bodyLarge,
                    { color: theme.colors.textPrimary },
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
            onPressClaim={onPressClaim}
            baseStyle={[
              theme.typography.bodyLarge,
              { color: theme.colors.textPrimary },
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

  useEffect(() => {
    if (!copiedFeedback) return;
    const timer = setTimeout(() => setCopiedFeedback(false), 1_600);
    return () => clearTimeout(timer);
  }, [copiedFeedback]);

  const offlineMeta = turn.offlineFirst;
  const checks = offlineMeta?.checks ?? [];
  const isActiveWork = turn.isStreaming || Boolean(offlineMeta?.isSyncing);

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

        {/* Prominent warning banner when reconciled live fact invalidated the draft's core premise */}
        {offlineMeta &&
          offlineMeta.premiseInvalidated &&
          offlineMeta.isReconciled && (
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
              <Text
                style={[
                  theme.typography.labelLarge,
                  { color: theme.colors.dangerFg },
                ]}
              >
                Premise changed – draft rewritten
              </Text>
              {offlineMeta.changeSummary &&
                offlineMeta.changeSummary.trim().length > 0 && (
                  <Text
                    style={[
                      theme.typography.bodySmall,
                      { color: theme.colors.dangerFg },
                    ]}
                  >
                    {offlineMeta.changeSummary}
                  </Text>
                )}
              <View style={styles.bannerActions}>
                <Pressable
                  onPress={() => setInspectorOpen(true)}
                  accessibilityRole="button"
                  accessibilityLabel="View diff"
                  style={[
                    styles.bannerOutlineButton,
                    {
                      borderColor: theme.colors.dangerFg,
                      borderRadius: theme.radii.sm,
                    },
                  ]}
                >
                  <Text
                    style={[
                      theme.typography.labelMedium,
                      { color: theme.colors.dangerFg },
                    ]}
                  >
                    View diff
                  </Text>
                </Pressable>
                {turn.answer.trim().length > 0 && (
                  <Pressable
                    onPress={() =>
                      void handleCopyText(turn.answer, "Copied updated answer")
                    }
                    accessibilityRole="button"
                    accessibilityLabel="Copy updated answer"
                    style={[
                      styles.bannerSolidButton,
                      {
                        backgroundColor: theme.colors.dangerFg,
                        borderRadius: theme.radii.sm,
                      },
                    ]}
                  >
                    <Text
                      style={[
                        theme.typography.labelMedium,
                        { color: theme.colors.dangerBg },
                      ]}
                    >
                      Copy updated
                    </Text>
                  </Pressable>
                )}
              </View>
            </View>
          )}

        {/* Distinct grounding eyebrow and 24-hour TTL staleness badge */}
        {(isUnverifiedMemory || isStale) && (
          <View style={styles.chipWrap}>
            {isUnverifiedMemory && (
              <Pressable
                onPress={() => setInspectorOpen(true)}
                hitSlop={TOUCH_TARGETS.compactHitSlop}
                accessibilityRole="button"
                accessibilityLabel="Unverified memory, verify when online"
                style={[
                  styles.eyebrowChip,
                  {
                    backgroundColor: theme.colors.pendingBg,
                    borderRadius: theme.radii.pill,
                  },
                ]}
              >
                <Text
                  style={[
                    theme.typography.labelSmall,
                    { color: theme.colors.pendingFg },
                  ]}
                >
                  Unverified memory · verify when online
                </Text>
              </Pressable>
            )}
            {isStale && (
              <Pressable
                onPress={() => setInspectorOpen(true)}
                hitSlop={TOUCH_TARGETS.compactHitSlop}
                accessibilityRole="button"
                accessibilityLabel="Stale over 24 hours, refresh when online"
                style={[
                  styles.eyebrowChip,
                  {
                    backgroundColor: theme.colors.staleBg,
                    borderRadius: theme.radii.pill,
                  },
                ]}
              >
                <Text
                  style={[
                    theme.typography.labelSmall,
                    { color: theme.colors.staleFg, fontWeight: "600" },
                  ]}
                >
                  Stale (&gt;24h) · refresh when online
                </Text>
              </Pressable>
            )}
          </View>
        )}

        {/* Assistant prose with optional amber left accent bar for unverified memory */}
        {turn.answer.trim().length > 0 &&
          (isUnverifiedMemory ? (
            <View style={styles.unverifiedProseRow}>
              <View
                style={[
                  styles.unverifiedAccentBar,
                  { backgroundColor: theme.colors.unverifiedAccent },
                ]}
              />
              <View style={styles.flexOne}>
                <AssistantProse
                  markdown={turn.answer}
                  checks={checks}
                  theme={theme}
                  onPressClaim={() => setInspectorOpen(true)}
                  onCopyCode={(code) => void handleCopyCode(code)}
                />
              </View>
            </View>
          ) : (
            <AssistantProse
              markdown={turn.answer}
              checks={checks}
              theme={theme}
              onPressClaim={() => setInspectorOpen(true)}
              onCopyCode={(code) => void handleCopyCode(code)}
            />
          ))}

        {/* Interactive 3-state inline claim chips tapping into Message Details */}
        {offlineMeta && !turn.isStreaming && checks.length > 0 && (
          <View style={styles.chipWrap}>
            {checks.map((check) => {
              const resolved = resolveCheckChipState(check.id, checks);
              const chipColors = resolveClaimColors(resolved.state, theme);
              return (
                <Pressable
                  key={check.id}
                  onPress={() => setInspectorOpen(true)}
                  hitSlop={TOUCH_TARGETS.compactHitSlop}
                  accessibilityRole="button"
                  accessibilityLabel={`Inspect ${resolved.label}`}
                  style={[
                    styles.claimChip,
                    {
                      backgroundColor: chipColors.bg,
                      borderRadius: theme.radii.pill,
                    },
                  ]}
                >
                  <Text
                    numberOfLines={2}
                    style={[
                      theme.typography.labelSmall,
                      { color: chipColors.fg },
                    ]}
                  >
                    {resolved.label}
                  </Text>
                </Pressable>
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
                <Pressable
                  onPress={() => onApproveOfflineSync(turn.id)}
                  disabled={!isOnline || isQueryRunning}
                  accessibilityRole="button"
                  accessibilityLabel={isOnline ? "Approve and Sync" : "Connect to Sync"}
                  accessibilityState={{ disabled: !isOnline || isQueryRunning }}
                  style={[
                    styles.approvalPrimaryButton,
                    {
                      backgroundColor:
                        isOnline && !isQueryRunning
                          ? theme.colors.primary
                          : theme.colors.surfaceHighest,
                      borderRadius: theme.radii.sm,
                    },
                  ]}
                >
                  <Text
                    style={[
                      theme.typography.labelMedium,
                      {
                        color:
                          isOnline && !isQueryRunning
                            ? theme.colors.onPrimary
                            : theme.colors.textTertiary,
                      },
                    ]}
                  >
                    {isOnline ? "Approve & Sync" : "Connect to Sync"}
                  </Text>
                </Pressable>
                <Pressable
                  onPress={() => setInspectorOpen(true)}
                  accessibilityRole="button"
                  accessibilityLabel="Inspect checks"
                  style={[
                    styles.approvalOutlineButton,
                    {
                      borderColor: theme.colors.border,
                      borderRadius: theme.radii.sm,
                    },
                  ]}
                >
                  <Text
                    style={[
                      theme.typography.labelMedium,
                      { color: theme.colors.textPrimary },
                    ]}
                  >
                    Inspect
                  </Text>
                </Pressable>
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
            <Text
              style={[
                theme.typography.bodySmall,
                { color: theme.colors.dangerFg },
              ]}
            >
              {turn.errorMessage}
            </Text>
            {!turn.isStreaming && !isQueryRunning && (
              <View style={styles.bannerActions}>
                {needsModelSetup && (
                  <Pressable
                    onPress={onOpenModels}
                    accessibilityRole="button"
                    accessibilityLabel="Open Models"
                    style={[
                      styles.bannerSolidButton,
                      {
                        backgroundColor: theme.colors.dangerFg,
                        borderRadius: theme.radii.sm,
                      },
                    ]}
                  >
                    <Text
                      style={[
                        theme.typography.labelMedium,
                        { color: theme.colors.dangerBg },
                      ]}
                    >
                      Open Models
                    </Text>
                  </Pressable>
                )}
                <Pressable
                  onPress={() => {
                    if (offlineMeta && !offlineMeta.isReconciled) {
                      onRetrySync(turn.id);
                    } else {
                      onRegenerate(turn.id);
                    }
                  }}
                  accessibilityRole="button"
                  accessibilityLabel="Retry"
                  style={[
                    styles.bannerOutlineButton,
                    {
                      borderColor: theme.colors.dangerFg,
                      borderRadius: theme.radii.sm,
                    },
                  ]}
                >
                  <Text
                    style={[
                      theme.typography.labelMedium,
                      { color: theme.colors.dangerFg },
                    ]}
                  >
                    Retry
                  </Text>
                </Pressable>
              </View>
            )}
          </View>
        )}

        {/* Quiet single status pill + subtle Copy action */}
        {!turn.isStreaming && (
          <View style={styles.footerRow}>
            <Pressable
              onPress={() => setInspectorOpen(true)}
              hitSlop={TOUCH_TARGETS.compactHitSlop}
              accessibilityRole="button"
              accessibilityLabel={`Open details: ${statusPill.label}`}
              style={[
                styles.statusPill,
                {
                  backgroundColor: theme.colors.surfaceLow,
                  borderRadius: theme.radii.pill,
                },
              ]}
            >
              <View style={[styles.statusDot, { backgroundColor: dotColor }]} />
              <Text
                numberOfLines={2}
                style={[
                  theme.typography.labelSmall,
                  styles.statusPillLabel,
                  { color: theme.colors.textSecondary },
                ]}
              >
                {statusPill.label} ›
              </Text>
            </Pressable>

            {turn.answer.trim().length > 0 && (
              <Pressable
                onPress={() => void handleCopyText(turn.answer, "Copied")}
                hitSlop={TOUCH_TARGETS.compactHitSlop}
                accessibilityRole="button"
                accessibilityLabel="Copy answer"
                style={styles.copyButton}
              >
                <Text
                  style={[
                    theme.typography.labelMedium,
                    {
                      color: copiedFeedback
                        ? theme.colors.primary
                        : theme.colors.textSecondary,
                    },
                  ]}
                >
                  {copiedFeedback ? "Copied ✓" : "Copy"}
                </Text>
              </Pressable>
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
  bannerOutlineButton: {
    minHeight: TOUCH_TARGETS.minSize,
    justifyContent: "center",
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderWidth: 1,
  },
  bannerSolidButton: {
    minHeight: TOUCH_TARGETS.minSize,
    justifyContent: "center",
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  chipWrap: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  eyebrowChip: {
    minHeight: 36,
    justifyContent: "center",
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  claimChip: {
    minHeight: 36,
    justifyContent: "center",
    paddingHorizontal: 12,
    paddingVertical: 6,
    maxWidth: "100%",
  },
  unverifiedProseRow: {
    flexDirection: "row",
    gap: 10,
  },
  unverifiedAccentBar: {
    width: 3,
    borderRadius: 999,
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
    paddingRight: 6,
    minHeight: TOUCH_TARGETS.minSize,
  },
  codeCopyButton: {
    minHeight: TOUCH_TARGETS.minSize,
    minWidth: TOUCH_TARGETS.minSize,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 10,
  },
  codeBody: {
    padding: 14,
  },
  approvalCard: {
    width: "100%",
    padding: 14,
    gap: 10,
  },
  approvalPrimaryButton: {
    minHeight: TOUCH_TARGETS.minSize,
    justifyContent: "center",
    paddingHorizontal: 16,
    paddingVertical: 10,
  },
  approvalOutlineButton: {
    minHeight: TOUCH_TARGETS.minSize,
    justifyContent: "center",
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderWidth: 1,
  },
  footerRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 8,
  },
  statusPill: {
    flexDirection: "row",
    alignItems: "center",
    minHeight: TOUCH_TARGETS.minSize,
    paddingHorizontal: 14,
    paddingVertical: 8,
    gap: 8,
    flexShrink: 1,
  },
  statusDot: {
    width: 8,
    height: 8,
    borderRadius: 999,
  },
  statusPillLabel: {
    flexShrink: 1,
  },
  copyButton: {
    minHeight: TOUCH_TARGETS.minSize,
    minWidth: TOUCH_TARGETS.minSize,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
});
