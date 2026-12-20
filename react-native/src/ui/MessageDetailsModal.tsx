/**
 * Progressive-disclosure Message Details bottom sheet showing calibrated uncertainty,
 * fail-closed Privacy Firewall allowed/blocked checks and evidence snippets, before/after
 * line diff, clickable source chips, "Test Premise Flip" override input, and turn actions.
 */
import React, { useEffect, useState } from "react";
import {
  KeyboardAvoidingView,
  Linking,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { TOUCH_TARGETS, useAppTheme, type AppTheme } from "./theme";
import {
  isSafeHttpUrl,
  resolveDetailsBadge,
  type ChatTurnView,
  type StatusPillTone,
} from "./types";

export interface MessageDetailsModalProps {
  visible: boolean;
  turn: ChatTurnView;
  isOnline: boolean;
  isQueryRunning: boolean;
  onClose: () => void;
  onSyncOfflineTurn: (turnId: string, manualOverrides: Record<string, string>) => void;
  onRetrySync: (turnId: string) => void;
  onRegenerate: (turnId: string) => void;
  onDelete: (turnId: string) => void;
}

function resolveBadgeColors(
  tone: StatusPillTone,
  theme: AppTheme,
): { bg: string; fg: string } {
  switch (tone) {
    case "verified":
      return { bg: theme.colors.verifiedBg, fg: theme.colors.verifiedFg };
    case "pending":
      return { bg: theme.colors.pendingBg, fg: theme.colors.pendingFg };
    case "danger":
      return { bg: theme.colors.dangerBg, fg: theme.colors.dangerFg };
    case "primary":
      return { bg: theme.colors.primaryContainer, fg: theme.colors.onPrimaryContainer };
  }
}

export function MessageDetailsModal({
  visible,
  turn,
  isOnline,
  isQueryRunning,
  onClose,
  onSyncOfflineTurn,
  onRetrySync,
  onRegenerate,
  onDelete,
}: MessageDetailsModalProps): React.JSX.Element {
  const theme = useAppTheme();
  const insets = useSafeAreaInsets();
  const offline = turn.offlineFirst;
  const firstCheck = offline?.checks[0] ?? null;

  const [showPremiseFlipForm, setShowPremiseFlipForm] = useState(false);
  const [selectedCheckId, setSelectedCheckId] = useState<string>(firstCheck?.id ?? "");
  const [overrideText, setOverrideText] = useState("");

  useEffect(() => {
    if (!visible) {
      setShowPremiseFlipForm(false);
    }
  }, [visible]);

  useEffect(() => {
    if (firstCheck && !offline?.checks.some((c) => c.id === selectedCheckId)) {
      setSelectedCheckId(firstCheck.id);
    }
  }, [firstCheck, offline?.checks, selectedCheckId]);

  const badge = resolveDetailsBadge(turn);
  const badgeColors = resolveBadgeColors(badge.tone, theme);

  const selectedCheck =
    offline?.checks.find((c) => c.id === selectedCheckId) ?? firstCheck;

  const canRetrySync = Boolean(
    offline &&
      !offline.isReconciled &&
      !offline.isSyncing &&
      offline.checks.some(
        (c) =>
          c.allowedByPrivacyGate &&
          (c.status === "no_results" || c.status === "pending"),
      ),
  );

  const handleOpenCitation = (rawUrl: string): void => {
    if (!isSafeHttpUrl(rawUrl)) return;
    Linking.openURL(rawUrl).catch(() => {
      // Ignore unopenable URLs without crashing the modal.
    });
  };

  const handleSubmitPremiseFlip = (): void => {
    const cleaned = overrideText.trim();
    if (!cleaned || !selectedCheck) return;
    setShowPremiseFlipForm(false);
    setOverrideText("");
    onClose();
    onSyncOfflineTurn(turn.id, { [selectedCheck.id]: cleaned });
  };

  const timingParts: string[] = [];
  if (turn.draftLatencyMs !== null) {
    timingParts.push(`draft=${Math.round(turn.draftLatencyMs)} ms`);
  }
  if (turn.reconcileLatencyMs !== null) {
    timingParts.push(`reconcile=${Math.round(turn.reconcileLatencyMs)} ms`);
  }
  if (turn.ttftMs !== null) {
    timingParts.push(`ttft=${Math.round(turn.ttftMs)} ms`);
  }
  if (turn.decodeTokensPerSec !== null && Number.isFinite(turn.decodeTokensPerSec)) {
    timingParts.push(`${turn.decodeTokensPerSec.toFixed(1)} tok/s`);
  }

  return (
    <Modal
      visible={visible}
      transparent
      animationType="slide"
      onRequestClose={onClose}
    >
      <KeyboardAvoidingView
        style={styles.modalRoot}
        behavior={Platform.OS === "ios" ? "padding" : undefined}
      >
        <Pressable
          style={[styles.backdrop, { backgroundColor: theme.colors.scrim }]}
          onPress={onClose}
          accessibilityLabel="Close message details"
        />

        <View
          style={[
            styles.sheet,
            {
              backgroundColor: theme.colors.surfaceLowest,
              borderTopLeftRadius: theme.radii.xl,
              borderTopRightRadius: theme.radii.xl,
              borderColor: theme.colors.borderSubtle,
              paddingBottom: Math.max(24, insets.bottom + 12),
            },
          ]}
        >
          <View
            style={[
              styles.dragHandle,
              { backgroundColor: theme.colors.border },
            ]}
          />

          <View style={styles.headerRow}>
            <View style={styles.headerTitleGroup}>
              <Text
                accessibilityRole="header"
                style={[
                  theme.typography.titleMedium,
                  { color: theme.colors.textPrimary },
                ]}
              >
                {showPremiseFlipForm ? "Test Premise Flip" : "Message Details"}
              </Text>
              {!showPremiseFlipForm && (
                <View
                  style={[
                    styles.badgePill,
                    {
                      backgroundColor: badgeColors.bg,
                      borderRadius: theme.radii.pill,
                    },
                  ]}
                >
                  <Text
                    style={[
                      theme.typography.labelSmall,
                      { color: badgeColors.fg, fontWeight: "600" },
                    ]}
                  >
                    {badge.label}
                  </Text>
                </View>
              )}
            </View>
            <Pressable
              onPress={onClose}
              hitSlop={TOUCH_TARGETS.compactHitSlop}
              accessibilityRole="button"
              accessibilityLabel="Close"
              style={[
                styles.closeButton,
                { backgroundColor: theme.colors.surfaceHigh },
              ]}
            >
              <Text
                style={[
                  theme.typography.titleMedium,
                  { color: theme.colors.textPrimary },
                ]}
              >
                ×
              </Text>
            </Pressable>
          </View>

          <ScrollView
            style={styles.scroll}
            contentContainerStyle={styles.scrollContent}
            keyboardShouldPersistTaps="handled"
          >
            {showPremiseFlipForm && selectedCheck ? (
              <View style={styles.section}>
                <Text
                  style={[
                    theme.typography.bodySmall,
                    { color: theme.colors.textSecondary },
                  ]}
                >
                  Enter a contradicting fact for &ldquo;{selectedCheck.query}&rdquo; to
                  test local premise-flip rewriting on-device without a network call:
                </Text>

                {offline && offline.checks.length > 1 && (
                  <View style={styles.chipWrap}>
                    {offline.checks.map((c) => {
                      const active = c.id === selectedCheck.id;
                      return (
                        <Pressable
                          key={c.id}
                          onPress={() => setSelectedCheckId(c.id)}
                          style={[
                            styles.selectorChip,
                            {
                              backgroundColor: active
                                ? theme.colors.primaryContainer
                                : theme.colors.surfaceLow,
                              borderColor: active
                                ? theme.colors.primary
                                : theme.colors.borderSubtle,
                              borderRadius: theme.radii.pill,
                            },
                          ]}
                        >
                          <Text
                            style={[
                              theme.typography.labelSmall,
                              {
                                color: active
                                  ? theme.colors.onPrimaryContainer
                                  : theme.colors.textSecondary,
                              },
                            ]}
                          >
                            {c.id}
                          </Text>
                        </Pressable>
                      );
                    })}
                  </View>
                )}

                <TextInput
                  value={overrideText}
                  onChangeText={setOverrideText}
                  placeholder="e.g. Python 3.14 kept the GIL enabled by default; free-threading is opt-in."
                  placeholderTextColor={theme.colors.textTertiary}
                  accessibilityLabel="Contradicting fact override"
                  multiline
                  numberOfLines={4}
                  textAlignVertical="top"
                  style={[
                    theme.typography.bodyMedium,
                    styles.overrideInput,
                    {
                      color: theme.colors.textPrimary,
                      backgroundColor: theme.colors.surfaceLow,
                      borderColor: theme.colors.border,
                      borderRadius: theme.radii.md,
                    },
                  ]}
                />

                <View style={styles.actionRow}>
                  <Pressable
                    onPress={handleSubmitPremiseFlip}
                    disabled={overrideText.trim().length === 0}
                    accessibilityRole="button"
                    accessibilityLabel="Reconcile with contradicting fact"
                    accessibilityState={{ disabled: overrideText.trim().length === 0 }}
                    style={[
                      styles.primaryButton,
                      {
                        backgroundColor:
                          overrideText.trim().length > 0
                            ? theme.colors.primary
                            : theme.colors.surfaceHigh,
                        borderRadius: theme.radii.md,
                      },
                    ]}
                  >
                    <Text
                      style={[
                        theme.typography.labelLarge,
                        {
                          color:
                            overrideText.trim().length > 0
                              ? theme.colors.onPrimary
                              : theme.colors.textTertiary,
                        },
                      ]}
                    >
                      Reconcile
                    </Text>
                  </Pressable>
                  <Pressable
                    onPress={() => setShowPremiseFlipForm(false)}
                    accessibilityRole="button"
                    accessibilityLabel="Cancel premise flip"
                    style={[
                      styles.outlineButton,
                      {
                        borderColor: theme.colors.border,
                        borderRadius: theme.radii.md,
                      },
                    ]}
                  >
                    <Text
                      style={[
                        theme.typography.labelMedium,
                        { color: theme.colors.textPrimary },
                      ]}
                    >
                      Cancel
                    </Text>
                  </Pressable>
                </View>
              </View>
            ) : (
              <>
                {offline && (
                  <View style={styles.section}>
                    <Text
                      style={[
                        theme.typography.labelSmall,
                        { color: theme.colors.textSecondary },
                      ]}
                    >
                      Calibrated uncertainty:{" "}
                      {Math.round(offline.calibratedProbability * 100)}% (
                      {offline.calibratorAction} ·{" "}
                      {offline.calibratorLatencyMs.toFixed(2)} ms)
                    </Text>

                    {timingParts.length > 0 && (
                      <Text
                        style={[
                          theme.typography.monoSmall,
                          { color: theme.colors.textTertiary },
                        ]}
                      >
                        {timingParts.join(" · ")}
                      </Text>
                    )}

                    {offline.isReconciled &&
                      offline.changeSummary &&
                      offline.changeSummary.length > 0 && (
                        <Text
                          style={[
                            theme.typography.bodySmall,
                            { color: theme.colors.textPrimary },
                          ]}
                        >
                          {offline.changeSummary}
                        </Text>
                      )}
                  </View>
                )}

                {offline && offline.checks.length > 0 && (
                  <View style={styles.section}>
                    <Text
                      style={[
                        theme.typography.titleSmall,
                        { color: theme.colors.textPrimary },
                      ]}
                    >
                      Privacy Firewall ({offline.checks.length})
                    </Text>

                    {offline.checks.map((check) => {
                      const allowed = check.allowedByPrivacyGate;
                      const cardBg = allowed
                        ? theme.colors.verifiedBg
                        : theme.colors.dangerBg;
                      const cardFg = allowed
                        ? theme.colors.verifiedFg
                        : theme.colors.dangerFg;
                      const statusTag = allowed ? "ALLOWED" : "BLOCKED";

                      return (
                        <View
                          key={check.id}
                          style={[
                            styles.checkCard,
                            {
                              backgroundColor: cardBg,
                              borderRadius: theme.radii.md,
                            },
                          ]}
                        >
                          <Text
                            style={[
                              theme.typography.monoSmall,
                              { color: cardFg, fontWeight: "600" },
                            ]}
                          >
                            [{statusTag}] {check.id} · &ldquo;{check.query}&rdquo;
                          </Text>

                          <Text
                            style={[
                              theme.typography.labelSmall,
                              { color: cardFg },
                            ]}
                          >
                            {check.checkType} · {check.invalidationScope} · status:{" "}
                            {check.status}
                          </Text>

                          {check.blockReasons.length > 0 && (
                            <Text
                              style={[
                                theme.typography.labelSmall,
                                { color: theme.colors.dangerFg },
                              ]}
                            >
                              Blocked before network: {check.blockReasons.join(", ")}
                            </Text>
                          )}

                          {check.evidence.map((ev, idx) => (
                            <View
                              key={`${check.id}-ev-${idx}`}
                              style={[
                                styles.evidenceBox,
                                {
                                  backgroundColor: theme.colors.surfaceLowest,
                                  borderRadius: theme.radii.sm,
                                },
                              ]}
                            >
                              <Text
                                style={[
                                  theme.typography.labelSmall,
                                  { color: theme.colors.textPrimary },
                                ]}
                              >
                                {ev.title}
                              </Text>
                              <Text
                                style={[
                                  theme.typography.bodySmall,
                                  { color: theme.colors.textSecondary },
                                ]}
                              >
                                {ev.snippet}
                              </Text>
                            </View>
                          ))}
                        </View>
                      );
                    })}
                  </View>
                )}

                {offline && offline.diffLines.length > 0 && (
                  <View style={styles.section}>
                    <Text
                      style={[
                        theme.typography.titleSmall,
                        { color: theme.colors.textPrimary },
                      ]}
                    >
                      Before / After Changes
                    </Text>
                    <View
                      style={[
                        styles.diffContainer,
                        {
                          backgroundColor: theme.colors.surfaceLow,
                          borderRadius: theme.radii.md,
                        },
                      ]}
                    >
                      {offline.diffLines.map((line, idx) => {
                        const prefix =
                          line.kind === "added"
                            ? "+"
                            : line.kind === "removed"
                              ? "-"
                              : " ";
                        const rowBg =
                          line.kind === "added"
                            ? theme.colors.diffAddedBg
                            : line.kind === "removed"
                              ? theme.colors.diffRemovedBg
                              : "transparent";
                        const rowFg =
                          line.kind === "added"
                            ? theme.colors.diffAddedFg
                            : line.kind === "removed"
                              ? theme.colors.diffRemovedFg
                              : theme.colors.textSecondary;

                        return (
                          <View
                            key={`diff-${idx}`}
                            style={[styles.diffLine, { backgroundColor: rowBg }]}
                          >
                            <Text
                              style={[theme.typography.monoSmall, { color: rowFg }]}
                            >
                              {prefix} {line.text}
                            </Text>
                          </View>
                        );
                      })}
                    </View>
                  </View>
                )}

                {turn.citations.length > 0 && (
                  <View style={styles.section}>
                    <Text
                      style={[
                        theme.typography.titleSmall,
                        { color: theme.colors.textPrimary },
                      ]}
                    >
                      Sources
                    </Text>
                    <View style={styles.chipWrap}>
                      {turn.citations.map((citation) => (
                        <Pressable
                          key={citation.url}
                          onPress={() => handleOpenCitation(citation.url)}
                          accessibilityRole="link"
                          style={[
                            styles.sourceChip,
                            {
                              backgroundColor: theme.colors.surfaceHigh,
                              borderRadius: theme.radii.pill,
                            },
                          ]}
                        >
                          <Text
                            numberOfLines={2}
                            style={[
                              theme.typography.labelSmall,
                              { color: theme.colors.primary },
                            ]}
                          >
                            [{citation.index}] {citation.domain || citation.title}
                          </Text>
                        </Pressable>
                      ))}
                    </View>
                  </View>
                )}

                {turn.warnings.length > 0 && (
                  <View style={styles.section}>
                    {turn.warnings.map((warning, idx) => (
                      <Text
                        key={`warn-${idx}`}
                        style={[
                          theme.typography.bodySmall,
                          { color: theme.colors.textSecondary },
                        ]}
                      >
                        Note: {warning}
                      </Text>
                    ))}
                  </View>
                )}

                <View
                  style={[
                    styles.divider,
                    { backgroundColor: theme.colors.borderSubtle },
                  ]}
                />

                <View style={styles.actionRow}>
                  {canRetrySync && (
                    <Pressable
                      onPress={() => {
                        onClose();
                        onRetrySync(turn.id);
                      }}
                      disabled={isQueryRunning || !isOnline}
                      style={[
                        styles.outlineButton,
                        {
                          borderColor: theme.colors.border,
                          opacity: isQueryRunning || !isOnline ? 0.5 : 1,
                          borderRadius: theme.radii.md,
                        },
                      ]}
                    >
                      <Text
                        style={[
                          theme.typography.labelMedium,
                          { color: theme.colors.textPrimary },
                        ]}
                      >
                        Retry Sync
                      </Text>
                    </Pressable>
                  )}

                  {firstCheck && !offline?.isSyncing && (
                    <Pressable
                      onPress={() => setShowPremiseFlipForm(true)}
                      disabled={isQueryRunning}
                      style={[
                        styles.outlineButton,
                        {
                          borderColor: theme.colors.border,
                          opacity: isQueryRunning ? 0.5 : 1,
                          borderRadius: theme.radii.md,
                        },
                      ]}
                    >
                      <Text
                        style={[
                          theme.typography.labelMedium,
                          { color: theme.colors.textPrimary },
                        ]}
                      >
                        Test Premise Flip
                      </Text>
                    </Pressable>
                  )}

                  {!isQueryRunning && (
                    <>
                      <Pressable
                        onPress={() => {
                          onClose();
                          onRegenerate(turn.id);
                        }}
                        style={[
                          styles.outlineButton,
                          {
                            borderColor: theme.colors.border,
                            borderRadius: theme.radii.md,
                          },
                        ]}
                      >
                        <Text
                          style={[
                            theme.typography.labelMedium,
                            { color: theme.colors.textPrimary },
                          ]}
                        >
                          Regenerate
                        </Text>
                      </Pressable>

                      <Pressable
                        onPress={() => {
                          onClose();
                          onDelete(turn.id);
                        }}
                        style={styles.textButton}
                      >
                        <Text
                          style={[
                            theme.typography.labelMedium,
                            { color: theme.colors.dangerDot },
                          ]}
                        >
                          Delete
                        </Text>
                      </Pressable>
                    </>
                  )}
                </View>
              </>
            )}
          </ScrollView>
        </View>
      </KeyboardAvoidingView>
    </Modal>
  );
}

const styles = StyleSheet.create({
  modalRoot: {
    flex: 1,
    justifyContent: "flex-end",
  },
  backdrop: {
    ...StyleSheet.absoluteFillObject,
  },
  sheet: {
    maxHeight: "86%",
    borderTopWidth: StyleSheet.hairlineWidth,
    paddingTop: 10,
    paddingBottom: 24,
  },
  dragHandle: {
    width: 38,
    height: 4,
    borderRadius: 999,
    alignSelf: "center",
    marginBottom: 12,
  },
  headerRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: 20,
    paddingBottom: 12,
    gap: 12,
  },
  headerTitleGroup: {
    flex: 1,
    flexDirection: "row",
    alignItems: "center",
    flexWrap: "wrap",
    gap: 8,
  },
  badgePill: {
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  closeButton: {
    width: TOUCH_TARGETS.minSize,
    height: TOUCH_TARGETS.minSize,
    borderRadius: TOUCH_TARGETS.minSize / 2,
    alignItems: "center",
    justifyContent: "center",
  },
  scroll: {
    flexGrow: 0,
  },
  scrollContent: {
    paddingHorizontal: 20,
    paddingBottom: 14,
    gap: 16,
  },
  section: {
    gap: 10,
  },
  checkCard: {
    paddingHorizontal: 14,
    paddingVertical: 12,
    gap: 6,
  },
  evidenceBox: {
    marginTop: 6,
    padding: 10,
    gap: 4,
  },
  diffContainer: {
    padding: 12,
    gap: 4,
  },
  diffLine: {
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 4,
  },
  chipWrap: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  sourceChip: {
    minHeight: TOUCH_TARGETS.minSize,
    justifyContent: "center",
    paddingHorizontal: 14,
    paddingVertical: 8,
    maxWidth: "100%",
  },
  selectorChip: {
    minHeight: TOUCH_TARGETS.minSize,
    justifyContent: "center",
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderWidth: 1,
  },
  divider: {
    height: StyleSheet.hairlineWidth,
  },
  actionRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    alignItems: "center",
    gap: 8,
  },
  primaryButton: {
    minHeight: TOUCH_TARGETS.comfortableSize,
    justifyContent: "center",
    paddingHorizontal: 18,
    paddingVertical: 12,
  },
  outlineButton: {
    minHeight: TOUCH_TARGETS.minSize,
    justifyContent: "center",
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderWidth: 1,
  },
  textButton: {
    minHeight: TOUCH_TARGETS.minSize,
    justifyContent: "center",
    paddingHorizontal: 14,
    paddingVertical: 10,
  },
  overrideInput: {
    borderWidth: 1,
    minHeight: 104,
    paddingHorizontal: 12,
    paddingVertical: 12,
  },
});
