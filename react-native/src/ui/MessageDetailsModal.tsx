/**
 * Progressive-disclosure Message Details bottom sheet showing calibrated uncertainty,
 * fail-closed Privacy Firewall allowed/blocked checks and evidence snippets, before/after
 * line diff, clickable source chips, "Test Premise Flip" override input, and turn actions.
 */
import React, { useEffect, useState } from "react";
import {
  Linking,
  Modal,
  ScrollView,
  StyleSheet,
  View,
} from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import {
  AppButton,
  AppChip,
  AppIconButton,
  AppInput,
  AppText,
  ModalBackdrop,
} from "./primitives";
import { useAppTheme } from "./theme";
import {
  isSafeHttpUrl,
  resolveDetailsBadge,
  type ChatTurnView,
} from "./types";

export interface MessageDetailsModalProps {
  visible: boolean;
  turn: ChatTurnView;
  isOnline: boolean;
  isQueryRunning: boolean;
  onClose: () => void;
  onSyncOfflineTurn: (
    turnId: string,
    manualOverrides: Record<string, string>,
    editedQueries?: Record<string, string>,
  ) => void;
  onRetrySync: (turnId: string) => void;
  onRegenerate: (turnId: string) => void;
  onDelete: (turnId: string) => void;
}

function summarizePrivacyCategory(blockReasons: readonly string[]): string {
  const hasSecret = blockReasons.some((r) => r.startsWith("pii_regex:"));
  const hasEntity = blockReasons.some((r) => r.startsWith("runtime_prompt_entity:"));
  if (hasSecret && hasEntity) return "Structured secret & prompt entity";
  if (hasSecret) return "Structured secret";
  if (hasEntity) return "Prompt entity echo";
  return "Privacy policy";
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
  const [editingCheckId, setEditingCheckId] = useState<string | null>(null);
  const [editedQueryText, setEditedQueryText] = useState("");

  useEffect(() => {
    if (!visible) {
      setShowPremiseFlipForm(false);
      setEditingCheckId(null);
      setEditedQueryText("");
    }
  }, [visible]);

  useEffect(() => {
    if (firstCheck && !offline?.checks.some((c) => c.id === selectedCheckId)) {
      setSelectedCheckId(firstCheck.id);
    }
  }, [firstCheck, offline?.checks, selectedCheckId]);

  const badge = resolveDetailsBadge(turn);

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

  const handleSubmitEditedCheck = (): void => {
    const cleaned = editedQueryText.trim();
    if (!cleaned || !editingCheckId) return;
    const targetCheckId = editingCheckId;
    setEditingCheckId(null);
    setEditedQueryText("");
    onClose();
    onSyncOfflineTurn(turn.id, {}, { [targetCheckId]: cleaned });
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
        behavior="padding"
        automaticOffset
      >
        <ModalBackdrop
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
              <AppText variant="titleMedium" accessibilityRole="header">
                {showPremiseFlipForm ? "Test Premise Flip" : "Message Details"}
              </AppText>
              {!showPremiseFlipForm && (
                <AppChip
                  label={badge.label}
                  tone={badge.tone}
                  size="compact"
                  labelWeight="600"
                />
              )}
            </View>
            <AppIconButton
              icon="×"
              onPress={onClose}
              accessibilityLabel="Close"
            />
          </View>

          <ScrollView
            style={styles.scroll}
            contentContainerStyle={styles.scrollContent}
            keyboardShouldPersistTaps="handled"
          >
            {showPremiseFlipForm && selectedCheck ? (
              <View style={styles.section}>
                <AppText variant="bodySmall" color={theme.colors.textSecondary}>
                  Enter a contradicting fact for &ldquo;{selectedCheck.query}&rdquo; to
                  test local premise-flip rewriting on-device without a network call:
                </AppText>

                {offline && offline.checks.length > 1 && (
                  <View style={styles.chipWrap}>
                    {offline.checks.map((c) => (
                      <AppChip
                        key={c.id}
                        label={c.id}
                        onPress={() => setSelectedCheckId(c.id)}
                        selected={c.id === selectedCheck.id}
                        bordered
                        accessibilityRole="radio"
                      />
                    ))}
                  </View>
                )}

                <AppInput
                  value={overrideText}
                  onChangeText={setOverrideText}
                  placeholder="e.g. Python 3.14 kept the GIL enabled by default; free-threading is opt-in."
                  accessibilityLabel="Contradicting fact override"
                  multiline
                  numberOfLines={4}
                  textAlignVertical="top"
                  style={{ backgroundColor: theme.colors.surfaceLow }}
                />

                <View style={styles.actionRow}>
                  <AppButton
                    label="Reconcile"
                    onPress={handleSubmitPremiseFlip}
                    disabled={overrideText.trim().length === 0}
                    variant="primary"
                    accessibilityLabel="Reconcile with contradicting fact"
                  />
                  <AppButton
                    label="Cancel"
                    onPress={() => setShowPremiseFlipForm(false)}
                    variant="outline"
                    accessibilityLabel="Cancel premise flip"
                  />
                </View>
              </View>
            ) : (
              <>
                {offline && (
                  <View style={styles.section}>
                    <AppText
                      variant="labelSmall"
                      color={theme.colors.textSecondary}
                    >
                      Calibrated uncertainty:{" "}
                      {Math.round(offline.calibratedProbability * 100)}% (
                      {offline.calibratorAction} ·{" "}
                      {offline.calibratorLatencyMs.toFixed(2)} ms)
                    </AppText>

                    {timingParts.length > 0 && (
                      <AppText
                        variant="monoSmall"
                        color={theme.colors.textTertiary}
                      >
                        {timingParts.join(" · ")}
                      </AppText>
                    )}

                    {offline.isReconciled &&
                      offline.changeSummary &&
                      offline.changeSummary.length > 0 && (
                        <AppText variant="bodySmall">
                          {offline.changeSummary}
                        </AppText>
                      )}
                  </View>
                )}

                {offline && offline.checks.length > 0 && (
                  <View style={styles.section}>
                    <AppText variant="titleSmall">
                      Privacy Firewall ({offline.checks.length})
                    </AppText>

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
                          <AppText variant="monoSmall" color={cardFg} weight="600">
                            [{statusTag}] {check.id} · &ldquo;{check.query}&rdquo;
                          </AppText>

                          <AppText variant="labelSmall" color={cardFg}>
                            {check.checkType} · {check.invalidationScope} · status:{" "}
                            {check.status}
                          </AppText>

                          {check.blockReasons.length > 0 && (
                            <>
                              <AppText
                                variant="labelSmall"
                                color={theme.colors.dangerFg}
                                weight="600"
                              >
                                Category: {summarizePrivacyCategory(check.blockReasons)}
                              </AppText>
                              <AppText
                                variant="labelSmall"
                                color={theme.colors.dangerFg}
                              >
                                Blocked before network: {check.blockReasons.join(", ")}
                              </AppText>
                            </>
                          )}

                          {!allowed && !isQueryRunning && (
                            editingCheckId === check.id ? (
                              <View style={styles.editCheckBox}>
                                <AppInput
                                  value={editedQueryText}
                                  onChangeText={setEditedQueryText}
                                  placeholder="Remove names or secrets and keep only the public fact..."
                                  accessibilityLabel={`Edited public query for ${check.id}`}
                                  variant="bodyMedium"
                                />
                                <View style={styles.actionRow}>
                                  <AppButton
                                    label={isOnline ? "Retry Check" : "Connect to Retry"}
                                    onPress={handleSubmitEditedCheck}
                                    disabled={!isOnline || editedQueryText.trim().length === 0}
                                    variant="primary"
                                  />
                                  <AppButton
                                    label="Cancel"
                                    onPress={() => {
                                      setEditingCheckId(null);
                                      setEditedQueryText("");
                                    }}
                                    variant="dangerOutline"
                                  />
                                </View>
                              </View>
                            ) : (
                              <AppButton
                                label="Edit & Retry Check"
                                onPress={() => {
                                  setEditingCheckId(check.id);
                                  setEditedQueryText(check.query);
                                }}
                                variant="dangerOutline"
                                style={styles.alignStart}
                              />
                            )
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
                              <AppText variant="labelSmall">{ev.title}</AppText>
                              <AppText
                                variant="bodySmall"
                                color={theme.colors.textSecondary}
                              >
                                {ev.snippet}
                              </AppText>
                            </View>
                          ))}
                        </View>
                      );
                    })}
                  </View>
                )}

                {offline && offline.diffLines.length > 0 && (
                  <View style={styles.section}>
                    <AppText variant="titleSmall">Before / After Changes</AppText>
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
                            <AppText variant="monoSmall" color={rowFg}>
                              {prefix} {line.text}
                            </AppText>
                          </View>
                        );
                      })}
                    </View>
                  </View>
                )}

                {turn.citations.length > 0 && (
                  <View style={styles.section}>
                    <AppText variant="titleSmall">Sources</AppText>
                    <View style={styles.chipWrap}>
                      {turn.citations.map((citation) => (
                        <AppChip
                          key={citation.url}
                          label={`[${citation.index}] ${citation.domain || citation.title}`}
                          onPress={() => handleOpenCitation(citation.url)}
                          tone="surface"
                          labelVariant="labelSmall"
                          labelColor={theme.colors.primary}
                          accessibilityRole="link"
                        />
                      ))}
                    </View>
                  </View>
                )}

                {turn.warnings.length > 0 && (
                  <View style={styles.section}>
                    {turn.warnings.map((warning, idx) => (
                      <AppText
                        key={`warn-${idx}`}
                        variant="bodySmall"
                        color={theme.colors.textSecondary}
                      >
                        Note: {warning}
                      </AppText>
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
                    <AppButton
                      label="Retry Sync"
                      onPress={() => {
                        onClose();
                        onRetrySync(turn.id);
                      }}
                      disabled={isQueryRunning || !isOnline}
                      variant="outline"
                    />
                  )}

                  {firstCheck && !offline?.isSyncing && (
                    <AppButton
                      label="Test Premise Flip"
                      onPress={() => setShowPremiseFlipForm(true)}
                      disabled={isQueryRunning}
                      variant="outline"
                    />
                  )}

                  {!isQueryRunning && (
                    <>
                      <AppButton
                        label="Regenerate"
                        onPress={() => {
                          onClose();
                          onRegenerate(turn.id);
                        }}
                        variant="outline"
                      />

                      <AppButton
                        label="Delete"
                        onPress={() => {
                          onClose();
                          onDelete(turn.id);
                        }}
                        variant="dangerText"
                      />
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
  editCheckBox: {
    marginTop: 6,
    gap: 8,
  },
  alignStart: {
    alignSelf: "flex-start",
    marginTop: 4,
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
  divider: {
    height: StyleSheet.hairlineWidth,
  },
  actionRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    alignItems: "center",
    gap: 8,
  },
});
