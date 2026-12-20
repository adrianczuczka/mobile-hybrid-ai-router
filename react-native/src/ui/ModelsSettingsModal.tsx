/**
 * Models & Settings bottom sheet for selecting between in-process `llama.rn`
 * (iOS Metal / Android Vulkan) and `llama-server` HTTP, loading Qwen3-1.7B or
 * Qwen3-4B GGUF weights, and toggling opt-in "Review checks before sending".
 */
import React, { useState } from "react";
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import * as Clipboard from "expo-clipboard";
import { ModelCatalog, type EngineState } from "../engine/LocalLlmEngine";
import { TOUCH_TARGETS, useAppTheme } from "./theme";
import type { ModelItemView, RuntimeMode } from "./types";

export interface ModelsSettingsModalProps {
  visible: boolean;
  runtimeMode: RuntimeMode;
  engineState: EngineState;
  models: readonly ModelItemView[];
  llamaServerUrl: string;
  llamaServerModelId: string;
  reviewChecksBeforeSend: boolean;
  calibratorLoaded: boolean;
  actionError: string | null;
  actionNotice: string | null;
  onClose: () => void;
  onSelectRuntime: (runtime: RuntimeMode) => void;
  onUpdateModelPath: (modelId: string, path: string) => void;
  onDownloadModel: (modelId: string) => void;
  onCancelDownload: (modelId: string) => void;
  onDeleteModel: (modelId: string) => void;
  onLoadLocalModel: (modelId: string) => void;
  onUnloadModel: () => void;
  onLlamaServerUrlChange: (url: string) => void;
  onSelectLlamaServerModelId: (modelId: string) => void;
  onConnectLlamaServer: () => void;
  onToggleReviewChecksBeforeSend: (enabled: boolean) => void;
  onShowFeedback: (message: string) => void;
}

function formatSizeGb(bytes: number): string {
  const gb = bytes / (1024 * 1024 * 1024);
  return `${gb.toFixed(1)} GB`;
}

function formatActiveEngineSummary(state: EngineState): string {
  switch (state.kind) {
    case "unloaded":
      return "No model loaded";
    case "loading":
      return `Loading ${state.modelId} (${state.backend})...`;
    case "ready":
      return `Ready · ${state.modelId} (${state.activeBackend.toUpperCase()})`;
    case "generating":
      return `Generating · ${state.modelId} (${state.activeBackend.toUpperCase()})`;
    case "error":
      return `Error · ${state.message}`;
  }
}

export function ModelsSettingsModal({
  visible,
  runtimeMode,
  engineState,
  models,
  llamaServerUrl,
  llamaServerModelId,
  reviewChecksBeforeSend,
  calibratorLoaded,
  actionError,
  actionNotice,
  onClose,
  onSelectRuntime,
  onUpdateModelPath,
  onDownloadModel,
  onCancelDownload,
  onDeleteModel,
  onLoadLocalModel,
  onUnloadModel,
  onLlamaServerUrlChange,
  onSelectLlamaServerModelId,
  onConnectLlamaServer,
  onToggleReviewChecksBeforeSend,
  onShowFeedback,
}: ModelsSettingsModalProps): React.JSX.Element {
  const theme = useAppTheme();
  const insets = useSafeAreaInsets();
  const [expandedPaths, setExpandedPaths] = useState<Record<string, boolean>>({});
  const accelBadge = Platform.OS === "ios" ? "iOS Metal" : "Android Vulkan";
  const isHttpConnected =
    runtimeMode === "llama_server_http" &&
    (engineState.kind === "ready" || engineState.kind === "generating") &&
    engineState.runtime === "llama_server_http";
  const isHttpLoading =
    runtimeMode === "llama_server_http" && engineState.kind === "loading";

  const handleCopyDownloadUrl = async (url: string): Promise<void> => {
    await Clipboard.setStringAsync(url);
    onShowFeedback("Copied GGUF URL");
  };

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
          accessibilityLabel="Close models and settings"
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
            <View style={styles.headerTitleCol}>
              <Text
                accessibilityRole="header"
                style={[
                  theme.typography.headlineSmall,
                  { color: theme.colors.textPrimary },
                ]}
              >
                Models &amp; Settings
              </Text>
              <Text
                numberOfLines={2}
                style={[
                  theme.typography.bodySmall,
                  { color: theme.colors.textSecondary },
                ]}
              >
                {formatActiveEngineSummary(engineState)}
              </Text>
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
            {actionError && (
              <View
                accessibilityRole="alert"
                accessibilityLiveRegion="polite"
                style={[
                  styles.noticeBox,
                  {
                    backgroundColor: theme.colors.dangerBg,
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
                  {actionError}
                </Text>
              </View>
            )}

            {actionNotice && (
              <View
                accessibilityLiveRegion="polite"
                style={[
                  styles.noticeBox,
                  {
                    backgroundColor: theme.colors.primaryContainer,
                    borderRadius: theme.radii.md,
                  },
                ]}
              >
                <Text
                  style={[
                    theme.typography.bodySmall,
                    { color: theme.colors.onPrimaryContainer },
                  ]}
                >
                  {actionNotice}
                </Text>
              </View>
            )}

            {/* Runtime selector */}
            <View style={styles.section}>
              <Text
                style={[
                  theme.typography.titleSmall,
                  { color: theme.colors.textPrimary },
                ]}
              >
                Local Runtime
              </Text>
              <View style={styles.runtimeRow}>
                {(
                  [
                    {
                      id: "llama_rn" as const,
                      label: "llama.rn Metal/Vulkan",
                    },
                    {
                      id: "llama_server_http" as const,
                      label: "llama-server HTTP",
                    },
                  ] as const
                ).map((item) => {
                  const selected = runtimeMode === item.id;
                  return (
                    <Pressable
                      key={item.id}
                      onPress={() => onSelectRuntime(item.id)}
                      accessibilityRole="radio"
                      accessibilityState={{ selected }}
                      style={[
                        styles.runtimeChip,
                        {
                          backgroundColor: selected
                            ? theme.colors.primaryContainer
                            : theme.colors.surfaceLow,
                          borderColor: selected
                            ? theme.colors.primary
                            : theme.colors.borderSubtle,
                          borderRadius: theme.radii.pill,
                        },
                      ]}
                    >
                      <Text
                        style={[
                          theme.typography.labelMedium,
                          {
                            color: selected
                              ? theme.colors.onPrimaryContainer
                              : theme.colors.textSecondary,
                          },
                        ]}
                      >
                        {item.label}
                      </Text>
                    </Pressable>
                  );
                })}
              </View>
            </View>

            {/* On-device model cards */}
            <View style={styles.section}>
              <View style={styles.sectionTitleRow}>
                <Text
                  style={[
                    theme.typography.titleSmall,
                    { color: theme.colors.textPrimary },
                  ]}
                >
                  On-Device Models
                </Text>
                <View
                  style={[
                    styles.accelPill,
                    {
                      backgroundColor: theme.colors.surfaceHigh,
                      borderRadius: theme.radii.pill,
                    },
                  ]}
                >
                  <Text
                    style={[
                      theme.typography.labelSmall,
                      { color: theme.colors.textSecondary },
                    ]}
                  >
                    {accelBadge}
                  </Text>
                </View>
              </View>

              {models.map((item) => {
                const isFastMobile =
                  item.spec.id === ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id;
                const roleTag = isFastMobile
                  ? "Qwen3-1.7B Fast Mobile / iOS"
                  : "Qwen3-4B Higher Recall";

                return (
                  <View
                    key={item.spec.id}
                    style={[
                      styles.modelCard,
                      {
                        backgroundColor: isFastMobile
                          ? theme.colors.surfaceLow
                          : theme.colors.surface,
                        borderColor: item.isLoaded
                          ? theme.colors.verifiedDot
                          : theme.colors.borderSubtle,
                        borderRadius: theme.radii.lg,
                      },
                    ]}
                  >
                    <View style={styles.modelHeaderRow}>
                      <View style={styles.modelBadgesRow}>
                        <View
                          style={[
                            styles.rolePill,
                            {
                              backgroundColor: isFastMobile
                                ? theme.colors.primary
                                : theme.colors.surfaceHighest,
                              borderRadius: theme.radii.pill,
                            },
                          ]}
                        >
                          <Text
                            style={[
                              theme.typography.labelSmall,
                              {
                                color: isFastMobile
                                  ? theme.colors.onPrimary
                                  : theme.colors.textPrimary,
                              },
                            ]}
                          >
                            {roleTag}
                          </Text>
                        </View>
                      </View>

                      {item.isLoaded && (
                        <View
                          style={[
                            styles.rolePill,
                            {
                              backgroundColor: theme.colors.verifiedBg,
                              borderRadius: theme.radii.pill,
                            },
                          ]}
                        >
                          <Text
                            style={[
                              theme.typography.labelSmall,
                              { color: theme.colors.verifiedFg, fontWeight: "600" },
                            ]}
                          >
                            Active
                          </Text>
                        </View>
                      )}
                    </View>

                    <Text
                      style={[
                        theme.typography.titleSmall,
                        { color: theme.colors.textPrimary },
                      ]}
                    >
                      {item.spec.displayName}
                    </Text>

                    <Text
                      style={[
                        theme.typography.labelSmall,
                        { color: theme.colors.textSecondary },
                      ]}
                    >
                      {formatSizeGb(item.spec.expectedSizeBytes)} ·{" "}
                      {item.spec.quantization} · Min {item.spec.minFreeRamMb} MB
                      free RAM · Keyless GGUF
                    </Text>

                    <Text
                      style={[
                        theme.typography.bodySmall,
                        { color: theme.colors.textSecondary },
                      ]}
                    >
                      {item.spec.subtitle}
                    </Text>

                    {runtimeMode === "llama_rn" && (
                      <>
                        {item.isDownloading && item.downloadProgress !== null && (
                          <View
                            style={styles.progressColumn}
                            accessibilityRole="progressbar"
                            accessibilityValue={{
                              min: 0,
                              max: 100,
                              now: Math.round(item.downloadProgress * 100),
                            }}
                          >
                            <View
                              style={[
                                styles.progressTrack,
                                { backgroundColor: theme.colors.surfaceHighest },
                              ]}
                            >
                              <View
                                style={[
                                  styles.progressFill,
                                  {
                                    width: `${Math.round(item.downloadProgress * 100)}%`,
                                    backgroundColor: theme.colors.primary,
                                  },
                                ]}
                              />
                            </View>
                            <Text
                              style={[
                                theme.typography.labelSmall,
                                { color: theme.colors.textSecondary },
                              ]}
                            >
                              Downloading… {Math.round(item.downloadProgress * 100)}%
                            </Text>
                          </View>
                        )}

                        <View style={styles.modelActionsRow}>
                          {item.isDownloading ? (
                            <Pressable
                              onPress={() => onCancelDownload(item.spec.id)}
                              accessibilityRole="button"
                              accessibilityLabel={`Cancel downloading ${item.spec.displayName}`}
                              style={[
                                styles.outlineButton,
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
                                Cancel
                              </Text>
                            </Pressable>
                          ) : !item.isInstalled ? (
                            <Pressable
                              onPress={() => onDownloadModel(item.spec.id)}
                              accessibilityRole="button"
                              accessibilityLabel={`Download ${item.spec.displayName}`}
                              style={[
                                styles.primaryButton,
                                {
                                  backgroundColor: theme.colors.primary,
                                  borderRadius: theme.radii.sm,
                                },
                              ]}
                            >
                              <Text
                                style={[
                                  theme.typography.labelLarge,
                                  { color: theme.colors.onPrimary },
                                ]}
                              >
                                Download ({formatSizeGb(item.spec.expectedSizeBytes)})
                              </Text>
                            </Pressable>
                          ) : item.isLoading ? (
                            <ActivityIndicator
                              size="small"
                              color={theme.colors.primary}
                            />
                          ) : item.isLoaded ? (
                            <Pressable
                              onPress={onUnloadModel}
                              accessibilityRole="button"
                              accessibilityLabel={`Unload ${item.spec.displayName}`}
                              style={[
                                styles.outlineButton,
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
                                Unload
                              </Text>
                            </Pressable>
                          ) : (
                            <Pressable
                              onPress={() => onLoadLocalModel(item.spec.id)}
                              accessibilityRole="button"
                              accessibilityLabel={`Load ${item.spec.displayName} on ${accelBadge}`}
                              style={[
                                styles.primaryButton,
                                {
                                  backgroundColor: theme.colors.primary,
                                  borderRadius: theme.radii.sm,
                                },
                              ]}
                            >
                              <Text
                                style={[
                                  theme.typography.labelLarge,
                                  { color: theme.colors.onPrimary },
                                ]}
                              >
                                Load on {accelBadge}
                              </Text>
                            </Pressable>
                          )}

                          {item.isInstalled && !item.isDownloading && (
                            <Pressable
                              onPress={() => onDeleteModel(item.spec.id)}
                              accessibilityRole="button"
                              accessibilityLabel={`Delete ${item.spec.displayName}`}
                              style={[
                                styles.outlineButton,
                                {
                                  borderColor: theme.colors.border,
                                  borderRadius: theme.radii.sm,
                                },
                              ]}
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
                          )}

                          <Pressable
                            onPress={() =>
                              setExpandedPaths((prev) => ({
                                ...prev,
                                [item.spec.id]: !prev[item.spec.id],
                              }))
                            }
                            accessibilityRole="button"
                            accessibilityLabel={`Toggle custom file path for ${item.spec.displayName}`}
                            style={[
                              styles.outlineButton,
                              {
                                borderColor: theme.colors.border,
                                borderRadius: theme.radii.sm,
                              },
                            ]}
                          >
                            <Text
                              style={[
                                theme.typography.labelMedium,
                                { color: theme.colors.textSecondary },
                              ]}
                            >
                              {expandedPaths[item.spec.id]
                                ? "Hide path"
                                : "Custom path"}
                            </Text>
                          </Pressable>
                        </View>

                        {expandedPaths[item.spec.id] && (
                          <View style={styles.customPathBox}>
                            <TextInput
                              value={item.localPath}
                              onChangeText={(text) =>
                                onUpdateModelPath(item.spec.id, text)
                              }
                              placeholder={`Local path to ${item.spec.fileName}`}
                              placeholderTextColor={theme.colors.textTertiary}
                              accessibilityLabel={`Local GGUF file path for ${item.spec.displayName}`}
                              autoCapitalize="none"
                              autoCorrect={false}
                              style={[
                                theme.typography.monoSmall,
                                styles.inputField,
                                {
                                  color: theme.colors.textPrimary,
                                  backgroundColor: theme.colors.surfaceLowest,
                                  borderColor: theme.colors.border,
                                  borderRadius: theme.radii.sm,
                                },
                              ]}
                            />
                            <Pressable
                              onPress={() =>
                                void handleCopyDownloadUrl(item.spec.downloadUrl)
                              }
                              accessibilityRole="button"
                              accessibilityLabel={`Copy GGUF URL for ${item.spec.displayName}`}
                              style={[
                                styles.outlineButton,
                                {
                                  borderColor: theme.colors.border,
                                  borderRadius: theme.radii.sm,
                                  alignSelf: "flex-start",
                                },
                              ]}
                            >
                              <Text
                                style={[
                                  theme.typography.labelMedium,
                                  { color: theme.colors.textSecondary },
                                ]}
                              >
                                Copy GGUF URL
                              </Text>
                            </Pressable>
                          </View>
                        )}
                      </>
                    )}
                  </View>
                );
              })}
            </View>

            {/* llama-server HTTP connect box */}
            {runtimeMode === "llama_server_http" && (
              <View
                style={[
                  styles.serverBox,
                  {
                    backgroundColor: theme.colors.surfaceLow,
                    borderColor: theme.colors.borderSubtle,
                    borderRadius: theme.radii.lg,
                  },
                ]}
              >
                <Text
                  style={[
                    theme.typography.titleSmall,
                    { color: theme.colors.textPrimary },
                  ]}
                >
                  llama-server HTTP Connection
                </Text>
                <Text
                  style={[
                    theme.typography.bodySmall,
                    { color: theme.colors.textSecondary },
                  ]}
                >
                  Connect to a host llama-server with --reasoning-budget 0. Use
                  http://127.0.0.1:8080/v1 on iOS Simulator or after adb reverse
                  tcp:8080 tcp:8080 on Android.
                </Text>

                <TextInput
                  value={llamaServerUrl}
                  onChangeText={onLlamaServerUrlChange}
                  placeholder="http://127.0.0.1:8080/v1"
                  placeholderTextColor={theme.colors.textTertiary}
                  autoCapitalize="none"
                  autoCorrect={false}
                  keyboardType="url"
                  style={[
                    theme.typography.monoSmall,
                    styles.inputField,
                    {
                      color: theme.colors.textPrimary,
                      backgroundColor: theme.colors.surfaceLowest,
                      borderColor: theme.colors.border,
                      borderRadius: theme.radii.sm,
                    },
                  ]}
                />

                <View style={styles.runtimeRow}>
                  {ModelCatalog.ALL.map((spec) => {
                    const selected = llamaServerModelId === spec.id;
                    const shortName =
                      spec.id === ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id
                        ? "Qwen3-1.7B"
                        : "Qwen3-4B";
                    return (
                      <Pressable
                        key={spec.id}
                        onPress={() => onSelectLlamaServerModelId(spec.id)}
                        style={[
                          styles.runtimeChip,
                          {
                            backgroundColor: selected
                              ? theme.colors.primaryContainer
                              : theme.colors.surfaceLowest,
                            borderColor: selected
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
                              color: selected
                                ? theme.colors.onPrimaryContainer
                                : theme.colors.textSecondary,
                            },
                          ]}
                        >
                          {shortName}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>

                <View style={styles.modelActionsRow}>
                  <Pressable
                    onPress={onConnectLlamaServer}
                    disabled={isHttpLoading}
                    accessibilityRole="button"
                    accessibilityLabel={
                      isHttpConnected ? "Reconnect llama-server" : "Connect llama-server"
                    }
                    accessibilityState={{ disabled: isHttpLoading }}
                    style={[
                      styles.primaryButton,
                      {
                        backgroundColor: theme.colors.primary,
                        opacity: isHttpLoading ? 0.6 : 1,
                        borderRadius: theme.radii.sm,
                      },
                    ]}
                  >
                    <Text
                      style={[
                        theme.typography.labelLarge,
                        { color: theme.colors.onPrimary },
                      ]}
                    >
                      {isHttpLoading
                        ? "Connecting..."
                        : isHttpConnected
                          ? "Reconnect llama-server"
                          : "Connect llama-server"}
                    </Text>
                  </Pressable>
                  <Pressable
                    onPress={onUnloadModel}
                    accessibilityRole="button"
                    accessibilityLabel="Disconnect llama-server"
                    style={[
                      styles.outlineButton,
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
                      Disconnect
                    </Text>
                  </Pressable>
                </View>
              </View>
            )}

            <View
              style={[
                styles.divider,
                { backgroundColor: theme.colors.borderSubtle },
              ]}
            />

            {/* Review checks before sending Switch */}
            <View style={styles.switchRow}>
              <View style={styles.switchTextCol}>
                <Text
                  style={[
                    theme.typography.titleSmall,
                    { color: theme.colors.textPrimary },
                  ]}
                >
                  Review checks before sending
                </Text>
                <Text
                  style={[
                    theme.typography.bodySmall,
                    { color: theme.colors.textSecondary },
                  ]}
                >
                  Require explicit approval before blinded offline checks sync
                  when you reconnect.
                </Text>
              </View>
              <Switch
                value={reviewChecksBeforeSend}
                onValueChange={onToggleReviewChecksBeforeSend}
                accessibilityLabel="Review checks before sending"
                trackColor={{
                  false: theme.colors.surfaceHighest,
                  true: theme.colors.primary,
                }}
                thumbColor={theme.colors.surfaceLowest}
              />
            </View>

            <View
              style={[
                styles.divider,
                { backgroundColor: theme.colors.borderSubtle },
              ]}
            />

            <Text
              style={[
                theme.typography.labelSmall,
                { color: theme.colors.textTertiary },
              ]}
            >
              Calibrator:{" "}
              {calibratorLoaded
                ? "v12_grpo_q4km dual-branch active (< 1 ms on-device)"
                : "fallback heuristic"}
              {" · "}Privacy Firewall: fail-closed on-device
            </Text>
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
    maxHeight: "90%",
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
  headerTitleCol: {
    flex: 1,
    gap: 2,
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
    paddingBottom: 16,
    gap: 16,
  },
  noticeBox: {
    padding: 12,
  },
  section: {
    gap: 10,
  },
  sectionTitleRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  accelPill: {
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  runtimeRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
  },
  runtimeChip: {
    minHeight: TOUCH_TARGETS.minSize,
    justifyContent: "center",
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderWidth: 1,
  },
  modelCard: {
    padding: 16,
    borderWidth: 1,
    gap: 10,
  },
  modelHeaderRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 8,
  },
  modelBadgesRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 6,
    flex: 1,
  },
  rolePill: {
    paddingHorizontal: 10,
    paddingVertical: 5,
  },
  progressColumn: {
    gap: 6,
  },
  progressTrack: {
    height: 8,
    borderRadius: 999,
    overflow: "hidden",
  },
  progressFill: {
    height: "100%",
  },
  customPathBox: {
    gap: 8,
    marginTop: 4,
  },
  inputField: {
    borderWidth: 1,
    minHeight: TOUCH_TARGETS.comfortableSize,
    paddingHorizontal: 12,
    paddingVertical: 10,
  },
  modelActionsRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    alignItems: "center",
    gap: 8,
    marginTop: 2,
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
  serverBox: {
    padding: 14,
    borderWidth: 1,
    gap: 10,
  },
  divider: {
    height: StyleSheet.hairlineWidth,
  },
  switchRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
  },
  switchTextCol: {
    flex: 1,
    gap: 3,
  },
});
