/**
 * Models & Settings bottom sheet for selecting between in-process `llama.rn`
 * (iOS Metal / Android Vulkan) and `llama-server` HTTP, loading Qwen3-1.7B or
 * Qwen3-4B GGUF weights, and toggling opt-in "Review checks before sending".
 */
import React, { useState } from "react";
import {
  ActivityIndicator,
  Modal,
  Platform,
  ScrollView,
  StyleSheet,
  Switch,
  View,
} from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import * as Clipboard from "expo-clipboard";
import { ModelCatalog, type EngineState } from "../engine/LocalLlmEngine";
import {
  AppButton,
  AppChip,
  AppIconButton,
  AppInput,
  AppText,
  ModalBackdrop,
} from "./primitives";
import { useAppTheme } from "./theme";
import type { ModelItemView, RuntimeMode } from "./types";

export interface ModelsSettingsModalProps {
  visible: boolean;
  runtimeMode: RuntimeMode;
  engineState: EngineState;
  models: readonly ModelItemView[];
  llamaServerUrl: string;
  llamaServerModelId: string;
  serperApiKey: string;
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
  onSerperApiKeyChange: (apiKey: string) => void;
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
  serperApiKey,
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
  onSerperApiKeyChange,
  onToggleReviewChecksBeforeSend,
  onShowFeedback,
}: ModelsSettingsModalProps): React.JSX.Element {
  const theme = useAppTheme();
  const insets = useSafeAreaInsets();
  const [expandedPaths, setExpandedPaths] = useState<Record<string, boolean>>({});
  const [showSerperKey, setShowSerperKey] = useState<boolean>(false);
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
        behavior="padding"
        automaticOffset
      >
        <ModalBackdrop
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
              <AppText variant="headlineSmall" accessibilityRole="header">
                Models &amp; Settings
              </AppText>
              <AppText
                variant="bodySmall"
                color={theme.colors.textSecondary}
                numberOfLines={2}
              >
                {formatActiveEngineSummary(engineState)}
              </AppText>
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
                <AppText variant="bodySmall" color={theme.colors.dangerFg}>
                  {actionError}
                </AppText>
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
                <AppText
                  variant="bodySmall"
                  color={theme.colors.onPrimaryContainer}
                >
                  {actionNotice}
                </AppText>
              </View>
            )}

            {/* Runtime selector */}
            <View style={styles.section}>
              <AppText variant="titleSmall">Local Runtime</AppText>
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
                ).map((item) => (
                  <AppChip
                    key={item.id}
                    label={item.label}
                    onPress={() => onSelectRuntime(item.id)}
                    selected={runtimeMode === item.id}
                    bordered
                    accessibilityRole="radio"
                  />
                ))}
              </View>
            </View>

            {/* On-device model cards */}
            <View style={styles.section}>
              <View style={styles.sectionTitleRow}>
                <AppText variant="titleSmall">On-Device Models</AppText>
                <AppChip
                  label={accelBadge}
                  tone="surface"
                  size="compact"
                  labelColor={theme.colors.textSecondary}
                />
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
                          <AppText
                            variant="labelSmall"
                            color={
                              isFastMobile
                                ? theme.colors.onPrimary
                                : theme.colors.textPrimary
                            }
                          >
                            {roleTag}
                          </AppText>
                        </View>
                      </View>

                      {item.isLoaded && (
                        <AppChip
                          label="Active"
                          tone="verified"
                          size="compact"
                          labelWeight="600"
                        />
                      )}
                    </View>

                    <AppText variant="titleSmall">
                      {item.spec.displayName}
                    </AppText>

                    <AppText
                      variant="labelSmall"
                      color={theme.colors.textSecondary}
                    >
                      {formatSizeGb(item.spec.expectedSizeBytes)} ·{" "}
                      {item.spec.quantization} · Min {item.spec.minFreeRamMb} MB
                      free RAM · Keyless GGUF
                    </AppText>

                    <AppText
                      variant="bodySmall"
                      color={theme.colors.textSecondary}
                    >
                      {item.spec.subtitle}
                    </AppText>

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
                            <AppText
                              variant="labelSmall"
                              color={theme.colors.textSecondary}
                            >
                              Downloading… {Math.round(item.downloadProgress * 100)}%
                            </AppText>
                          </View>
                        )}

                        <View style={styles.modelActionsRow}>
                          {item.isDownloading ? (
                            <AppButton
                              label="Cancel"
                              onPress={() => onCancelDownload(item.spec.id)}
                              variant="outline"
                              accessibilityLabel={`Cancel downloading ${item.spec.displayName}`}
                            />
                          ) : !item.isInstalled ? (
                            <AppButton
                              label={`Download (${formatSizeGb(item.spec.expectedSizeBytes)})`}
                              onPress={() => onDownloadModel(item.spec.id)}
                              variant="primary"
                              accessibilityLabel={`Download ${item.spec.displayName}`}
                            />
                          ) : item.isLoading ? (
                            <ActivityIndicator
                              size="small"
                              color={theme.colors.primary}
                            />
                          ) : item.isLoaded ? (
                            <AppButton
                              label="Unload"
                              onPress={onUnloadModel}
                              variant="outline"
                              accessibilityLabel={`Unload ${item.spec.displayName}`}
                            />
                          ) : (
                            <AppButton
                              label={`Load on ${accelBadge}`}
                              onPress={() => onLoadLocalModel(item.spec.id)}
                              variant="primary"
                              accessibilityLabel={`Load ${item.spec.displayName} on ${accelBadge}`}
                            />
                          )}

                          {item.isInstalled && !item.isDownloading && (
                            <AppButton
                              label="Delete"
                              onPress={() => onDeleteModel(item.spec.id)}
                              variant="outline"
                              textColor={theme.colors.dangerDot}
                              accessibilityLabel={`Delete ${item.spec.displayName}`}
                            />
                          )}

                          <AppButton
                            label={
                              expandedPaths[item.spec.id]
                                ? "Hide path"
                                : "Custom path"
                            }
                            onPress={() =>
                              setExpandedPaths((prev) => ({
                                ...prev,
                                [item.spec.id]: !prev[item.spec.id],
                              }))
                            }
                            variant="outline"
                            textColor={theme.colors.textSecondary}
                            accessibilityLabel={`Toggle custom file path for ${item.spec.displayName}`}
                          />
                        </View>

                        {expandedPaths[item.spec.id] && (
                          <View style={styles.customPathBox}>
                            <AppInput
                              value={item.localPath}
                              onChangeText={(text) =>
                                onUpdateModelPath(item.spec.id, text)
                              }
                              placeholder={`Local path to ${item.spec.fileName}`}
                              accessibilityLabel={`Local GGUF file path for ${item.spec.displayName}`}
                              variant="monoSmall"
                              autoCapitalize="none"
                              autoCorrect={false}
                            />
                            <AppButton
                              label="Copy GGUF URL"
                              onPress={() =>
                                void handleCopyDownloadUrl(item.spec.downloadUrl)
                              }
                              variant="outline"
                              textColor={theme.colors.textSecondary}
                              accessibilityLabel={`Copy GGUF URL for ${item.spec.displayName}`}
                              style={styles.alignStart}
                            />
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
                <AppText variant="titleSmall">
                  llama-server HTTP Connection
                </AppText>
                <AppText variant="bodySmall" color={theme.colors.textSecondary}>
                  Connect to a host llama-server with --reasoning-budget 0. Use
                  http://127.0.0.1:8080/v1 on iOS Simulator or after adb reverse
                  tcp:8080 tcp:8080 on Android.
                </AppText>

                <AppInput
                  value={llamaServerUrl}
                  onChangeText={onLlamaServerUrlChange}
                  placeholder="http://127.0.0.1:8080/v1"
                  accessibilityLabel="llama-server HTTP endpoint URL"
                  variant="monoSmall"
                  autoCapitalize="none"
                  autoCorrect={false}
                  keyboardType="url"
                />

                <View style={styles.runtimeRow}>
                  {ModelCatalog.ALL.map((spec) => {
                    const shortName =
                      spec.id === ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id
                        ? "Qwen3-1.7B"
                        : "Qwen3-4B";
                    return (
                      <AppChip
                        key={spec.id}
                        label={shortName}
                        onPress={() => onSelectLlamaServerModelId(spec.id)}
                        selected={llamaServerModelId === spec.id}
                        bordered
                        accessibilityRole="radio"
                      />
                    );
                  })}
                </View>

                <View style={styles.modelActionsRow}>
                  <AppButton
                    label={
                      isHttpLoading
                        ? "Connecting..."
                        : isHttpConnected
                          ? "Reconnect llama-server"
                          : "Connect llama-server"
                    }
                    onPress={onConnectLlamaServer}
                    disabled={isHttpLoading}
                    variant="primary"
                    accessibilityLabel={
                      isHttpConnected ? "Reconnect llama-server" : "Connect llama-server"
                    }
                  />
                  <AppButton
                    label="Disconnect"
                    onPress={onUnloadModel}
                    variant="outline"
                    accessibilityLabel="Disconnect llama-server"
                  />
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
                <AppText variant="titleSmall">
                  Review checks before sending
                </AppText>
                <AppText variant="bodySmall" color={theme.colors.textSecondary}>
                  Require explicit approval before blinded offline checks sync
                  when you reconnect.
                </AppText>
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

            {/* Optional BYOK Serper Google Search API Key (stored locally on-device) */}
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
              <AppText variant="titleSmall">
                Google Search API Key (Serper · Optional)
              </AppText>
              <AppText variant="bodySmall" color={theme.colors.textSecondary}>
                {serperApiKey.trim().length > 0
                  ? "Active – blinded queries search Google directly via Serper.dev (stored locally on your phone)."
                  : "Paste a Serper.dev API key for live Google Search + Answer Box results directly from your phone. Leave blank to use keyless DuckDuckGo fallback."}
              </AppText>
              <AppInput
                value={serperApiKey}
                onChangeText={onSerperApiKeyChange}
                placeholder="Paste Serper API key"
                accessibilityLabel="Optional Serper Google Search API key"
                variant="monoSmall"
                autoCapitalize="none"
                autoCorrect={false}
                secureTextEntry={!showSerperKey}
              />
              <View style={styles.modelActionsRow}>
                <AppButton
                  label={showSerperKey ? "Hide key" : "Show key"}
                  onPress={() => setShowSerperKey((prev) => !prev)}
                  variant="outline"
                />
                {serperApiKey.trim().length > 0 && (
                  <AppButton
                    label="Clear"
                    onPress={() => onSerperApiKeyChange("")}
                    variant="ghost"
                  />
                )}
              </View>
            </View>

            <View
              style={[
                styles.divider,
                { backgroundColor: theme.colors.borderSubtle },
              ]}
            />

            <AppText variant="labelSmall" color={theme.colors.textTertiary}>
              Calibrator:{" "}
              {calibratorLoaded
                ? "v30_1_7b_grpo_q4km active (< 1 ms on-device)"
                : "fallback heuristic"}
              {" · "}Privacy Firewall: fail-closed on-device
            </AppText>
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
  runtimeRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    gap: 8,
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
  alignStart: {
    alignSelf: "flex-start",
  },
  modelActionsRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    alignItems: "center",
    gap: 8,
    marginTop: 2,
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
