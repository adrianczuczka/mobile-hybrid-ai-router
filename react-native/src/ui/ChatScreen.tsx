/**
 * Main Offline-First chat screen for iOS and Android.
 *
 * Coordinates bundled `v30_1_7b_grpo_q4km` dual-branch calibration, persistent SQLite
 * offline draft queuing, NetInfo reconnect background sync (respecting opt-in
 * "Review checks before sending" and avoiding infinite `no_results` retry loops),
 * and progressive-disclosure UI matching Material 3 Android H1.3 UX.
 */
import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AppState,
  FlatList,
  PermissionsAndroid,
  Platform,
  ScrollView,
  StyleSheet,
  TextInput,
  View,
} from "react-native";
import { useReanimatedKeyboardAnimation } from "react-native-keyboard-controller";
import Animated, { useAnimatedStyle } from "react-native-reanimated";
import { SafeAreaView, useSafeAreaInsets } from "react-native-safe-area-context";
import NetInfo, { type NetInfoState } from "@react-native-community/netinfo";
import { Directory, DownloadTask, File, Paths } from "expo-file-system";
import * as SQLite from "expo-sqlite";
import {
  OfflineUncertaintyCalibrator,
  type CalibratorWeightsConfig,
} from "@hybrid-edge-ai/offline-first-core";
import calibratorWeightsJson from "../../../shared/offline_first/v30_1_7b_grpo_q4km_calibrator.json";
import appConfigJson from "../../app.json";
import { OfflineFirstCoordinator } from "../coordinator/OfflineFirstCoordinator";
import {
  BackgroundModelDownloader,
  type BackgroundDownloadCallbacks,
} from "../engine/BackgroundModelDownloader";
import {
  LlamaRnLocalLlmEngine,
  ModelCatalog,
  OpenAiCompatLocalLlmEngine,
  validateDownloadedModelFile,
  type ChatHistoryMessage,
  type EngineState,
} from "../engine/LocalLlmEngine";
import {
  LiveOfflineCheckSearchGateway,
  resolveSearchBackendUrl,
} from "../search/OfflineCheckSearchGateway";
import {
  ExpoSqliteOfflineDraftStore,
  type ExpoSqliteDatabaseLike,
  type OfflineDraftRecord,
} from "../storage/OfflineDraftStore";
import { ModelsSettingsModal } from "./ModelsSettingsModal";
import { AppButton, AppChip, AppIconButton, AppText } from "./primitives";
import { TurnCard } from "./TurnCard";
import { TOUCH_TARGETS, useAppTheme } from "./theme";
import {
  buildBoundedConversationHistory,
  toChatTurnView,
  type ChatTurnView,
  type ModelItemView,
  type RuntimeMode,
} from "./types";

const QUICK_SUGGESTIONS: ReadonlyArray<{ label: string; prompt: string }> = [
  {
    label: "Private reply + live rate",
    prompt:
      "Draft a concise reply to Sarah Chen at Acme Robotics (account IBAN DE89 3704 0044 0532 0130 00) confirming our Q3 budget and quoting today's European Central Bank deposit facility rate.",
  },
  {
    label: "Fact-check Python 3.14",
    prompt:
      "Write a brief update for our engineering team explaining that Python 3.14 removed the GIL completely by default and listing two things to verify before upgrading.",
  },
  {
    label: "Summarize notes",
    prompt:
      "Summarize this short meeting note into two bullets: Team finished API tests early and deferred dark mode to next sprint.",
  },
];

const DEFAULT_LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1";

function getModelsDir(): Directory {
  return new Directory(Paths.document, "models");
}

function getModelsDirUri(): string {
  const uri = getModelsDir().uri;
  return uri.endsWith("/") ? uri : `${uri}/`;
}

function safeDeleteFileUri(uri: string): void {
  try {
    const f = new File(uri);
    if (f.exists) {
      f.delete();
    }
  } catch {
    // Ignore missing or unreadable file.
  }
}

function getExistingFileSize(uri: string): number | null {
  try {
    const f = new File(uri);
    if (!f.exists) return null;
    const info = f.info();
    return info.exists && typeof info.size === "number" ? info.size : null;
  } catch {
    return null;
  }
}

function createTurnId(): string {
  return `turn_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function isRecordPendingSync(record: OfflineDraftRecord): boolean {
  if (record.reconciliation !== null) return false;
  return record.checks.some(
    (c) => c.allowedByPrivacyGate && c.status === "pending",
  );
}

function hasOnlyUnreconciledChecks(record: OfflineDraftRecord): boolean {
  return record.reconciliation === null && record.checks.length > 0;
}

function createBundledCalibrator(): OfflineUncertaintyCalibrator | null {
  try {
    return new OfflineUncertaintyCalibrator(
      calibratorWeightsJson as CalibratorWeightsConfig,
    );
  } catch {
    return null;
  }
}

export function ChatScreen(): React.JSX.Element {
  const theme = useAppTheme();

  const calibratorRef = useRef<OfflineUncertaintyCalibrator | null>(null);
  if (calibratorRef.current === null) {
    calibratorRef.current = createBundledCalibrator();
  }

  const queueStoreRef = useRef<ExpoSqliteOfflineDraftStore | null>(null);
  if (queueStoreRef.current === null) {
    queueStoreRef.current = new ExpoSqliteOfflineDraftStore(async () => {
      const db = await SQLite.openDatabaseAsync(
        ExpoSqliteOfflineDraftStore.DB_NAME,
      );
      return db as unknown as ExpoSqliteDatabaseLike;
    });
  }

  const llamaRnEngineRef = useRef<LlamaRnLocalLlmEngine | null>(null);
  if (llamaRnEngineRef.current === null) {
    llamaRnEngineRef.current = new LlamaRnLocalLlmEngine();
  }

  const httpEngineRef = useRef<OpenAiCompatLocalLlmEngine | null>(null);
  if (httpEngineRef.current === null) {
    httpEngineRef.current = new OpenAiCompatLocalLlmEngine();
  }

  const defaultSearchBackendUrl =
    resolveSearchBackendUrl(
      process.env.EXPO_PUBLIC_SEARCH_BACKEND_URL,
      appConfigJson?.expo?.extra?.defaultSearchBackendUrl,
    ) ?? "";

  const searchBackendUrlRef = useRef<string>("");

  const coordinatorRef = useRef<OfflineFirstCoordinator | null>(null);
  if (coordinatorRef.current === null) {
    coordinatorRef.current = new OfflineFirstCoordinator({
      localLlmEngine: llamaRnEngineRef.current,
      queueRepository: queueStoreRef.current,
      searchClient: new LiveOfflineCheckSearchGateway({
        backendSearchUrlProvider: () =>
          resolveSearchBackendUrl(
            searchBackendUrlRef.current,
            defaultSearchBackendUrl,
          ),
      }),
      calibratorProvider: () => calibratorRef.current,
      enablePrivacyQueryRewrite: true,
    });
  }

  const backgroundDownloaderRef = useRef<BackgroundModelDownloader | null>(null);
  if (backgroundDownloaderRef.current === null) {
    const modelsDirUri = getModelsDirUri();
    backgroundDownloaderRef.current = new BackgroundModelDownloader({
      modelsDirUri,
      fileOps: {
        ensureDir: async (dirUri) => {
          new Directory(dirUri).create({ intermediates: true, idempotent: true });
        },
        getFileSize: async (fileUri) => getExistingFileSize(fileUri),
        deleteIfExists: async (fileUri) => {
          safeDeleteFileUri(fileUri);
        },
        moveFile: async (fromUri, toUri) => {
          await new File(fromUri).move(new File(toUri));
        },
      },
    });
  }

  const listRef = useRef<FlatList<ChatTurnView> | null>(null);
  const autoSyncAttemptedRef = useRef<Set<string>>(new Set());
  const syncingTurnIdsRef = useRef<Set<string>>(new Set());
  const wasOnlineRef = useRef<boolean>(false);

  const [runtimeMode, setRuntimeMode] = useState<RuntimeMode>("llama_rn");
  const [engineState, setEngineState] = useState<EngineState>({
    kind: "unloaded",
  });
  const [isOnline, setIsOnline] = useState<boolean>(true);
  const [turns, setTurns] = useState<ChatTurnView[]>([]);
  const [promptInput, setPromptInput] = useState<string>("");
  const [isQueryRunning, setIsQueryRunning] = useState<boolean>(false);
  const [queuedOfflineDraftCount, setQueuedOfflineDraftCount] =
    useState<number>(0);

  const [settingsOpen, setSettingsOpen] = useState<boolean>(false);
  const [reviewChecksBeforeSend, setReviewChecksBeforeSend] =
    useState<boolean>(false);
  const [llamaServerUrl, setLlamaServerUrl] = useState<string>(
    DEFAULT_LLAMA_SERVER_URL,
  );
  const [llamaServerModelId, setLlamaServerModelId] = useState<string>(
    ModelCatalog.DEFAULT.id,
  );
  const [searchBackendUrl, setSearchBackendUrl] = useState<string>("");
  searchBackendUrlRef.current = searchBackendUrl;
  const [modelPaths, setModelPaths] = useState<Record<string, string>>(() => {
    const baseDir = getModelsDirUri();
    return {
      [ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.id]:
        `${baseDir}${ModelCatalog.OFFLINE_FIRST_QWEN3_1_7B_Q4KM.fileName}`,
      [ModelCatalog.OFFLINE_FIRST_QWEN3_4B_Q4KM.id]:
        `${baseDir}${ModelCatalog.OFFLINE_FIRST_QWEN3_4B_Q4KM.fileName}`,
    };
  });
  const [installedModels, setInstalledModels] = useState<Record<string, boolean>>({});
  const [downloadProgressMap, setDownloadProgressMap] = useState<Record<string, number>>({});
  const activeDownloadsRef = useRef<Record<string, DownloadTask>>({});
  const [modelActionError, setModelActionError] = useState<string | null>(null);
  const [modelActionNotice, setModelActionNotice] = useState<string | null>(
    null,
  );
  const [feedbackToast, setFeedbackToast] = useState<string | null>(null);

  const isOnlineRef = useRef(isOnline);
  isOnlineRef.current = isOnline;
  const reviewBeforeSendRef = useRef(reviewChecksBeforeSend);
  reviewBeforeSendRef.current = reviewChecksBeforeSend;
  const engineStateRef = useRef(engineState);
  engineStateRef.current = engineState;
  const turnsRef = useRef<ChatTurnView[]>(turns);
  turnsRef.current = turns;

  const showFeedback = useCallback((message: string): void => {
    setFeedbackToast(message);
  }, []);

  useEffect(() => {
    if (!feedbackToast) return;
    const timer = setTimeout(() => setFeedbackToast(null), 2_200);
    return () => clearTimeout(timer);
  }, [feedbackToast]);

  const refreshQueuedDraftCount = useCallback(async (): Promise<void> => {
    const store = queueStoreRef.current;
    if (!store) return;
    try {
      const records = await store.listDrafts(100);
      const savedCount = records.filter(hasOnlyUnreconciledChecks).length;
      setQueuedOfflineDraftCount(savedCount);
    } catch {
      // Non-fatal if SQLite is unavailable in a preview environment.
    }
  }, []);

  // Subscribe to the active local engine's state changes
  useEffect(() => {
    const activeEngine =
      runtimeMode === "llama_rn"
        ? llamaRnEngineRef.current!
        : httpEngineRef.current!;
    coordinatorRef.current!.setLocalLlmEngine(activeEngine);
    setEngineState(activeEngine.getState());
    return activeEngine.subscribe((next) => {
      setEngineState(next);
    });
  }, [runtimeMode]);

  const refreshInstalledModels = useCallback(async (): Promise<void> => {
    const next: Record<string, boolean> = {};
    const baseDir = getModelsDirUri();
    for (const spec of ModelCatalog.ALL) {
      const defaultUri = `${baseDir}${spec.fileName}`;
      const targetUri = modelPaths[spec.id] ?? defaultUri;
      try {
        const sizeBytes = getExistingFileSize(targetUri);
        if (sizeBytes === null) {
          next[spec.id] = false;
          continue;
        }
        const check = validateDownloadedModelFile({
          sizeBytes,
          expectedSizeBytes: spec.expectedSizeBytes,
        });
        if (!check.ok && targetUri === defaultUri) {
          // Clean up truncated or HTTP error-body files left in app storage.
          safeDeleteFileUri(targetUri);
          next[spec.id] = false;
          continue;
        }
        next[spec.id] = check.ok;
      } catch {
        next[spec.id] = false;
      }
    }
    setInstalledModels(next);
  }, [modelPaths]);

  const bgDownloadCallbacks = useMemo<BackgroundDownloadCallbacks>(
    () => ({
      onProgress: (modelId, fraction) => {
        setDownloadProgressMap((prev) => ({ ...prev, [modelId]: fraction }));
      },
      onComplete: (modelId, finalUri) => {
        const spec = ModelCatalog.findById(modelId);
        setModelPaths((prev) => ({ ...prev, [modelId]: finalUri }));
        setInstalledModels((prev) => ({ ...prev, [modelId]: true }));
        setDownloadProgressMap((prev) => {
          const copy = { ...prev };
          delete copy[modelId];
          return copy;
        });
        setModelActionError(null);
        setModelActionNotice(
          `Downloaded ${spec?.displayName ?? modelId}. Tap Load to start.`,
        );
      },
      onError: (modelId, message) => {
        setDownloadProgressMap((prev) => {
          const copy = { ...prev };
          delete copy[modelId];
          return copy;
        });
        setModelActionError(message);
        setModelActionNotice(null);
      },
      onCancelled: (modelId) => {
        setDownloadProgressMap((prev) => {
          const copy = { ...prev };
          delete copy[modelId];
          return copy;
        });
        setModelActionNotice("Download cancelled.");
      },
    }),
    [],
  );

  // Initial saved-draft count, installed GGUF check, and OS background download re-attachment
  useEffect(() => {
    void refreshQueuedDraftCount();
    void refreshInstalledModels();
    void backgroundDownloaderRef.current?.reattachExistingDownloads(
      bgDownloadCallbacks,
    );

    const sub = AppState.addEventListener("change", (nextState) => {
      if (nextState === "active") {
        void backgroundDownloaderRef.current?.reattachExistingDownloads(
          bgDownloadCallbacks,
        );
        void refreshInstalledModels();
      }
    });
    return () => sub.remove();
  }, [bgDownloadCallbacks, refreshQueuedDraftCount, refreshInstalledModels]);

  // Core sync/reconcile runner for a single turn
  const syncTurn = useCallback(
    async (
      turnId: string,
      manualOverrides: Record<string, string> = {},
      options: {
        background?: boolean;
        editedQueries?: Record<string, string>;
        conversationHistory?: readonly ChatHistoryMessage[];
      } = {},
    ): Promise<void> => {
      const coordinator = coordinatorRef.current;
      if (!coordinator || syncingTurnIdsRef.current.has(turnId)) return;

      syncingTurnIdsRef.current.add(turnId);
      setTurns((prev) =>
        prev.map((t) =>
          t.id === turnId && t.offlineFirst
            ? {
                ...t,
                errorMessage: null,
                streamingStage: "Checking live facts...",
                offlineFirst: {
                  ...t.offlineFirst,
                  isSyncing: true,
                  isAwaitingApproval: false,
                },
              }
            : t,
        ),
      );

      try {
        const result = await coordinator.syncAndReconcile({
          turnId,
          isOnline: isOnlineRef.current,
          conversationHistory: options.conversationHistory,
          manualFactOverrides: manualOverrides,
          editedQueries: options.editedQueries,
          onStage: (stage) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId ? { ...t, streamingStage: stage } : t,
              ),
            );
          },
          onPartialReconciled: (partial) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId
                  ? {
                      ...t,
                      offlineFirst: t.offlineFirst
                        ? { ...t.offlineFirst, reconciledMarkdown: partial }
                        : t.offlineFirst,
                    }
                  : t,
              ),
            );
          },
        });

        const updatedTurn = toChatTurnView(result, {
          isAwaitingApproval: false,
        });
        setTurns((prev) => {
          const exists = prev.some((t) => t.id === turnId);
          return exists
            ? prev.map((t) => (t.id === turnId ? updatedTurn : t))
            : [...prev, updatedTurn];
        });
        await refreshQueuedDraftCount();
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId
              ? {
                  ...t,
                  streamingStage: null,
                  errorMessage: options.background ? t.errorMessage : msg,
                  offlineFirst: t.offlineFirst
                    ? { ...t.offlineFirst, isSyncing: false }
                    : null,
                }
              : t,
          ),
        );
      } finally {
        syncingTurnIdsRef.current.delete(turnId);
      }
    },
    [refreshQueuedDraftCount],
  );

  // Async background sync over queued SQLite drafts when online
  const runBackgroundSyncSweep = useCallback(async (): Promise<void> => {
    const store = queueStoreRef.current;
    if (!store || !isOnlineRef.current) return;

    const currentEngine = engineStateRef.current;
    const isEngineReady = currentEngine.kind === "ready";

    let records: OfflineDraftRecord[];
    try {
      records = await store.listDrafts(50);
    } catch {
      return;
    }

    const pendingRecords = records.filter(isRecordPendingSync);
    if (pendingRecords.length === 0) return;

    if (reviewBeforeSendRef.current) {
      // Honor opt-in "Review checks before sending" – never auto-send blinded queries.
      const pendingIds = new Set(pendingRecords.map((r) => r.turnId));
      setTurns((prev) =>
        prev.map((t) =>
          pendingIds.has(t.id) && t.offlineFirst && !t.offlineFirst.isReconciled
            ? {
                ...t,
                offlineFirst: {
                  ...t.offlineFirst,
                  isAwaitingApproval: true,
                },
              }
            : t,
        ),
      );
      return;
    }

    if (!isEngineReady) return;

    for (const rec of pendingRecords) {
      if (!isOnlineRef.current || reviewBeforeSendRef.current) break;
      if (autoSyncAttemptedRef.current.has(rec.turnId)) continue;
      // Avoid infinite retry loops when all allowed checks already returned `no_results`.
      const allowedChecks = rec.checks.filter((c) => c.allowedByPrivacyGate);
      if (
        allowedChecks.length === 0 ||
        allowedChecks.every((c) => c.status === "no_results")
      ) {
        continue;
      }
      autoSyncAttemptedRef.current.add(rec.turnId);
      await syncTurn(rec.turnId, {}, { background: true });
    }
  }, [syncTurn]);

  // NetInfo reconnect listener for async background sync
  useEffect(() => {
    const applyNetState = (state: NetInfoState): void => {
      const onlineNow = Boolean(
        state.isConnected && state.isInternetReachable !== false,
      );
      const reconnected = !wasOnlineRef.current && onlineNow;
      wasOnlineRef.current = onlineNow;
      setIsOnline(onlineNow);
      if (reconnected) {
        void runBackgroundSyncSweep();
      }
    };

    void NetInfo.fetch().then(applyNetState).catch(() => {});
    const unsubscribe = NetInfo.addEventListener(applyNetState);
    return () => unsubscribe();
  }, [runBackgroundSyncSweep]);

  // Trigger a sweep once a local model finishes loading while online
  useEffect(() => {
    if (engineState.kind === "ready" && isOnline) {
      void runBackgroundSyncSweep();
    }
  }, [engineState.kind, isOnline, runBackgroundSyncSweep]);

  const handleToggleReviewChecksBeforeSend = useCallback((enabled: boolean): void => {
    setReviewChecksBeforeSend(enabled);
    setTurns((prev) =>
      prev.map((t) => {
        if (!t.offlineFirst || t.offlineFirst.isReconciled) return t;
        const hasAllowedPending = t.offlineFirst.checks.some(
          (c) => c.allowedByPrivacyGate && c.status === "pending",
        );
        return {
          ...t,
          offlineFirst: {
            ...t.offlineFirst,
            isAwaitingApproval: enabled && hasAllowedPending,
          },
        };
      }),
    );
  }, []);

  const submitPrompt = useCallback(
    async (
      overridePrompt?: string,
      priorTurnsOverride?: readonly ChatTurnView[],
    ): Promise<void> => {
      const text = (overridePrompt ?? promptInput).trim();
      if (!text || isQueryRunning) return;

      const coordinator = coordinatorRef.current;
      if (!coordinator) return;

      const conversationHistory = buildBoundedConversationHistory(
        priorTurnsOverride ?? turnsRef.current,
      );

      if (overridePrompt === undefined) {
        setPromptInput("");
      }

      const turnId = createTurnId();
      const placeholderTurn: ChatTurnView = {
        id: turnId,
        prompt: text,
        answer: "",
        streamingStage: "Reading prompt on-device...",
        isStreaming: true,
        errorMessage: null,
        warnings: [],
        citations: [],
        offlineFirst: null,
        ttftMs: null,
        decodeTokensPerSec: null,
        draftLatencyMs: null,
        reconcileLatencyMs: null,
      };

      setTurns((prev) => [...prev, placeholderTurn]);
      setIsQueryRunning(true);

      try {
        const onlineDirect = isOnlineRef.current && !reviewBeforeSendRef.current;
        const currentEngineState = engineStateRef.current;
        const activeModelSpec =
          currentEngineState.kind === "ready" || currentEngineState.kind === "generating"
            ? ModelCatalog.findById(currentEngineState.modelId)
            : undefined;
        const planFirst = activeModelSpec?.draftSchemaOrder === "plan_first";

        const result = await coordinator.draftOffline({
          turnId,
          userPrompt: text,
          conversationHistory,
          planFirst,
          earlyExitIfChecksNeeded: onlineDirect,
          draftedOffline: !onlineDirect,
          onStage: (stage) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId ? { ...t, streamingStage: stage } : t,
              ),
            );
          },
          onPartialDraft: (partial) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === turnId ? { ...t, answer: partial } : t,
              ),
            );
          },
        });

        const willAutoSync =
          onlineDirect && isRecordPendingSync(result.record);
        const rawView = toChatTurnView(result, {
          isAwaitingApproval: reviewBeforeSendRef.current,
        });
        const view: ChatTurnView =
          willAutoSync && rawView.offlineFirst
            ? {
                ...rawView,
                streamingStage: "Searching online...",
                offlineFirst: {
                  ...rawView.offlineFirst,
                  isSyncing: true,
                },
              }
            : rawView;
        setTurns((prev) => prev.map((t) => (t.id === turnId ? view : t)));
        await refreshQueuedDraftCount();

        // If online and auto-sync is permitted, kick off async verification immediately.
        if (willAutoSync) {
          autoSyncAttemptedRef.current.add(turnId);
          void syncTurn(
            turnId,
            {},
            { background: true, conversationHistory },
          );
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId
              ? {
                  ...t,
                  isStreaming: false,
                  streamingStage: null,
                  errorMessage: msg,
                }
              : t,
          ),
        );
      } finally {
        setIsQueryRunning(false);
      }
    },
    [isQueryRunning, promptInput, refreshQueuedDraftCount, syncTurn],
  );

  const handleCancelQuery = useCallback((): void => {
    const engine = coordinatorRef.current?.getLocalLlmEngine();
    if (engine) {
      void engine.cancelActiveGeneration();
    }
  }, []);

  const handleNewChat = useCallback((): void => {
    // Preserve persisted SQLite offline drafts – only clear visible conversation turns.
    setTurns([]);
    setPromptInput("");
    void refreshQueuedDraftCount();
  }, [refreshQueuedDraftCount]);

  const handleOpenSavedDrafts = useCallback(async (): Promise<void> => {
    const coordinator = coordinatorRef.current;
    if (!coordinator) return;
    try {
      const persisted = await coordinator.loadPersistedDrafts(25);
      const views = persisted.map((res) =>
        toChatTurnView(res, { isAwaitingApproval: reviewBeforeSendRef.current }),
      );
      setTurns(views);
      await refreshQueuedDraftCount();
    } catch (err) {
      showFeedback(
        err instanceof Error ? err.message : "Failed to load saved drafts",
      );
    }
  }, [refreshQueuedDraftCount, showFeedback]);

  const handleApproveOfflineSync = useCallback(
    (turnId: string): void => {
      autoSyncAttemptedRef.current.add(turnId);
      void syncTurn(turnId, {}, { background: false });
    },
    [syncTurn],
  );

  const handleRetrySync = useCallback(
    (turnId: string): void => {
      autoSyncAttemptedRef.current.delete(turnId);
      void syncTurn(turnId, {}, { background: false });
    },
    [syncTurn],
  );

  const handleSyncWithOverrides = useCallback(
    (
      turnId: string,
      manualOverrides: Record<string, string>,
      editedQueries?: Record<string, string>,
    ): void => {
      void syncTurn(turnId, manualOverrides, {
        background: false,
        editedQueries,
      });
    },
    [syncTurn],
  );

  const handleRegenerateTurn = useCallback(
    async (turnId: string): Promise<void> => {
      const currentTurns = turnsRef.current;
      const targetIndex = currentTurns.findIndex((t) => t.id === turnId);
      if (targetIndex < 0) return;
      const target = currentTurns[targetIndex];
      const priorTurns = currentTurns.slice(0, targetIndex);
      autoSyncAttemptedRef.current.delete(turnId);
      setTurns((prev) => prev.filter((t) => t.id !== turnId));
      await coordinatorRef.current?.deleteDraft(turnId).catch(() => {});
      await refreshQueuedDraftCount();
      await submitPrompt(target.prompt, priorTurns);
    },
    [refreshQueuedDraftCount, submitPrompt],
  );

  const handleDeleteTurn = useCallback(
    async (turnId: string): Promise<void> => {
      autoSyncAttemptedRef.current.delete(turnId);
      setTurns((prev) => prev.filter((t) => t.id !== turnId));
      await coordinatorRef.current?.deleteDraft(turnId).catch(() => {});
      await refreshQueuedDraftCount();
    },
    [refreshQueuedDraftCount],
  );

  const handleSelectRuntime = useCallback((nextRuntime: RuntimeMode): void => {
    setModelActionError(null);
    setModelActionNotice(null);
    setRuntimeMode(nextRuntime);
  }, []);

  const handleUpdateModelPath = useCallback(
    (modelId: string, path: string): void => {
      setModelPaths((prev) => ({ ...prev, [modelId]: path }));
    },
    [],
  );

  const handleDownloadModel = useCallback(
    async (modelId: string): Promise<void> => {
      const spec = ModelCatalog.findById(modelId);
      if (!spec) return;
      if (
        activeDownloadsRef.current[modelId] ||
        backgroundDownloaderRef.current?.isDownloading(modelId)
      ) {
        return;
      }

      setModelActionError(null);
      setDownloadProgressMap((prev) => ({ ...prev, [modelId]: 0 }));

      // Prefer OS-managed background download (Android UIDT / foreground service, iOS NSURLSession)
      // so large GGUF transfers continue while the app is backgrounded or the phone is locked.
      if (backgroundDownloaderRef.current) {
        if (
          Platform.OS === "android" &&
          typeof Platform.Version === "number" &&
          Platform.Version >= 33
        ) {
          try {
            await PermissionsAndroid.request(
              PermissionsAndroid.PERMISSIONS.POST_NOTIFICATIONS,
            );
          } catch {
            // Notification permission is optional; download still runs in background.
          }
        }
        try {
          const startedNative = await backgroundDownloaderRef.current.startDownload(
            spec,
            bgDownloadCallbacks,
          );
          if (startedNative) {
            setModelActionNotice(
              `Downloading ${spec.displayName} in the background. You can switch apps or lock your phone.`,
            );
            return;
          }
        } catch {
          // Fall through cleanly to expo-file-system if the native module is unlinked.
        }
      }

      const modelsDir = getModelsDir();
      const destUri = `${getModelsDirUri()}${spec.fileName}`;
      const partUri = `${destUri}.part`;
      setModelActionNotice(`Downloading ${spec.displayName}...`);

      try {
        modelsDir.create({ intermediates: true, idempotent: true });
        safeDeleteFileUri(partUri);
        const task = new DownloadTask(spec.downloadUrl, new File(partUri), {
          onProgress: (progress) => {
            const total =
              progress.totalBytes > 0
                ? progress.totalBytes
                : spec.expectedSizeBytes;
            const frac = Math.min(1, Math.max(0, progress.bytesWritten / total));
            setDownloadProgressMap((prev) => ({ ...prev, [modelId]: frac }));
          },
        });
        activeDownloadsRef.current[modelId] = task;
        const downloadedFile = await task.downloadAsync();
        if (!downloadedFile) {
          throw new Error("Download was paused before completion.");
        }
        const sizeBytes = getExistingFileSize(downloadedFile.uri) ?? 0;
        const validation = validateDownloadedModelFile({
          sizeBytes,
          expectedSizeBytes: spec.expectedSizeBytes,
        });
        if (!validation.ok) {
          safeDeleteFileUri(partUri);
          throw new Error(validation.reason);
        }
        safeDeleteFileUri(destUri);
        await downloadedFile.move(new File(destUri));
        setModelPaths((prev) => ({ ...prev, [modelId]: destUri }));
        setInstalledModels((prev) => ({ ...prev, [modelId]: true }));
        setModelActionNotice(`Downloaded ${spec.displayName}. Tap Load to start.`);
      } catch (err) {
        safeDeleteFileUri(partUri);
        setModelActionError(err instanceof Error ? err.message : String(err));
        setModelActionNotice(null);
      } finally {
        delete activeDownloadsRef.current[modelId];
        setDownloadProgressMap((prev) => {
          const copy = { ...prev };
          delete copy[modelId];
          return copy;
        });
      }
    },
    [bgDownloadCallbacks],
  );

  const handleCancelDownload = useCallback(async (modelId: string): Promise<void> => {
    const stoppedNative =
      (await backgroundDownloaderRef.current?.cancelDownload(modelId)) ?? false;
    const task = activeDownloadsRef.current[modelId];
    if (task) {
      try {
        task.cancel();
      } catch {
        // Ignore if task already ended.
      }
      delete activeDownloadsRef.current[modelId];
    }
    setDownloadProgressMap((prev) => {
      const copy = { ...prev };
      delete copy[modelId];
      return copy;
    });
    setModelActionNotice(stoppedNative ? "Download cancelled." : "Download cancelled.");
  }, []);

  const handleDeleteModel = useCallback(
    async (modelId: string): Promise<void> => {
      const spec = ModelCatalog.findById(modelId);
      if (!spec) return;
      if (
        (engineState.kind === "ready" || engineState.kind === "generating") &&
        engineState.modelId === modelId
      ) {
        await coordinatorRef.current?.getLocalLlmEngine().unload();
      }
      const targetUri = modelPaths[modelId] ?? `${getModelsDirUri()}${spec.fileName}`;
      safeDeleteFileUri(targetUri);
      setInstalledModels((prev) => ({ ...prev, [modelId]: false }));
      setModelActionNotice(`Deleted ${spec.displayName}.`);
    },
    [engineState, modelPaths],
  );

  const handleLoadLocalModel = useCallback(
    async (modelId: string): Promise<void> => {
      const spec = ModelCatalog.findById(modelId);
      if (!spec) return;
      const engine = llamaRnEngineRef.current;
      if (!engine) return;

      setModelActionError(null);
      setModelActionNotice(null);
      const rawPath = (modelPaths[modelId] ?? spec.fileName).trim();
      const targetUri = rawPath.startsWith("file://") ? rawPath : `file://${rawPath}`;
      const localPath = rawPath.replace(/^file:\/\//, "");

      try {
        const sizeBytes = getExistingFileSize(targetUri);
        if (sizeBytes === null) {
          throw new Error(
            `Model file not found at ${localPath}. Download the model or check the custom path.`,
          );
        }
        const minReasonableBytes = 10 * 1024 * 1024;
        if (sizeBytes < minReasonableBytes) {
          throw new Error(
            `Model file is incomplete or corrupted (${(sizeBytes / 1024).toFixed(1)} KB). Tap Delete and download again.`,
          );
        }
        await engine.loadModel({
          modelId: spec.id,
          modelPath: localPath,
          preferredBackend: Platform.OS === "ios" ? "metal" : "vulkan",
          fallbackToCpu: true,
          nGpuLayers: spec.recommendedGpuLayers,
          nCtx: spec.recommendedMaxTokens,
        });
        setModelActionNotice(`Loaded ${spec.displayName}.`);
      } catch (err) {
        setModelActionError(err instanceof Error ? err.message : String(err));
      }
    },
    [modelPaths],
  );

  const handleConnectLlamaServer = useCallback(async (): Promise<void> => {
    const engine = httpEngineRef.current;
    if (!engine) return;
    setModelActionError(null);
    setModelActionNotice(null);
    try {
      await engine.loadModel({
        modelId: llamaServerModelId,
        modelPath: llamaServerUrl,
        preferredBackend: "http",
      });
      setModelActionNotice(`Connected to llama-server (${llamaServerUrl}).`);
    } catch (err) {
      setModelActionError(err instanceof Error ? err.message : String(err));
    }
  }, [llamaServerModelId, llamaServerUrl]);

  const handleUnloadModel = useCallback(async (): Promise<void> => {
    setModelActionError(null);
    setModelActionNotice(null);
    const activeEngine = coordinatorRef.current?.getLocalLlmEngine();
    if (activeEngine) {
      await activeEngine.unload();
      setModelActionNotice("Model unloaded.");
    }
  }, []);

  const isLocalLoaded =
    engineState.kind === "ready" || engineState.kind === "generating";

  const modelItems: ModelItemView[] = useMemo(
    () =>
      ModelCatalog.ALL.map((spec) => {
        const progress = downloadProgressMap[spec.id];
        return {
          spec,
          localPath: modelPaths[spec.id] ?? spec.fileName,
          isInstalled: Boolean(installedModels[spec.id]),
          isDownloading: progress !== undefined,
          downloadProgress: progress ?? null,
          isLoaded:
            (engineState.kind === "ready" || engineState.kind === "generating") &&
            engineState.modelId === spec.id,
          isLoading:
            engineState.kind === "loading" && engineState.modelId === spec.id,
        };
      }),
    [downloadProgressMap, engineState, installedModels, modelPaths],
  );

  const insets = useSafeAreaInsets();
  const { height: keyboardHeight } = useReanimatedKeyboardAnimation();
  const keyboardSpacerStyle = useAnimatedStyle(
    () => ({
      height: Math.max(insets.bottom, Math.abs(keyboardHeight.value)),
    }),
    [insets.bottom],
  );

  const connectivityDotColor = isOnline
    ? theme.colors.verifiedDot
    : theme.colors.pendingDot;

  return (
    <SafeAreaView
      style={[styles.safeRoot, { backgroundColor: theme.colors.background }]}
      edges={["top", "left", "right"]}
    >
      {/* Calm minimal top bar */}
      <View
        style={[
          styles.topBar,
          { backgroundColor: theme.colors.background },
        ]}
      >
        <AppText variant="titleMedium" numberOfLines={1} accessibilityRole="header">
          Offline-First
        </AppText>

        <View style={styles.topActions}>
          {/* Quiet connectivity dot – shows "Offline" label only when offline */}
          <View
            accessibilityLabel={isOnline ? "Online" : "Offline"}
            style={[
              styles.connectivityPill,
              {
                backgroundColor: isOnline
                  ? "transparent"
                  : theme.colors.surfaceHigh,
                borderRadius: theme.radii.pill,
              },
            ]}
          >
            <View
              style={[
                styles.connectivityDot,
                { backgroundColor: connectivityDotColor },
              ]}
            />
            {!isOnline && (
              <AppText variant="labelSmall" weight="600">
                Offline
              </AppText>
            )}
          </View>

          {turns.length > 0 && (
            <AppButton
              label="+ New chat"
              onPress={handleNewChat}
              variant="surface"
              shape="pill"
              accessibilityLabel="New chat"
            />
          )}

          <AppButton
            label="Settings"
            onPress={() => setSettingsOpen(true)}
            variant="surface"
            shape="pill"
            accessibilityLabel="Models and Settings"
          />
        </View>
      </View>

      <View style={styles.flexOne}>
        {/* Main conversation canvas or calm empty state */}
        {turns.length === 0 ? (
          <View style={styles.emptyState}>
            <AppText
              variant="headlineSmall"
              accessibilityRole="header"
              style={styles.centeredText}
            >
              {isOnline ? "Ready offline" : "Working offline"}
            </AppText>
            <AppText
              variant="bodyMedium"
              color={theme.colors.textSecondary}
              style={styles.centeredText}
            >
              Drafts stay private on your phone and update automatically once
              you reconnect.
            </AppText>

            {!isLocalLoaded && (
              <AppButton
                label="Load local model"
                onPress={() => setSettingsOpen(true)}
                variant="tonal"
                shape="pill"
                style={styles.tonalButton}
              />
            )}

            {queuedOfflineDraftCount > 0 && (
              <AppChip
                label={`Open saved offline ${queuedOfflineDraftCount === 1 ? "draft" : "drafts"} (${queuedOfflineDraftCount})`}
                onPress={() => void handleOpenSavedDrafts()}
                bordered
                style={styles.savedDraftsChip}
              />
            )}
          </View>
        ) : (
          <FlatList
            ref={listRef}
            data={turns}
            keyExtractor={(item) => item.id}
            contentContainerStyle={styles.listContent}
            keyboardShouldPersistTaps="handled"
            keyboardDismissMode="interactive"
            ItemSeparatorComponent={() => <View style={styles.turnSeparator} />}
            onContentSizeChange={() => {
              listRef.current?.scrollToEnd({ animated: true });
            }}
            renderItem={({ item }) => (
              <TurnCard
                turn={item}
                isOnline={isOnline}
                isQueryRunning={isQueryRunning}
                onSyncOfflineTurn={handleSyncWithOverrides}
                onApproveOfflineSync={handleApproveOfflineSync}
                onRetrySync={handleRetrySync}
                onOpenModels={() => setSettingsOpen(true)}
                onRegenerate={(id) => void handleRegenerateTurn(id)}
                onDelete={(id) => void handleDeleteTurn(id)}
                onShowFeedback={showFeedback}
              />
            )}
          />
        )}

        {/* Transient feedback toast */}
        {feedbackToast && (
          <View
            style={styles.toastWrapper}
            pointerEvents="none"
            accessibilityLiveRegion="polite"
          >
            <View
              style={[
                styles.toastPill,
                {
                  backgroundColor: theme.colors.textPrimary,
                  borderRadius: theme.radii.pill,
                },
              ]}
            >
              <AppText variant="labelSmall" color={theme.colors.background}>
                {feedbackToast}
              </AppText>
            </View>
          </View>
        )}

        {/* Quick starter suggestion chips right above composer on empty screen */}
        {turns.length === 0 && !isQueryRunning && (
          <ScrollView
            horizontal
            showsHorizontalScrollIndicator={false}
            keyboardShouldPersistTaps="handled"
            contentContainerStyle={styles.suggestionsRow}
            style={styles.suggestionsScroll}
          >
            {QUICK_SUGGESTIONS.map((item) => (
              <AppChip
                key={item.label}
                label={item.label}
                onPress={() => void submitPrompt(item.prompt)}
                bordered
              />
            ))}
          </ScrollView>
        )}

        {/* Calm pill composer bar */}
        <View
          style={[
            styles.composerOuter,
            { backgroundColor: theme.colors.background },
          ]}
        >
          <View
            style={[
              styles.composerPill,
              {
                backgroundColor: theme.colors.surfaceHigh,
              },
            ]}
          >
            <TextInput
              value={promptInput}
              onChangeText={setPromptInput}
              placeholder="Ask anything – works offline"
              placeholderTextColor={theme.colors.textTertiary}
              accessibilityLabel="Message prompt"
              multiline
              maxLength={4000}
              returnKeyType="send"
              onSubmitEditing={() => {
                if (!isQueryRunning && promptInput.trim().length > 0) {
                  void submitPrompt();
                }
              }}
              style={[
                theme.typography.bodyLarge,
                styles.composerInput,
                { color: theme.colors.textPrimary },
              ]}
            />
            {isQueryRunning ? (
              <AppIconButton
                icon="×"
                onPress={handleCancelQuery}
                accessibilityLabel="Cancel generation"
                size="comfortable"
                backgroundColor={theme.colors.dangerDot}
                iconColor={theme.colors.surfaceLowest}
              />
            ) : (
              <AppIconButton
                icon="↑"
                onPress={() => void submitPrompt()}
                disabled={promptInput.trim().length === 0}
                accessibilityLabel="Send prompt"
                size="comfortable"
                backgroundColor={
                  promptInput.trim().length > 0
                    ? theme.colors.primary
                    : theme.colors.surfaceHighest
                }
                iconColor={
                  promptInput.trim().length > 0
                    ? theme.colors.onPrimary
                    : theme.colors.textTertiary
                }
              />
            )}
          </View>
        </View>
        <Animated.View style={keyboardSpacerStyle} />
      </View>

      <ModelsSettingsModal
        visible={settingsOpen}
        runtimeMode={runtimeMode}
        engineState={engineState}
        models={modelItems}
        llamaServerUrl={llamaServerUrl}
        llamaServerModelId={llamaServerModelId}
        searchBackendUrl={searchBackendUrl}
        defaultSearchBackendUrl={defaultSearchBackendUrl}
        reviewChecksBeforeSend={reviewChecksBeforeSend}
        calibratorLoaded={calibratorRef.current !== null}
        actionError={modelActionError}
        actionNotice={modelActionNotice}
        onClose={() => setSettingsOpen(false)}
        onSelectRuntime={handleSelectRuntime}
        onUpdateModelPath={handleUpdateModelPath}
        onDownloadModel={(id) => void handleDownloadModel(id)}
        onCancelDownload={(id) => void handleCancelDownload(id)}
        onDeleteModel={(id) => void handleDeleteModel(id)}
        onLoadLocalModel={(id) => void handleLoadLocalModel(id)}
        onUnloadModel={() => void handleUnloadModel()}
        onLlamaServerUrlChange={setLlamaServerUrl}
        onSelectLlamaServerModelId={setLlamaServerModelId}
        onConnectLlamaServer={() => void handleConnectLlamaServer()}
        onSearchBackendUrlChange={setSearchBackendUrl}
        onToggleReviewChecksBeforeSend={handleToggleReviewChecksBeforeSend}
        onShowFeedback={showFeedback}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safeRoot: {
    flex: 1,
  },
  flexOne: {
    flex: 1,
  },
  topBar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: 16,
    paddingVertical: 10,
    gap: 10,
  },
  topActions: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
  },
  connectivityPill: {
    flexDirection: "row",
    alignItems: "center",
    paddingHorizontal: 8,
    paddingVertical: 6,
    gap: 5,
  },
  connectivityDot: {
    width: 8,
    height: 8,
    borderRadius: 999,
  },
  emptyState: {
    flex: 1,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 28,
    gap: 14,
  },
  centeredText: {
    textAlign: "center",
  },
  tonalButton: {
    marginTop: 6,
  },
  savedDraftsChip: {
    marginTop: 4,
  },
  listContent: {
    paddingHorizontal: 16,
    paddingVertical: 18,
  },
  turnSeparator: {
    height: 24,
  },
  toastWrapper: {
    alignItems: "center",
    paddingBottom: 8,
  },
  toastPill: {
    paddingHorizontal: 16,
    paddingVertical: 9,
  },
  suggestionsScroll: {
    flexGrow: 0,
    flexShrink: 0,
  },
  suggestionsRow: {
    paddingHorizontal: 14,
    paddingVertical: 6,
    gap: 8,
  },
  composerOuter: {
    paddingHorizontal: 12,
    paddingTop: 6,
    paddingBottom: 10,
  },
  composerPill: {
    flexDirection: "row",
    alignItems: "flex-end",
    borderRadius: 28,
    paddingLeft: 18,
    paddingRight: 6,
    paddingVertical: 6,
    gap: 8,
  },
  composerInput: {
    flex: 1,
    minHeight: TOUCH_TARGETS.minSize,
    maxHeight: 140,
    paddingTop: 10,
    paddingBottom: 10,
  },
});
