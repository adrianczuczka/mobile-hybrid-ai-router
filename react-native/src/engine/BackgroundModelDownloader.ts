/**
 * OS-native background GGUF model downloader for Android and iOS.
 *
 * Uses `@kesha-antonov/react-native-background-downloader` (Android 14+ UIDT
 * JobService / foreground service + iOS `NSURLSession` background transfers) so
 * multi-gigabyte model downloads keep running while the app is backgrounded, the
 * phone is locked, or the OS kills the app process.
 *
 * Designed behind an injectable native binding loader and file-ops seam so pure
 * Node 22 unit tests can exercise start, progress, completion validation,
 * cancellation, and post-restart re-attachment without native modules.
 */
import {
  ModelCatalog,
  validateDownloadedModelFile,
  type LocalModelSpec,
} from "./LocalLlmEngine.ts";

export interface NativeDownloadTaskLike {
  readonly id: string;
  readonly state: string;
  readonly bytesDownloaded: number;
  readonly bytesTotal: number;
  readonly cancelledByUser?: boolean;
  begin(handler: (params: { expectedBytes: number }) => void): this;
  progress(
    handler: (params: { bytesDownloaded: number; bytesTotal: number }) => void,
  ): this;
  done(
    handler: (params: {
      location: string;
      bytesDownloaded: number;
      bytesTotal: number;
    }) => void,
  ): this;
  error(handler: (params: { error: string; errorCode: number }) => void): this;
  start(): void;
  stop(): Promise<void>;
}

export interface BackgroundDownloaderBinding {
  setConfig?: (cfg: {
    progressInterval?: number;
    allowsCellularAccess?: boolean;
    showNotificationsEnabled?: boolean;
    showCompletionNotification?: boolean;
    showCancelAction?: boolean;
  }) => void;
  createDownloadTask(params: {
    id: string;
    url: string;
    destination: string;
    notificationTitle?: string;
    isAllowedOverMetered?: boolean;
    isAllowedOverRoaming?: boolean;
  }): NativeDownloadTaskLike;
  getExistingDownloadTasks(): Promise<NativeDownloadTaskLike[]>;
  completeHandler(jobId: string): void;
}

export interface DownloaderFileOps {
  ensureDir(dirUri: string): Promise<void>;
  getFileSize(fileUri: string): Promise<number | null>;
  deleteIfExists(fileUri: string): Promise<void>;
  moveFile(fromUri: string, toUri: string): Promise<void>;
}

export interface BackgroundDownloadCallbacks {
  onProgress: (modelId: string, fraction: number) => void;
  onComplete: (modelId: string, finalUri: string) => void;
  onError: (modelId: string, message: string) => void;
  onCancelled?: (modelId: string) => void;
}

export type BackgroundDownloaderLoader = () => BackgroundDownloaderBinding | null;

export const MODEL_DOWNLOAD_TASK_PREFIX = "model:";

export function makeModelDownloadTaskId(modelId: string): string {
  return `${MODEL_DOWNLOAD_TASK_PREFIX}${modelId}`;
}

export function parseModelIdFromTaskId(taskId: string): string | null {
  if (!taskId.startsWith(MODEL_DOWNLOAD_TASK_PREFIX)) return null;
  const id = taskId.slice(MODEL_DOWNLOAD_TASK_PREFIX.length).trim();
  return id.length > 0 ? id : null;
}

export function defaultBackgroundDownloaderLoader(): BackgroundDownloaderBinding | null {
  try {
    // Static literal require so Metro bundles the native module in EAS builds while
    // Node 22 unit tests can inject a mock loader cleanly.
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const mod = require("@kesha-antonov/react-native-background-downloader") as Partial<BackgroundDownloaderBinding>;
    if (
      typeof mod.createDownloadTask === "function" &&
      typeof mod.getExistingDownloadTasks === "function" &&
      typeof mod.completeHandler === "function"
    ) {
      return mod as BackgroundDownloaderBinding;
    }
  } catch {
    // Native module not linked in this runtime; caller can fall back cleanly.
  }
  return null;
}

function clampFraction(bytesDownloaded: number, bytesTotal: number, fallbackTotal: number): number {
  const denom = bytesTotal > 0 ? bytesTotal : fallbackTotal;
  if (denom <= 0) return 0;
  return Math.min(1, Math.max(0, bytesDownloaded / denom));
}

export class BackgroundModelDownloader {
  private readonly loader: BackgroundDownloaderLoader;
  private readonly fileOps: DownloaderFileOps;
  private readonly modelsDirUri: string;
  private readonly activeTasks = new Map<string, NativeDownloadTaskLike>();
  private binding: BackgroundDownloaderBinding | null | undefined = undefined;
  private configured = false;

  constructor(options: {
    modelsDirUri: string;
    fileOps: DownloaderFileOps;
    loader?: BackgroundDownloaderLoader;
  }) {
    this.modelsDirUri = options.modelsDirUri.endsWith("/")
      ? options.modelsDirUri
      : `${options.modelsDirUri}/`;
    this.fileOps = options.fileOps;
    this.loader = options.loader ?? defaultBackgroundDownloaderLoader;
  }

  private getBinding(): BackgroundDownloaderBinding | null {
    if (this.binding === undefined) {
      this.binding = this.loader();
    }
    if (this.binding && !this.configured) {
      this.configured = true;
      try {
        this.binding.setConfig?.({
          progressInterval: 500,
          allowsCellularAccess: true,
          showNotificationsEnabled: true,
          showCompletionNotification: true,
          showCancelAction: true,
        });
      } catch {
        // Non-fatal if native config setter is unavailable before bridge init.
      }
    }
    return this.binding;
  }

  isAvailable(): boolean {
    return this.getBinding() !== null;
  }

  isDownloading(modelId: string): boolean {
    return this.activeTasks.has(modelId);
  }

  getDestUri(spec: LocalModelSpec): string {
    return `${this.modelsDirUri}${spec.fileName}`;
  }

  getPartUri(spec: LocalModelSpec): string {
    return `${this.getDestUri(spec)}.part`;
  }

  private async finalizeCompletedDownload(
    binding: BackgroundDownloaderBinding,
    taskId: string,
    spec: LocalModelSpec,
    reportedBytes: number,
    callbacks: BackgroundDownloadCallbacks,
  ): Promise<void> {
    const destUri = this.getDestUri(spec);
    const partUri = this.getPartUri(spec);
    this.activeTasks.delete(spec.id);

    try {
      const diskSize = await this.fileOps.getFileSize(partUri);
      const effectiveSize = diskSize ?? reportedBytes;
      const validation = validateDownloadedModelFile({
        sizeBytes: effectiveSize,
        expectedSizeBytes: spec.expectedSizeBytes,
      });
      if (!validation.ok) {
        await this.fileOps.deleteIfExists(partUri);
        callbacks.onError(spec.id, validation.reason);
        return;
      }

      await this.fileOps.deleteIfExists(destUri);
      await this.fileOps.moveFile(partUri, destUri);
      callbacks.onComplete(spec.id, destUri);
    } catch (err) {
      await this.fileOps.deleteIfExists(partUri).catch(() => {});
      callbacks.onError(
        spec.id,
        err instanceof Error ? err.message : String(err),
      );
    } finally {
      try {
        binding.completeHandler(taskId);
      } catch {
        // Ignore if native completion ack is no longer pending.
      }
    }
  }

  private attachHandlers(
    binding: BackgroundDownloaderBinding,
    task: NativeDownloadTaskLike,
    spec: LocalModelSpec,
    callbacks: BackgroundDownloadCallbacks,
  ): void {
    this.activeTasks.set(spec.id, task);

    task
      .begin(() => {
        callbacks.onProgress(spec.id, 0);
      })
      .progress(({ bytesDownloaded, bytesTotal }) => {
        callbacks.onProgress(
          spec.id,
          clampFraction(bytesDownloaded, bytesTotal, spec.expectedSizeBytes),
        );
      })
      .done(({ bytesDownloaded }) => {
        void this.finalizeCompletedDownload(
          binding,
          task.id,
          spec,
          bytesDownloaded,
          callbacks,
        );
      })
      .error(({ error, errorCode }) => {
        this.activeTasks.delete(spec.id);
        void this.fileOps.deleteIfExists(this.getPartUri(spec)).catch(() => {});
        const msg =
          error && error.trim().length > 0
            ? error
            : `Background download failed (code ${errorCode}).`;
        callbacks.onError(spec.id, msg);
      });
  }

  /**
   * Re-attaches any OS-managed background model downloads that are still running
   * or completed while the app was backgrounded, locked, or terminated.
   */
  async reattachExistingDownloads(
    callbacks: BackgroundDownloadCallbacks,
  ): Promise<number> {
    const binding = this.getBinding();
    if (!binding) return 0;

    let tasks: NativeDownloadTaskLike[];
    try {
      tasks = await binding.getExistingDownloadTasks();
    } catch {
      return 0;
    }

    let attachedCount = 0;
    for (const task of tasks) {
      const modelId = parseModelIdFromTaskId(task.id);
      if (!modelId) continue;
      const spec = ModelCatalog.findById(modelId);
      if (!spec) continue;

      if (task.cancelledByUser) {
        await this.fileOps.deleteIfExists(this.getPartUri(spec)).catch(() => {});
        callbacks.onCancelled?.(spec.id);
        continue;
      }

      if (task.state === "DONE") {
        attachedCount += 1;
        await this.finalizeCompletedDownload(
          binding,
          task.id,
          spec,
          task.bytesDownloaded,
          callbacks,
        );
        continue;
      }

      if (task.state === "DOWNLOADING" || task.state === "PAUSED" || task.state === "PENDING") {
        attachedCount += 1;
        callbacks.onProgress(
          spec.id,
          clampFraction(task.bytesDownloaded, task.bytesTotal, spec.expectedSizeBytes),
        );
        this.attachHandlers(binding, task, spec, callbacks);
      }
    }

    return attachedCount;
  }

  /**
   * Starts an OS-managed background download into `<fileName>.part`.
   * Returns `false` if the native background downloader is unavailable so callers
   * can fall back cleanly to `expo-file-system`.
   */
  async startDownload(
    spec: LocalModelSpec,
    callbacks: BackgroundDownloadCallbacks,
  ): Promise<boolean> {
    const binding = this.getBinding();
    if (!binding) return false;
    if (this.activeTasks.has(spec.id)) return true;

    const partUri = this.getPartUri(spec);
    await this.fileOps.ensureDir(this.modelsDirUri);
    await this.fileOps.deleteIfExists(partUri);

    const taskId = makeModelDownloadTaskId(spec.id);
    const task = binding.createDownloadTask({
      id: taskId,
      url: spec.downloadUrl,
      destination: partUri.replace(/^file:\/\//, ""),
      notificationTitle: `Downloading ${spec.displayName}`,
      isAllowedOverMetered: true,
      isAllowedOverRoaming: true,
    });

    this.attachHandlers(binding, task, spec, callbacks);
    callbacks.onProgress(spec.id, 0);
    task.start();
    return true;
  }

  async cancelDownload(modelId: string): Promise<boolean> {
    const task = this.activeTasks.get(modelId);
    if (!task) return false;
    this.activeTasks.delete(modelId);
    try {
      await task.stop();
    } catch {
      // Ignore if native task already stopped.
    }
    const spec = ModelCatalog.findById(modelId);
    if (spec) {
      await this.fileOps.deleteIfExists(this.getPartUri(spec)).catch(() => {});
    }
    return true;
  }
}
