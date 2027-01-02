import type {
  CalibrationAction,
  CheckType,
  InvalidationScope,
  OfflineDraftResponse,
  PendingCheck,
  PrivacyGateOutcome,
  ReconciliationResult,
} from "../../../packages/offline-first-core-ts/src/index.ts";

export type OfflineDraftStatus =
  | "local_complete"
  | "local_unverified"
  | "draft_needs_check"
  | "reconciled_slots"
  | "reconciled_premise_flip";

const VALID_DRAFT_STATUSES = new Set<OfflineDraftStatus>([
  "local_complete",
  "local_unverified",
  "draft_needs_check",
  "reconciled_slots",
  "reconciled_premise_flip",
]);

export function parseOfflineDraftStatus(raw: string | null | undefined): OfflineDraftStatus {
  if (raw && VALID_DRAFT_STATUSES.has(raw as OfflineDraftStatus)) {
    return raw as OfflineDraftStatus;
  }
  return "draft_needs_check";
}

export interface RetrievedEvidenceItem {
  checkId: string;
  query: string;
  title: string;
  snippet: string;
  sourceUrl: string;
  isManualOverride: boolean;
}

export type StoredCheckStatus =
  | "pending"
  | "blocked_privacy"
  | "synced"
  | "synced_override"
  | "no_results";

export interface StoredCheckState {
  id: string;
  query: string;
  checkType: CheckType;
  invalidationScope: InvalidationScope;
  modelUncertainty: number;
  allowedByPrivacyGate: boolean;
  blockReasons: string[];
  status: StoredCheckStatus;
  evidence: RetrievedEvidenceItem[];
}

export interface OfflineDraftRecord {
  turnId: string;
  userPrompt: string;
  createdAtMs: number;
  status: OfflineDraftStatus;
  draft: OfflineDraftResponse;
  calibratedProbability: number;
  calibratorAction: CalibrationAction;
  calibratorLatencyMs: number;
  checks: StoredCheckState[];
  reconciliation: ReconciliationResult | null;
  modelId: string | null;
  runtimeId: string | null;
  draftLatencyMs: number | null;
  reconcileLatencyMs: number | null;
  draftedOffline?: boolean;
}

export interface OfflineQueueRepository {
  saveDraft(record: OfflineDraftRecord): Promise<void>;
  getDraft(turnId: string): Promise<OfflineDraftRecord | null>;
  listDrafts(limit?: number): Promise<OfflineDraftRecord[]>;
  updateEvidence(turnId: string, updatedChecks: StoredCheckState[]): Promise<void>;
  saveReconciliation(
    turnId: string,
    reconciliation: ReconciliationResult,
    status: OfflineDraftStatus,
    reconcileLatencyMs: number,
  ): Promise<void>;
  deleteDraft(turnId: string): Promise<void>;
}

/**
 * Converts validated `PendingCheck` objects and a fail-closed `PrivacyGateOutcome` into
 * persistable `StoredCheckState` entries mirroring Android `SqliteOfflineDraftQueueStore`.
 */
export function buildStoredChecks(
  pendingChecks: readonly PendingCheck[],
  gateOutcome: PrivacyGateOutcome,
): StoredCheckState[] {
  const allowedIds = new Set(gateOutcome.allowedChecks.map((c) => c.id));
  const reasonsById = new Map<string, string[]>();
  for (const violation of gateOutcome.report.violations) {
    const label = `${violation.rule}: ${violation.detail}`;
    const existing = reasonsById.get(violation.checkId) ?? [];
    if (!existing.includes(label)) {
      existing.push(label);
      reasonsById.set(violation.checkId, existing);
    }
  }

  return pendingChecks.map((check) => {
    const allowed = allowedIds.has(check.id);
    return {
      id: check.id,
      query: check.query,
      checkType: check.check_type,
      invalidationScope: check.invalidation_scope,
      modelUncertainty: check.model_uncertainty,
      allowedByPrivacyGate: allowed,
      blockReasons: reasonsById.get(check.id) ?? [],
      status: allowed ? "pending" : "blocked_privacy",
      evidence: [],
    };
  });
}

/**
 * Minimal structural interface matching `expo-sqlite` (`SQLiteDatabase`) async methods.
 * Accepting this interface keeps the store pure TypeScript and testable under Node without
 * mocking React Native native modules.
 */
export interface ExpoSqliteDatabaseLike {
  execAsync(source: string): Promise<void>;
  runAsync(source: string, ...params: unknown[]): Promise<unknown>;
  getFirstAsync<T>(source: string, ...params: unknown[]): Promise<T | null>;
  getAllAsync<T>(source: string, ...params: unknown[]): Promise<T[]>;
}

interface DraftRow {
  turn_id: string;
  user_prompt: string;
  created_at_ms: number;
  status: string;
  draft_json: string;
  calibrated_prob: number;
  calibrator_action: string;
  calibrator_latency_ms: number;
  checks_json: string;
  reconciliation_json: string | null;
  model_id: string | null;
  runtime_id: string | null;
  draft_latency_ms: number | null;
  reconcile_latency_ms: number | null;
  drafted_offline?: number | null;
}

const CREATE_TABLE_SQL = `
CREATE TABLE IF NOT EXISTS offline_drafts (
  turn_id TEXT PRIMARY KEY,
  user_prompt TEXT NOT NULL,
  created_at_ms INTEGER NOT NULL,
  status TEXT NOT NULL,
  draft_json TEXT NOT NULL,
  calibrated_prob REAL NOT NULL,
  calibrator_action TEXT NOT NULL,
  calibrator_latency_ms REAL NOT NULL,
  checks_json TEXT NOT NULL,
  reconciliation_json TEXT,
  model_id TEXT,
  runtime_id TEXT,
  draft_latency_ms REAL,
  reconcile_latency_ms REAL,
  drafted_offline INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS app_settings (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
`;

/**
 * Persistent SQLite queue for Offline-First drafts and blinded pending checks backed by
 * an injectable `expo-sqlite` database handle (or lazy database opener).
 */
export class ExpoSqliteOfflineDraftStore implements OfflineQueueRepository {
  static readonly DB_NAME = "offline_first_queue.db";

  private dbPromise: Promise<ExpoSqliteDatabaseLike> | null = null;
  private initialized = false;
  private readonly dbOrOpener:
    | ExpoSqliteDatabaseLike
    | (() => Promise<ExpoSqliteDatabaseLike>);

  constructor(
    dbOrOpener: ExpoSqliteDatabaseLike | (() => Promise<ExpoSqliteDatabaseLike>),
  ) {
    this.dbOrOpener = dbOrOpener;
  }

  private async getDb(): Promise<ExpoSqliteDatabaseLike> {
    if (!this.dbPromise) {
      this.dbPromise =
        typeof this.dbOrOpener === "function"
          ? this.dbOrOpener()
          : Promise.resolve(this.dbOrOpener);
    }
    const db = await this.dbPromise;
    if (!this.initialized) {
      await db.execAsync(CREATE_TABLE_SQL);
      try {
        await db.execAsync(
          "ALTER TABLE offline_drafts ADD COLUMN drafted_offline INTEGER NOT NULL DEFAULT 1;",
        );
      } catch {
        // Column already exists on newer databases.
      }
      this.initialized = true;
    }
    return db;
  }

  async saveDraft(record: OfflineDraftRecord): Promise<void> {
    const db = await this.getDb();
    await db.runAsync(
      `INSERT OR REPLACE INTO offline_drafts (
        turn_id,
        user_prompt,
        created_at_ms,
        status,
        draft_json,
        calibrated_prob,
        calibrator_action,
        calibrator_latency_ms,
        checks_json,
        reconciliation_json,
        model_id,
        runtime_id,
        draft_latency_ms,
        reconcile_latency_ms,
        drafted_offline
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      record.turnId,
      record.userPrompt,
      record.createdAtMs,
      record.status,
      JSON.stringify(record.draft),
      record.calibratedProbability,
      record.calibratorAction,
      record.calibratorLatencyMs,
      JSON.stringify(record.checks),
      record.reconciliation ? JSON.stringify(record.reconciliation) : null,
      record.modelId,
      record.runtimeId,
      record.draftLatencyMs,
      record.reconcileLatencyMs,
      record.draftedOffline === false ? 0 : 1,
    );
  }

  async getDraft(turnId: string): Promise<OfflineDraftRecord | null> {
    const db = await this.getDb();
    const row = await db.getFirstAsync<DraftRow>(
      "SELECT * FROM offline_drafts WHERE turn_id = ?",
      turnId,
    );
    return row ? this.parseRow(row) : null;
  }

  async listDrafts(limit = 50): Promise<OfflineDraftRecord[]> {
    const db = await this.getDb();
    const safeLimit = Math.max(1, Math.trunc(limit));
    const rows = await db.getAllAsync<DraftRow>(
      "SELECT * FROM offline_drafts ORDER BY created_at_ms ASC LIMIT ?",
      safeLimit,
    );
    const out: OfflineDraftRecord[] = [];
    for (const row of rows) {
      try {
        out.push(this.parseRow(row));
      } catch {
        // Skip corrupted row rather than breaking the queue load.
      }
    }
    return out;
  }

  async updateEvidence(turnId: string, updatedChecks: StoredCheckState[]): Promise<void> {
    const db = await this.getDb();
    await db.runAsync(
      "UPDATE offline_drafts SET checks_json = ? WHERE turn_id = ?",
      JSON.stringify(updatedChecks),
      turnId,
    );
  }

  async saveReconciliation(
    turnId: string,
    reconciliation: ReconciliationResult,
    status: OfflineDraftStatus,
    reconcileLatencyMs: number,
  ): Promise<void> {
    const db = await this.getDb();
    await db.runAsync(
      `UPDATE offline_drafts
       SET status = ?, reconciliation_json = ?, reconcile_latency_ms = ?
       WHERE turn_id = ?`,
      status,
      JSON.stringify(reconciliation),
      reconcileLatencyMs,
      turnId,
    );
  }

  async deleteDraft(turnId: string): Promise<void> {
    const db = await this.getDb();
    await db.runAsync("DELETE FROM offline_drafts WHERE turn_id = ?", turnId);
  }

  async getSetting(key: string): Promise<string | null> {
    const db = await this.getDb();
    const row = await db.getFirstAsync<{ value: string }>(
      "SELECT value FROM app_settings WHERE key = ?",
      key,
    );
    return row ? String(row.value) : null;
  }

  async setSetting(key: string, value: string): Promise<void> {
    const db = await this.getDb();
    const trimmed = value.trim();
    if (!trimmed) {
      await db.runAsync("DELETE FROM app_settings WHERE key = ?", key);
      return;
    }
    await db.runAsync(
      "INSERT OR REPLACE INTO app_settings (key, value) VALUES (?, ?)",
      key,
      trimmed,
    );
  }

  private parseRow(row: DraftRow): OfflineDraftRecord {
    return {
      turnId: row.turn_id,
      userPrompt: row.user_prompt,
      createdAtMs: Number(row.created_at_ms),
      status: parseOfflineDraftStatus(row.status),
      draft: JSON.parse(row.draft_json) as OfflineDraftResponse,
      calibratedProbability: Number(row.calibrated_prob),
      calibratorAction: row.calibrator_action as CalibrationAction,
      calibratorLatencyMs: Number(row.calibrator_latency_ms),
      checks: JSON.parse(row.checks_json) as StoredCheckState[],
      reconciliation: row.reconciliation_json
        ? (JSON.parse(row.reconciliation_json) as ReconciliationResult)
        : null,
      modelId: row.model_id ?? null,
      runtimeId: row.runtime_id ?? null,
      draftLatencyMs: row.draft_latency_ms !== null ? Number(row.draft_latency_ms) : null,
      reconcileLatencyMs:
        row.reconcile_latency_ms !== null ? Number(row.reconcile_latency_ms) : null,
      draftedOffline:
        row.drafted_offline === undefined || row.drafted_offline === null
          ? true
          : Number(row.drafted_offline) !== 0,
    };
  }
}

/**
 * In-memory implementation of `OfflineQueueRepository` for unit tests and ephemeral sessions.
 */
export class InMemoryOfflineDraftStore implements OfflineQueueRepository {
  private readonly records = new Map<string, OfflineDraftRecord>();

  async saveDraft(record: OfflineDraftRecord): Promise<void> {
    this.records.set(record.turnId, structuredClone(record));
  }

  async getDraft(turnId: string): Promise<OfflineDraftRecord | null> {
    const rec = this.records.get(turnId);
    return rec ? structuredClone(rec) : null;
  }

  async listDrafts(limit = 50): Promise<OfflineDraftRecord[]> {
    const safeLimit = Math.max(1, Math.trunc(limit));
    return [...this.records.values()]
      .sort((a, b) => a.createdAtMs - b.createdAtMs)
      .slice(0, safeLimit)
      .map((rec) => structuredClone(rec));
  }

  async updateEvidence(turnId: string, updatedChecks: StoredCheckState[]): Promise<void> {
    const existing = this.records.get(turnId);
    if (!existing) return;
    this.records.set(turnId, {
      ...existing,
      checks: structuredClone(updatedChecks),
    });
  }

  async saveReconciliation(
    turnId: string,
    reconciliation: ReconciliationResult,
    status: OfflineDraftStatus,
    reconcileLatencyMs: number,
  ): Promise<void> {
    const existing = this.records.get(turnId);
    if (!existing) return;
    this.records.set(turnId, {
      ...existing,
      reconciliation: structuredClone(reconciliation),
      status,
      reconcileLatencyMs,
    });
  }

  async deleteDraft(turnId: string): Promise<void> {
    this.records.delete(turnId);
  }
}
