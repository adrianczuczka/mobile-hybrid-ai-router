package com.hybridai.router.app.offlinefirst

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import com.hybridai.router.offlinefirst.OfflineDraftResponse
import com.hybridai.router.offlinefirst.PendingCheck
import com.hybridai.router.offlinefirst.PrivacyGateOutcome
import com.hybridai.router.offlinefirst.ReconciliationResult
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.json.Json
import java.util.concurrent.ConcurrentHashMap

enum class OfflineDraftStatus(val wireValue: String) {
    LOCAL_COMPLETE("local_complete"),
    LOCAL_UNVERIFIED("local_unverified"),
    DRAFT_NEEDS_CHECK("draft_needs_check"),
    RECONCILED_SLOTS("reconciled_slots"),
    RECONCILED_PREMISE_FLIP("reconciled_premise_flip"),
    ;

    companion object {
        fun fromWireValue(raw: String?): OfflineDraftStatus =
            entries.firstOrNull { it.wireValue == raw } ?: DRAFT_NEEDS_CHECK
    }
}

@Serializable
data class RetrievedEvidenceItem(
    val checkId: String,
    val query: String,
    val title: String,
    val snippet: String,
    val sourceUrl: String,
    val isManualOverride: Boolean = false,
)

@Serializable
data class StoredCheckState(
    val id: String,
    val query: String,
    val checkType: String,
    val invalidationScope: String,
    val modelUncertainty: Double,
    val allowedByPrivacyGate: Boolean,
    val blockReasons: List<String> = emptyList(),
    val status: String = "pending",
    val evidence: List<RetrievedEvidenceItem> = emptyList(),
)

data class OfflineDraftRecord(
    val turnId: String,
    val userPrompt: String,
    val createdAtMs: Long,
    val status: OfflineDraftStatus,
    val draft: OfflineDraftResponse,
    val calibratedProbability: Double,
    val calibratorAction: String,
    val calibratorLatencyMs: Double,
    val checks: List<StoredCheckState>,
    val reconciliation: ReconciliationResult? = null,
    val modelId: String? = null,
    val runtimeId: String? = null,
    val draftLatencyMs: Double? = null,
    val reconcileLatencyMs: Double? = null,
)

interface OfflineQueueRepository {
    fun saveDraft(record: OfflineDraftRecord)
    fun getDraft(turnId: String): OfflineDraftRecord?
    fun listDrafts(limit: Int = 50): List<OfflineDraftRecord>
    fun updateEvidence(turnId: String, updatedChecks: List<StoredCheckState>)
    fun saveReconciliation(
        turnId: String,
        reconciliation: ReconciliationResult,
        status: OfflineDraftStatus,
        reconcileLatencyMs: Double,
    )
    fun deleteDraft(turnId: String)
}

/**
 * Persistent Android SQLite queue for Offline-First drafts and blinded pending checks.
 * Survives app restarts and airplane-mode commutes without any third-party DB dependencies.
 */
class SqliteOfflineDraftQueueStore(
    context: Context,
    dbName: String = DB_NAME,
) : SQLiteOpenHelper(context.applicationContext, dbName, null, DB_VERSION), OfflineQueueRepository {

    private val json = Json {
        encodeDefaults = true
        ignoreUnknownKeys = true
    }

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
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
                reconcile_latency_ms REAL
            )
            """.trimIndent(),
        )
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        db.execSQL("DROP TABLE IF EXISTS offline_drafts")
        onCreate(db)
    }

    @Synchronized
    override fun saveDraft(record: OfflineDraftRecord) {
        val values = ContentValues().apply {
            put("turn_id", record.turnId)
            put("user_prompt", record.userPrompt)
            put("created_at_ms", record.createdAtMs)
            put("status", record.status.wireValue)
            put("draft_json", json.encodeToString(OfflineDraftResponse.serializer(), record.draft))
            put("calibrated_prob", record.calibratedProbability)
            put("calibrator_action", record.calibratorAction)
            put("calibrator_latency_ms", record.calibratorLatencyMs)
            put(
                "checks_json",
                json.encodeToString(ListSerializer(StoredCheckState.serializer()), record.checks),
            )
            put(
                "reconciliation_json",
                record.reconciliation?.let { json.encodeToString(ReconciliationResult.serializer(), it) },
            )
            put("model_id", record.modelId)
            put("runtime_id", record.runtimeId)
            record.draftLatencyMs?.let { put("draft_latency_ms", it) }
            record.reconcileLatencyMs?.let { put("reconcile_latency_ms", it) }
        }
        writableDatabase.insertWithOnConflict(
            TABLE_DRAFTS,
            null,
            values,
            SQLiteDatabase.CONFLICT_REPLACE,
        )
    }

    @Synchronized
    override fun getDraft(turnId: String): OfflineDraftRecord? {
        readableDatabase.query(
            TABLE_DRAFTS,
            null,
            "turn_id = ?",
            arrayOf(turnId),
            null,
            null,
            null,
        ).use { cursor ->
            return if (cursor.moveToFirst()) readCursorRow(cursor) else null
        }
    }

    @Synchronized
    override fun listDrafts(limit: Int): List<OfflineDraftRecord> {
        val out = mutableListOf<OfflineDraftRecord>()
        readableDatabase.query(
            TABLE_DRAFTS,
            null,
            null,
            null,
            null,
            null,
            "created_at_ms ASC",
            limit.coerceAtLeast(1).toString(),
        ).use { cursor ->
            while (cursor.moveToNext()) {
                runCatching { readCursorRow(cursor) }.getOrNull()?.let { out.add(it) }
            }
        }
        return out
    }

    @Synchronized
    override fun updateEvidence(turnId: String, updatedChecks: List<StoredCheckState>) {
        val values = ContentValues().apply {
            put(
                "checks_json",
                json.encodeToString(ListSerializer(StoredCheckState.serializer()), updatedChecks),
            )
        }
        writableDatabase.update(TABLE_DRAFTS, values, "turn_id = ?", arrayOf(turnId))
    }

    @Synchronized
    override fun saveReconciliation(
        turnId: String,
        reconciliation: ReconciliationResult,
        status: OfflineDraftStatus,
        reconcileLatencyMs: Double,
    ) {
        val values = ContentValues().apply {
            put("status", status.wireValue)
            put("reconciliation_json", json.encodeToString(ReconciliationResult.serializer(), reconciliation))
            put("reconcile_latency_ms", reconcileLatencyMs)
        }
        writableDatabase.update(TABLE_DRAFTS, values, "turn_id = ?", arrayOf(turnId))
    }

    @Synchronized
    override fun deleteDraft(turnId: String) {
        writableDatabase.delete(TABLE_DRAFTS, "turn_id = ?", arrayOf(turnId))
    }

    private fun readCursorRow(cursor: android.database.Cursor): OfflineDraftRecord {
        val turnId = cursor.getString(cursor.getColumnIndexOrThrow("turn_id"))
        val userPrompt = cursor.getString(cursor.getColumnIndexOrThrow("user_prompt"))
        val createdAtMs = cursor.getLong(cursor.getColumnIndexOrThrow("created_at_ms"))
        val status = OfflineDraftStatus.fromWireValue(cursor.getString(cursor.getColumnIndexOrThrow("status")))
        val draftJson = cursor.getString(cursor.getColumnIndexOrThrow("draft_json"))
        val calibratedProb = cursor.getDouble(cursor.getColumnIndexOrThrow("calibrated_prob"))
        val calibratorAction = cursor.getString(cursor.getColumnIndexOrThrow("calibrator_action"))
        val calibratorLatencyMs = cursor.getDouble(cursor.getColumnIndexOrThrow("calibrator_latency_ms"))
        val checksJson = cursor.getString(cursor.getColumnIndexOrThrow("checks_json"))
        val recIdx = cursor.getColumnIndexOrThrow("reconciliation_json")
        val recJson = if (cursor.isNull(recIdx)) null else cursor.getString(recIdx)
        val modelIdx = cursor.getColumnIndexOrThrow("model_id")
        val modelId = if (cursor.isNull(modelIdx)) null else cursor.getString(modelIdx)
        val runtimeIdx = cursor.getColumnIndexOrThrow("runtime_id")
        val runtimeId = if (cursor.isNull(runtimeIdx)) null else cursor.getString(runtimeIdx)
        val draftLatIdx = cursor.getColumnIndexOrThrow("draft_latency_ms")
        val draftLat = if (cursor.isNull(draftLatIdx)) null else cursor.getDouble(draftLatIdx)
        val recLatIdx = cursor.getColumnIndexOrThrow("reconcile_latency_ms")
        val recLat = if (cursor.isNull(recLatIdx)) null else cursor.getDouble(recLatIdx)

        val draft = json.decodeFromString(OfflineDraftResponse.serializer(), draftJson)
        val checks = json.decodeFromString(ListSerializer(StoredCheckState.serializer()), checksJson)
        val reconciliation = recJson?.let { json.decodeFromString(ReconciliationResult.serializer(), it) }
        return OfflineDraftRecord(
            turnId = turnId,
            userPrompt = userPrompt,
            createdAtMs = createdAtMs,
            status = status,
            draft = draft,
            calibratedProbability = calibratedProb,
            calibratorAction = calibratorAction,
            calibratorLatencyMs = calibratorLatencyMs,
            checks = checks,
            reconciliation = reconciliation,
            modelId = modelId,
            runtimeId = runtimeId,
            draftLatencyMs = draftLat,
            reconcileLatencyMs = recLat,
        )
    }

    companion object {
        const val DB_NAME: String = "offline_first_queue.db"
        private const val DB_VERSION: Int = 1
        private const val TABLE_DRAFTS: String = "offline_drafts"

        fun buildStoredChecks(
            pendingChecks: List<PendingCheck>,
            gateOutcome: PrivacyGateOutcome,
        ): List<StoredCheckState> {
            val allowedIds = gateOutcome.allowedChecks.map { it.id }.toSet()
            val reasonsById = gateOutcome.report.violations
                .groupBy { it.checkId }
                .mapValues { (_, list) -> list.map { "${it.rule}: ${it.detail}" }.distinct() }
            return pendingChecks.map { check ->
                val allowed = check.id in allowedIds
                StoredCheckState(
                    id = check.id,
                    query = check.query,
                    checkType = check.checkType,
                    invalidationScope = check.invalidationScope,
                    modelUncertainty = check.modelUncertainty,
                    allowedByPrivacyGate = allowed,
                    blockReasons = reasonsById[check.id].orEmpty(),
                    status = if (allowed) "pending" else "blocked_privacy",
                )
            }
        }
    }
}

class InMemoryOfflineDraftQueueStore : OfflineQueueRepository {
    private val map = ConcurrentHashMap<String, OfflineDraftRecord>()

    override fun saveDraft(record: OfflineDraftRecord) {
        map[record.turnId] = record
    }

    override fun getDraft(turnId: String): OfflineDraftRecord? = map[turnId]

    override fun listDrafts(limit: Int): List<OfflineDraftRecord> =
        map.values.sortedBy { it.createdAtMs }.take(limit)

    override fun updateEvidence(turnId: String, updatedChecks: List<StoredCheckState>) {
        map[turnId]?.let { existing ->
            map[turnId] = existing.copy(checks = updatedChecks)
        }
    }

    override fun saveReconciliation(
        turnId: String,
        reconciliation: ReconciliationResult,
        status: OfflineDraftStatus,
        reconcileLatencyMs: Double,
    ) {
        map[turnId]?.let { existing ->
            map[turnId] = existing.copy(
                reconciliation = reconciliation,
                status = status,
                reconcileLatencyMs = reconcileLatencyMs,
            )
        }
    }

    override fun deleteDraft(turnId: String) {
        map.remove(turnId)
    }
}
