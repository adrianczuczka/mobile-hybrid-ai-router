export type {
  AnswerGrounding,
  CheckType,
  InvalidationScope,
  ReconciliationStatus,
  ChangeOutcome,
  PendingCheck,
  OfflineDraftResponse,
  ReconciliationChange,
  ReconciliationResult,
  RetrievedCheckFact,
  DraftValidationResult,
  DraftRepairResult,
  SynthesisMode,
  ParsedPlanPrefix,
  OnlineFastPathParseResult,
  ReconciliationValidationResult,
  ReconciliationRepairResult,
} from "./contracts.ts";

export {
  ALLOWED_GROUNDING,
  ALLOWED_CHECK_TYPES,
  ALLOWED_SCOPES,
  ALLOWED_RECONCILE_STATUSES,
  ALLOWED_CHANGE_OUTCOMES,
  DRAFT_SYSTEM_PROMPT,
  DRAFT_PLAN_FIRST_SYSTEM_PROMPT,
  ONLINE_SYNTHESIS_SYSTEM_PROMPT,
  ONLINE_SYNTHESIS_JSON_SCHEMA,
  RECONCILIATION_SYSTEM_PROMPT,
  OFFLINE_DRAFT_JSON_SCHEMA,
  OFFLINE_DRAFT_PLAN_FIRST_JSON_SCHEMA,
  OFFLINE_DRAFT_ONLINE_FAST_PATH_JSON_SCHEMA,
  RECONCILIATION_JSON_SCHEMA,
  PRIVACY_QUERY_REWRITE_SYSTEM_PROMPT,
  PRIVACY_QUERY_REWRITE_JSON_SCHEMA,
  extractPlaceholderIds,
  buildReconciliationUserPayload,
  buildOnlineSynthesisUserPayload,
  stripOnlineSynthesisThinking,
  parseOnlineSynthesisResponse,
  buildDeterministicOnlineSynthesisResult,
  buildPrivacyQueryRewriteUserPayload,
  parsePrivacyQueryRewriteResponse,
  validateOfflineDraft,
  repairOfflineDraftOutput,
  extractCompletedPlanPrefix,
  parseOnlineFastPathOutput,
  validateReconciliation,
  repairReconciliationOutput,
  extractPartialJsonStringField,
} from "./contracts.ts";

export type {
  CalibratorWeightsConfig,
  CalibrationAction,
  CalibrationDecision,
} from "./calibrator.ts";

export { OfflineUncertaintyCalibrator } from "./calibrator.ts";

export type {
  PrivacyViolationCategory,
  PrivacyViolation,
  PrivacyScreenReport,
  PrivacyGateOutcome,
} from "./privacy.ts";

export {
  PUBLIC_ENTITY_ALLOWLIST,
  classifyViolationCategory,
  extractPromptPrivateCandidates,
  screenPendingChecks,
  gatePendingChecks,
} from "./privacy.ts";

export type { DiffLineKind, DiffLine } from "./diff.ts";

export { buildLineDiff } from "./diff.ts";

export type {
  ClaimChipState,
  ClaimCheckStateLike,
  ClaimChecksLookup,
  ResolvedClaimChip,
  ClaimSegment,
  StaleTtlInput,
} from "./claimRenderer.ts";

export {
  TTL_24H_MS,
  resolveCheckChipState,
  parseClaimSegments,
  renderPlainTextWithClaimChips,
  isStaleTtl24h,
} from "./claimRenderer.ts";
