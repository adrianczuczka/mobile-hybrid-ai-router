import type { OfflineDraftResponse } from "./contracts.ts";

/**
 * Pure TypeScript (< 1 ms) dual-branch L2-regularized logistic calibrator matching
 * `offline-first-llm/src/offline_first_llm/calibration.py` and Kotlin
 * `OfflineUncertaintyCalibrator.kt` within <= 1e-12.
 */
export interface CalibratorWeightsConfig {
  schema_version?: string;
  feature_names: string[];
  means: number[];
  stds: number[];
  weights: number[];
  bias: number;
  l2_reg?: number;
  background_verify_threshold?: number;
  defer_threshold?: number;
  fallback_no_entropy?: CalibratorWeightsConfig | null;
}

export type CalibrationAction = "defer_to_checks" | "background_verify" | "accept_offline";

export interface CalibrationDecision {
  rawProbability: number;
  calibratedProbability: number;
  action: CalibrationAction;
  latencyMs: number;
}

const ENTROPY_FEATURE_NAMES = new Set([
  "max_token_entropy",
  "prefix8_entropy",
  "has_entropy",
]);

const FRESHNESS_CUE_RE =
  /\b(?:today|tonight|now|right now|current|currently|latest|newest|live|this week|this month|yesterday|tomorrow|forecast|weather|price|stock|exchange rate|interest rate|status|outage|release|version|hours|open now|schedule|departing|flight|train|score|standings)\b/i;

function clipProb(p: number, eps = 1e-3): number {
  return Math.min(1.0 - eps, Math.max(eps, p));
}

function sigmoid(z: number): number {
  if (z >= 0.0) {
    const ez = Math.exp(-Math.min(z, 60.0));
    return 1.0 / (1.0 + ez);
  }
  const ez = Math.exp(Math.max(z, -60.0));
  return ez / (1.0 + ez);
}

function logit(p: number): number {
  const pc = clipProb(p, 1e-3);
  return Math.log(pc / (1.0 - pc));
}

function nowMs(): number {
  if (typeof globalThis.performance !== "undefined" && typeof globalThis.performance.now === "function") {
    return globalThis.performance.now();
  }
  return Date.now();
}

export class OfflineUncertaintyCalibrator {
  readonly config: CalibratorWeightsConfig;
  private readonly safeStds: number[];
  private readonly usesEntropyFeatures: boolean;
  private readonly fallbackCalibrator: OfflineUncertaintyCalibrator | null;
  private readonly backgroundVerifyThreshold: number;
  private readonly deferThreshold: number;

  constructor(config: CalibratorWeightsConfig) {
    const n = config.feature_names.length;
    if (
      config.means.length !== n ||
      config.stds.length !== n ||
      config.weights.length !== n
    ) {
      throw new Error("Calibrator arrays must have identical lengths.");
    }
    this.config = config;
    this.safeStds = config.stds.map((s) => (s > 1e-8 ? s : 1.0));
    this.usesEntropyFeatures = config.feature_names.some((name) =>
      ENTROPY_FEATURE_NAMES.has(name),
    );
    this.fallbackCalibrator = config.fallback_no_entropy
      ? new OfflineUncertaintyCalibrator(config.fallback_no_entropy)
      : null;
    this.backgroundVerifyThreshold = config.background_verify_threshold ?? 0.25;
    this.deferThreshold = config.defer_threshold ?? 0.65;
  }

  static fromJsonText(jsonText: string): OfflineUncertaintyCalibrator {
    const cfg = JSON.parse(jsonText) as CalibratorWeightsConfig;
    return new OfflineUncertaintyCalibrator(cfg);
  }

  static extractFeatures(
    draft: OfflineDraftResponse,
    userPrompt = "",
    maxEntropy: number | null = null,
    prefix8Entropy: number | null = null,
  ): Record<string, number> {
    const checks = draft.pending_checks;
    const hasChecks = checks.length > 0 ? 1.0 : 0.0;
    const numChecksNorm = Math.min(checks.length, 3) / 3.0;
    let maxCheckUnc = 0.0;
    let hasPremiseCrit = 0.0;
    for (const c of checks) {
      if (c.model_uncertainty > maxCheckUnc) maxCheckUnc = c.model_uncertainty;
      if (c.invalidation_scope === "premise_critical") hasPremiseCrit = 1.0;
    }
    const hasEnt = maxEntropy !== null || prefix8Entropy !== null ? 1.0 : 0.0;
    const freshnessCue =
      userPrompt.trim().length > 0 && FRESHNESS_CUE_RE.test(userPrompt) ? 1.0 : 0.0;

    return {
      offline_uncertainty: draft.offline_uncertainty,
      offline_uncertainty_logit: logit(draft.offline_uncertainty),
      has_pending_checks: hasChecks,
      num_pending_checks_norm: numChecksNorm,
      max_check_uncertainty: maxCheckUnc,
      has_premise_critical: hasPremiseCrit,
      grounding_deferred: draft.answer_grounding === "deferred_to_checks" ? 1.0 : 0.0,
      grounding_mixed: draft.answer_grounding === "mixed_memory_and_checks" ? 1.0 : 0.0,
      grounding_memory: draft.answer_grounding === "unverified_memory" ? 1.0 : 0.0,
      max_token_entropy: maxEntropy ?? 0.0,
      prefix8_entropy: prefix8Entropy ?? 0.0,
      has_entropy: hasEnt,
      prompt_freshness_cue: freshnessCue,
    };
  }

  predictProbaFromFeatures(featureMap: Record<string, number>): number {
    const missingEntropy =
      this.usesEntropyFeatures && (featureMap.has_entropy ?? 0.0) < 0.5;
    if (missingEntropy && this.fallbackCalibrator) {
      return this.fallbackCalibrator.predictProbaFromFeatures(featureMap);
    }
    let z = this.config.bias;
    for (let i = 0; i < this.config.feature_names.length; i++) {
      const name = this.config.feature_names[i];
      if (missingEntropy && ENTROPY_FEATURE_NAMES.has(name)) {
        continue;
      }
      const v = featureMap[name] ?? 0.0;
      z += this.config.weights[i] * ((v - this.config.means[i]) / this.safeStds[i]);
    }
    return clipProb(sigmoid(z), 1e-4);
  }

  predictProba(
    draft: OfflineDraftResponse,
    userPrompt = "",
    maxEntropy: number | null = null,
    prefix8Entropy: number | null = null,
  ): number {
    const feats = OfflineUncertaintyCalibrator.extractFeatures(
      draft,
      userPrompt,
      maxEntropy,
      prefix8Entropy,
    );
    return this.predictProbaFromFeatures(feats);
  }

  scoreDraft(
    draft: OfflineDraftResponse,
    userPrompt = "",
    maxEntropy: number | null = null,
    prefix8Entropy: number | null = null,
  ): CalibrationDecision {
    const t0 = nowMs();
    const pCal = this.predictProba(draft, userPrompt, maxEntropy, prefix8Entropy);
    const latencyMs = Math.max(0.0, nowMs() - t0);
    let action: CalibrationAction = "accept_offline";
    if (pCal >= this.deferThreshold) {
      action = "defer_to_checks";
    } else if (pCal >= this.backgroundVerifyThreshold) {
      action = "background_verify";
    }
    return {
      rawProbability: draft.offline_uncertainty,
      calibratedProbability: pCal,
      action,
      latencyMs,
    };
  }
}
