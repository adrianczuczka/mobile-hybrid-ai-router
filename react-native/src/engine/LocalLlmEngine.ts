/**
 * Cross-platform on-device LLM inference contracts and runtime adapters for React Native
 * (iOS Metal / Android Vulkan via `llama.rn`, plus OpenAI-compatible `llama-server` HTTP).
 *
 * Pure TypeScript with zero static React Native imports so unit tests run directly under Node.
 */

export type LlmBackend = "metal" | "vulkan" | "gpu" | "cpu" | "http";

export type DraftSchemaOrder = "plan_first" | "draft_first";

export interface LocalModelSpec {
  id: string;
  displayName: string;
  subtitle: string;
  fileName: string;
  downloadUrl: string;
  expectedSizeBytes: number;
  sha256: string | null;
  minFreeRamMb: number;
  recommendedMaxTokens: number;
  recommendedGpuLayers: number;
  recommendedForIos: boolean;
  requiresAuth: boolean;
  huggingFaceRepo: string;
  quantization: string;
  draftSchemaOrder?: DraftSchemaOrder;
}

/**
 * Curated GGUF catalog for React Native iOS Metal, Android Vulkan, and local `llama-server`.
 * Weights are downloaded to app storage or sideloaded – never bundled inside app binaries.
 */
export const ModelCatalog = {
  OFFLINE_FIRST_QWEN3_1_7B_Q4KM: {
    id: "offline-first-qwen3-1.7b-v30-q4km",
    displayName: "Offline-First Qwen3 1.7B v3.0 (GGUF Q4_K_M)",
    subtitle: "Multi-turn + noisy-search grounded · Recommended for iOS Metal & Android (1.03 GB)",
    fileName: "qwen3_1_7b_offline_first_v30_grpo-imatrix-Q4_K_M.gguf",
    downloadUrl:
      "https://huggingface.co/adriczuczka/offline-first-qwen3-gguf/resolve/1.7b-v3.0/qwen3-1.7b-offline-first-imatrix-Q4_K_M.gguf",
    expectedSizeBytes: 1_107_414_816,
    sha256: "3d6cdfc514679a333312ef0b0676f1acbd491f3170e0f9953d456ba2e0f08ffc",
    minFreeRamMb: 1536,
    recommendedMaxTokens: 2048,
    recommendedGpuLayers: 99,
    recommendedForIos: true,
    requiresAuth: false,
    huggingFaceRepo: "adriczuczka/offline-first-qwen3-gguf",
    quantization: "imatrix-Q4_K_M",
    draftSchemaOrder: "plan_first",
  } satisfies LocalModelSpec,

  OFFLINE_FIRST_QWEN3_4B_Q4KM: {
    id: "offline-first-qwen3-4b-v12-q4km",
    displayName: "Offline-First Qwen3 4B v1.2 (GGUF Q4_K_M)",
    subtitle: "Higher recall for 8 GB+ devices and llama-server (~2.4 GB)",
    fileName: "qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf",
    downloadUrl:
      "https://huggingface.co/adriczuczka/offline-first-qwen3-gguf/resolve/4b-v1.2/qwen3-4b-offline-first-imatrix-Q4_K_M.gguf",
    expectedSizeBytes: 2_497_288_224,
    sha256: "8f98a43ad21a1c1c7823a50c376288d8edcc7ee5bf0e0c232cd46645272825cc",
    minFreeRamMb: 1792,
    recommendedMaxTokens: 2048,
    recommendedGpuLayers: 99,
    recommendedForIos: false,
    requiresAuth: false,
    huggingFaceRepo: "adriczuczka/offline-first-qwen3-gguf",
    quantization: "imatrix-Q4_K_M",
    draftSchemaOrder: "draft_first",
  } satisfies LocalModelSpec,

  get ALL(): readonly LocalModelSpec[] {
    return [this.OFFLINE_FIRST_QWEN3_1_7B_Q4KM, this.OFFLINE_FIRST_QWEN3_4B_Q4KM];
  },

  get DEFAULT(): LocalModelSpec {
    return this.OFFLINE_FIRST_QWEN3_1_7B_Q4KM;
  },

  findById(modelId: string): LocalModelSpec | undefined {
    return this.ALL.find((spec) => spec.id === modelId);
  },
} as const;

export interface ModelDownloadValidationInput {
  status?: number | null;
  sizeBytes?: number | null;
  expectedSizeBytes: number;
}

export type ModelDownloadValidationResult =
  | { ok: true }
  | { ok: false; reason: string };

/**
 * Validates an HTTP model download result before moving it into place.
 * Catches non-2xx responses (e.g. HTTP 404 saved as a ~1 KB error body by
 * `expo-file-system`) and truncated files before `llama.cpp` ever tries to mmap them.
 */
export function validateDownloadedModelFile(
  input: ModelDownloadValidationInput,
): ModelDownloadValidationResult {
  if (
    typeof input.status === "number" &&
    (input.status < 200 || input.status >= 300)
  ) {
    return {
      ok: false,
      reason: `Download failed (HTTP ${input.status}). Check your connection or update to the latest app build.`,
    };
  }
  const minExpectedBytes = Math.max(
    10 * 1024 * 1024,
    Math.floor(input.expectedSizeBytes * 0.95),
  );
  if (typeof input.sizeBytes !== "number" || input.sizeBytes < minExpectedBytes) {
    const gotMb =
      typeof input.sizeBytes === "number"
        ? (input.sizeBytes / (1024 * 1024)).toFixed(2)
        : "0.00";
    const wantMb = (input.expectedSizeBytes / (1024 * 1024)).toFixed(0);
    return {
      ok: false,
      reason: `Downloaded file is incomplete or invalid (${gotMb} MB received, expected ~${wantMb} MB). Delete and try again.`,
    };
  }
  return { ok: true };
}

export interface LocalModelConfig {
  modelId: string;
  /** Local GGUF path for `llama.rn`, or base URL (for example `http://127.0.0.1:8080/v1`) for `llama-server`. */
  modelPath: string;
  preferredBackend?: LlmBackend;
  fallbackToCpu?: boolean;
  nCtx?: number;
  nGpuLayers?: number;
  nThreads?: number;
  temperature?: number;
  topK?: number;
  topP?: number;
  useMlock?: boolean;
}

export function validateLocalModelConfig(config: LocalModelConfig): void {
  if (!config.modelId || config.modelId.trim().length === 0) {
    throw new Error("modelId must be non-blank.");
  }
  if (!config.modelPath || config.modelPath.trim().length === 0) {
    throw new Error("modelPath must be non-blank.");
  }
  if (config.nCtx !== undefined && (!Number.isInteger(config.nCtx) || config.nCtx <= 0)) {
    throw new Error(`nCtx must be a positive integer, got ${config.nCtx}.`);
  }
  if (
    config.temperature !== undefined &&
    (!Number.isFinite(config.temperature) || config.temperature < 0)
  ) {
    throw new Error(`temperature must be finite and >= 0, got ${config.temperature}.`);
  }
  if (
    config.topP !== undefined &&
    (!Number.isFinite(config.topP) || config.topP < 0 || config.topP > 1)
  ) {
    throw new Error(`topP must be finite and in [0, 1], got ${config.topP}.`);
  }
  if (config.topK !== undefined && (!Number.isInteger(config.topK) || config.topK <= 0)) {
    throw new Error(`topK must be a positive integer, got ${config.topK}.`);
  }
  if (
    config.nThreads !== undefined &&
    (!Number.isInteger(config.nThreads) || config.nThreads <= 0)
  ) {
    throw new Error(`nThreads must be a positive integer, got ${config.nThreads}.`);
  }
}

export type EngineState =
  | { kind: "unloaded" }
  | { kind: "loading"; modelId: string; backend: LlmBackend }
  | {
      kind: "ready";
      runtime: string;
      modelId: string;
      activeBackend: LlmBackend;
      fellBackFromGpu?: boolean;
      fallbackReason?: string | null;
    }
  | {
      kind: "generating";
      runtime: string;
      modelId: string;
      activeBackend: LlmBackend;
      fellBackFromGpu?: boolean;
    }
  | {
      kind: "error";
      message: string;
      modelId?: string | null;
      recoverable: boolean;
    };

export type LocalStreamEvent =
  | {
      type: "token";
      text: string;
      tokenIndex: number;
    }
  | {
      type: "completed";
      fullText: string;
      tokenCount: number;
      ttftMs: number | null;
      totalLatencyMs: number;
      decodeTokensPerSec: number | null;
      meanTokenLogprob: number | null;
      maxTokenEntropy: number | null;
      prefix8TokenEntropy: number | null;
      cancelled: boolean;
    }
  | {
      type: "error";
      code: string;
      message: string;
      recoverable: boolean;
    };

export interface ChatHistoryMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ConstrainedGenerationOptions {
  prompt: string;
  systemPrompt?: string | null;
  history?: readonly ChatHistoryMessage[];
  maxTokens?: number;
  jsonSchema?: string | null;
  disableThinking?: boolean;
}

export type EngineStateListener = (state: EngineState) => void;

/**
 * Pluggable local LLM inference seam shared across `llama.rn` (Metal/Vulkan),
 * `llama-server` (HTTP), and future C++ JSI TurboModules.
 */
export interface LocalLlmEngine {
  readonly runtimeId: string;
  getState(): EngineState;
  subscribe(listener: EngineStateListener): () => void;
  loadModel(config: LocalModelConfig): Promise<void>;
  generateConstrainedStream(
    options: ConstrainedGenerationOptions,
    onEvent: (event: LocalStreamEvent) => void,
  ): Promise<void>;
  cancelActiveGeneration(): Promise<void>;
  unload(): Promise<void>;
  close(): Promise<void>;
}

/**
 * Computes exact top-K renormalized Shannon entropy (in nats) from token logprobs,
 * matching Kotlin `OpenAiCompatLocalLlmEngine.kt` and Python `calibration.py`.
 */
export function computeTopKEntropy(logprobs: readonly number[]): number {
  const finite: number[] = [];
  for (const v of logprobs) {
    if (Number.isFinite(v)) finite.push(v);
  }
  if (finite.length === 0) return 0.0;
  let maxLp = finite[0];
  for (let i = 1; i < finite.length; i += 1) {
    if (finite[i] > maxLp) maxLp = finite[i];
  }
  const weights = finite.map((lp) => Math.exp(lp - maxLp));
  let total = 0.0;
  for (const w of weights) total += w;
  if (total <= 0.0) return 0.0;
  let ent = 0.0;
  for (const w of weights) {
    const p = w / total;
    if (p > 0.0) ent -= p * Math.log(p);
  }
  return Math.max(0.0, ent);
}

/**
 * Computes exact top-K renormalized Shannon entropy (in nats) from raw softmax
 * probabilities returned by `llama.rn` (`n_probs: 5, post_sampling_probs: false`).
 * Mathematically identical to `computeTopKEntropy(log(probs))`.
 */
export function computeTopKEntropyFromProbs(probs: readonly number[]): number {
  const positive: number[] = [];
  for (const p of probs) {
    if (Number.isFinite(p) && p > 0) positive.push(p);
  }
  if (positive.length === 0) return 0.0;
  let total = 0.0;
  for (const p of positive) total += p;
  if (total <= 0.0) return 0.0;
  let ent = 0.0;
  for (const p of positive) {
    const q = p / total;
    if (q > 0.0) ent -= q * Math.log(q);
  }
  return Math.max(0.0, ent);
}

/**
 * Extracts finite logprobs from either OpenAI's array format
 * (`[{ token: "a", logprob: -0.1 }, ...]`) or object/map format (`{ "a": -0.1, ... }`).
 */
export function extractTopLogprobsValues(rawTop: unknown): number[] {
  if (Array.isArray(rawTop)) {
    const out: number[] = [];
    for (const entry of rawTop) {
      if (entry && typeof entry === "object") {
        const lp = (entry as Record<string, unknown>).logprob;
        if (typeof lp === "number" && Number.isFinite(lp)) {
          out.push(lp);
        }
      }
    }
    return out;
  }
  if (rawTop && typeof rawTop === "object") {
    const out: number[] = [];
    for (const val of Object.values(rawTop as Record<string, unknown>)) {
      if (typeof val === "number" && Number.isFinite(val)) {
        out.push(val);
      }
    }
    return out;
  }
  return [];
}

function defaultNowMs(): number {
  if (
    typeof globalThis.performance !== "undefined" &&
    typeof globalThis.performance.now === "function"
  ) {
    return globalThis.performance.now();
  }
  return Date.now();
}

// ---------------------------------------------------------------------------
// llama.rn adapter (iOS Metal / Android Vulkan) with injectable native loader
// ---------------------------------------------------------------------------

export interface LlamaRnInitParams {
  model: string;
  use_mlock?: boolean;
  n_ctx?: number;
  n_gpu_layers?: number;
  n_threads?: number;
}

export interface LlamaRnCompletionMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface LlamaRnCompletionTokenProb {
  content?: string;
  probs?: ReadonlyArray<{ tok_id?: number; tok_str?: string; prob: number }>;
}

export interface LlamaRnCompletionParams {
  messages?: LlamaRnCompletionMessage[];
  prompt?: string;
  jinja?: boolean;
  json_schema?: string;
  n_predict?: number;
  temperature?: number;
  top_k?: number;
  top_p?: number;
  stop?: string[];
  enable_thinking?: boolean;
  reasoning_format?: "none" | "auto" | "deepseek";
  chat_template_kwargs?: Record<string, string | number | boolean>;
  response_format?: {
    type: "json_schema" | "json_object";
    json_schema?: {
      name: string;
      strict: boolean;
      schema: Record<string, unknown>;
    };
  };
  /** Top-K raw softmax probabilities (`n_probs: 5, post_sampling_probs: false`) for live entropy. */
  n_probs?: number;
  post_sampling_probs?: boolean;
}

/**
 * Strips numeric range keywords (`minimum`/`maximum`) from floating-point `type: "number"`
 * properties so `llama.cpp`'s `json-schema-to-grammar` converter never throws `std::runtime_error`.
 * Application-side validators (`validateOfflineDraft`, `validateReconciliationResult`) enforce
 * exact `[0.0, 1.0]` bounds after generation.
 */
export function sanitizeJsonSchemaForLlamaCpp(schema: unknown): unknown {
  if (Array.isArray(schema)) {
    return schema.map((item) => sanitizeJsonSchemaForLlamaCpp(item));
  }
  if (!schema || typeof schema !== "object") {
    return schema;
  }
  const src = schema as Record<string, unknown>;
  const out: Record<string, unknown> = {};
  const isFloatNumber = src.type === "number";
  for (const [key, value] of Object.entries(src)) {
    if (
      isFloatNumber &&
      (key === "minimum" ||
        key === "maximum" ||
        key === "exclusiveMinimum" ||
        key === "exclusiveMaximum")
    ) {
      continue;
    }
    out[key] = sanitizeJsonSchemaForLlamaCpp(value);
  }
  return out;
}

/**
 * Formats a direct ChatML / Qwen3 prompt matching Android `llama_jni_bridge.cpp`'s
 * `format_qwen3_chat()`, bypassing `llama.rn` Jinja template grammar triggers if the
 * Jinja `response_format` path throws a native `std::runtime_error`.
 */
export function formatDirectChatMlPrompt(
  messages: readonly LlamaRnCompletionMessage[],
  disableThinking: boolean,
): string {
  let prompt = "";
  for (const msg of messages) {
    prompt += `<|im_start|>${msg.role}\n${msg.content}<|im_end|>\n`;
  }
  prompt += "<|im_start|>assistant\n";
  if (disableThinking) {
    prompt += "<think>\n\n</think>\n\n";
  }
  return prompt;
}

export interface LlamaRnTokenData {
  token: string;
  /** Native top-K probabilities returned by `llama.rn` >= 0.13 when `n_probs > 0`. */
  completion_probabilities?: ReadonlyArray<LlamaRnCompletionTokenProb>;
  /** Optional top-K logprobs provided by a custom C++ JSI TurboModule seam. */
  top_logprobs?: ReadonlyArray<{ token?: string; logprob: number }> | Record<string, number>;
}

export interface LlamaRnCompletionResult {
  text: string;
  /** Filtered content text from `llama.rn` >= 0.13 (strips reasoning wrapper if present). */
  content?: string;
  tokens_predicted?: number;
  timings?: {
    prompt_ms?: number;
    predicted_ms?: number;
    predicted_per_second?: number;
  };
  stopped_eos?: boolean;
  stopped_limit?: boolean;
  interrupted?: boolean;
  completion_probabilities?: ReadonlyArray<LlamaRnCompletionTokenProb>;
  /** Optional pre-computed top-5 entropy metrics from a future custom C++ JSI TurboModule. */
  max_token_entropy?: number | null;
  prefix8_token_entropy?: number | null;
}

export interface LlamaRnContext {
  completion(
    params: LlamaRnCompletionParams,
    onToken?: (data: LlamaRnTokenData) => void,
  ): Promise<LlamaRnCompletionResult>;
  stopCompletion?(): Promise<void>;
  release(): Promise<void>;
}

export interface LlamaRnModuleBinding {
  initLlama(params: LlamaRnInitParams): Promise<LlamaRnContext>;
}

export type LlamaRnLoader = () => Promise<LlamaRnModuleBinding>;

export async function defaultLlamaRnLoader(): Promise<LlamaRnModuleBinding> {
  try {
    // Use a literal `require("llama.rn")` inside try/catch so Metro statically bundles
    // the native binding in release/EAS builds while Node.js unit tests (which pass a
    // mock loader) still load this pure-TypeScript file without error.
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const mod = require("llama.rn") as Partial<LlamaRnModuleBinding>;
    if (typeof mod.initLlama === "function") {
      return mod as LlamaRnModuleBinding;
    }
  } catch {
    // Handled below with an actionable error message.
  }
  throw new Error(
    "llama.rn native binding is unavailable in this runtime. " +
      "Build with Expo Dev Client or EAS (`eas build --platform android --profile preview`) " +
      "or pass a custom LlamaRnLoader.",
  );
}

export interface LlamaRnEngineOptions {
  loader?: LlamaRnLoader;
  nowMs?: () => number;
}

/**
 * In-process on-device GGUF engine wrapping `llama.rn` (`initLlama` + `completion`)
 * with iOS Metal / Android Vulkan GPU layer offload, GBNF JSON Schema response format,
 * live token callbacks, cancellation, and a clean JSI TurboModule upgrade seam for
 * top-5 logit entropy.
 */
export class LlamaRnLocalLlmEngine implements LocalLlmEngine {
  readonly runtimeId = "llama_rn";

  private readonly loader: LlamaRnLoader;
  private readonly nowMs: () => number;
  private readonly listeners = new Set<EngineStateListener>();

  private state: EngineState = { kind: "unloaded" };
  private context: LlamaRnContext | null = null;
  private loadedConfig: LocalModelConfig | null = null;
  private activeBackend: LlmBackend = "metal";
  private fellBackFromGpu = false;
  private completionTier: "jinja_schema" | "direct_schema" | "direct_unconstrained" =
    "jinja_schema";
  private closed = false;
  private cancelRequested = false;

  constructor(options: LlamaRnEngineOptions = {}) {
    this.loader = options.loader ?? defaultLlamaRnLoader;
    this.nowMs = options.nowMs ?? defaultNowMs;
  }

  getState(): EngineState {
    return this.state;
  }

  subscribe(listener: EngineStateListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private setState(next: EngineState): void {
    this.state = next;
    for (const listener of this.listeners) {
      listener(next);
    }
  }

  async loadModel(config: LocalModelConfig): Promise<void> {
    if (this.closed) {
      throw new Error("LlamaRnLocalLlmEngine is closed.");
    }
    validateLocalModelConfig(config);

    if (this.context) {
      await this.unload();
    }
    this.completionTier = "jinja_schema";

    const requestedBackend: LlmBackend = config.preferredBackend ?? "metal";
    const requestedGpuLayers =
      config.nGpuLayers ?? (requestedBackend === "cpu" ? 0 : 99);
    const allowCpuFallback = config.fallbackToCpu ?? true;

    this.setState({ kind: "loading", modelId: config.modelId, backend: requestedBackend });

    let binding: LlamaRnModuleBinding;
    try {
      binding = await this.loader();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.setState({ kind: "error", message: msg, modelId: config.modelId, recoverable: true });
      throw err;
    }

    const baseInit: LlamaRnInitParams = {
      model: config.modelPath,
      use_mlock: config.useMlock ?? false,
      n_ctx: config.nCtx ?? 2048,
      n_gpu_layers: requestedGpuLayers,
      ...(config.nThreads !== undefined ? { n_threads: config.nThreads } : {}),
    };

    try {
      this.context = await binding.initLlama(baseInit);
      this.loadedConfig = { ...config };
      this.activeBackend = requestedGpuLayers > 0 ? requestedBackend : "cpu";
      this.fellBackFromGpu = false;
      this.setState({
        kind: "ready",
        runtime: this.runtimeId,
        modelId: config.modelId,
        activeBackend: this.activeBackend,
        fellBackFromGpu: false,
        fallbackReason: null,
      });
    } catch (gpuErr) {
      if (requestedGpuLayers > 0 && allowCpuFallback) {
        const reason = gpuErr instanceof Error ? gpuErr.message : String(gpuErr);
        try {
          this.context = await binding.initLlama({ ...baseInit, n_gpu_layers: 0 });
          this.loadedConfig = { ...config, nGpuLayers: 0 };
          this.activeBackend = "cpu";
          this.fellBackFromGpu = true;
          this.setState({
            kind: "ready",
            runtime: this.runtimeId,
            modelId: config.modelId,
            activeBackend: "cpu",
            fellBackFromGpu: true,
            fallbackReason: reason,
          });
          return;
        } catch (cpuErr) {
          const msg = cpuErr instanceof Error ? cpuErr.message : String(cpuErr);
          this.setState({
            kind: "error",
            message: msg,
            modelId: config.modelId,
            recoverable: true,
          });
          throw cpuErr;
        }
      }
      const msg = gpuErr instanceof Error ? gpuErr.message : String(gpuErr);
      this.setState({ kind: "error", message: msg, modelId: config.modelId, recoverable: true });
      throw gpuErr;
    }
  }

  async generateConstrainedStream(
    options: ConstrainedGenerationOptions,
    onEvent: (event: LocalStreamEvent) => void,
  ): Promise<void> {
    if (this.closed || !this.context || !this.loadedConfig) {
      onEvent({
        type: "error",
        code: "ENGINE_NOT_LOADED",
        message: "Load an on-device GGUF model in Settings before running Offline-First mode.",
        recoverable: true,
      });
      return;
    }

    const cfg = this.loadedConfig;
    const ctx = this.context;
    const disableThinking = options.disableThinking ?? true;
    this.cancelRequested = false;

    this.setState({
      kind: "generating",
      runtime: this.runtimeId,
      modelId: cfg.modelId,
      activeBackend: this.activeBackend,
      fellBackFromGpu: this.fellBackFromGpu,
    });

    const startMs = this.nowMs();
    let ttftMs: number | null = null;
    let tokenIndex = 0;
    const tokenEntropies: number[] = [];

    const messages: LlamaRnCompletionMessage[] = [];
    if (options.systemPrompt && options.systemPrompt.trim().length > 0) {
      messages.push({ role: "system", content: options.systemPrompt });
    }
    if (options.history) {
      for (const turn of options.history) {
        const content = turn.content.trim();
        if ((turn.role === "user" || turn.role === "assistant") && content.length > 0) {
          messages.push({ role: turn.role, content });
        }
      }
    }
    messages.push({ role: "user", content: options.prompt });

    const baseSampling: Omit<LlamaRnCompletionParams, "messages" | "prompt"> = {
      n_predict: options.maxTokens ?? 512,
      temperature: options.jsonSchema ? 0.0 : (cfg.temperature ?? 0.7),
      top_k: cfg.topK ?? 40,
      top_p: cfg.topP ?? 0.95,
      n_probs: 5,
      post_sampling_probs: false,
    };

    const sanitizedSchemaObj = options.jsonSchema
      ? (sanitizeJsonSchemaForLlamaCpp(JSON.parse(options.jsonSchema)) as Record<
          string,
          unknown
        >)
      : null;
    const sanitizedSchemaStr = sanitizedSchemaObj
      ? JSON.stringify(sanitizedSchemaObj)
      : null;

    const buildTierParams = (
      tier: "jinja_schema" | "direct_schema" | "direct_unconstrained",
    ): LlamaRnCompletionParams => {
      if (tier === "jinja_schema") {
        const p: LlamaRnCompletionParams = {
          ...baseSampling,
          messages,
          enable_thinking: !disableThinking,
          reasoning_format: disableThinking ? "none" : "auto",
          chat_template_kwargs: { enable_thinking: !disableThinking },
        };
        if (sanitizedSchemaObj) {
          p.response_format = {
            type: "json_schema",
            json_schema: {
              name: "offline_first_contract",
              strict: true,
              schema: sanitizedSchemaObj,
            },
          };
        }
        return p;
      }

      const directPrompt = formatDirectChatMlPrompt(messages, disableThinking);
      const p: LlamaRnCompletionParams = {
        ...baseSampling,
        prompt: directPrompt,
        stop: ["<|im_end|>", "<|endoftext|>"],
      };
      if (tier === "direct_schema" && sanitizedSchemaStr) {
        p.json_schema = sanitizedSchemaStr;
      }
      return p;
    };

    const tiersToTry: Array<"jinja_schema" | "direct_schema" | "direct_unconstrained"> =
      sanitizedSchemaObj
        ? this.completionTier === "direct_unconstrained"
          ? ["direct_unconstrained"]
          : this.completionTier === "direct_schema"
            ? ["direct_schema", "direct_unconstrained"]
            : ["jinja_schema", "direct_schema", "direct_unconstrained"]
        : this.completionTier === "jinja_schema"
          ? ["jinja_schema", "direct_unconstrained"]
          : ["direct_unconstrained"];

    try {
      let result: LlamaRnCompletionResult | null = null;
      let lastError: unknown = null;

      for (const tier of tiersToTry) {
        const tierParams = buildTierParams(tier);
        try {
          result = await ctx.completion(tierParams, (data) => {
            if (ttftMs === null) {
              ttftMs = Math.max(0.0, this.nowMs() - startMs);
            }
            if (data.top_logprobs !== undefined) {
              const lps = extractTopLogprobsValues(data.top_logprobs);
              if (lps.length > 0) {
                tokenEntropies.push(computeTopKEntropy(lps));
              }
            } else if (
              data.completion_probabilities &&
              data.completion_probabilities.length > 0
            ) {
              for (const entry of data.completion_probabilities) {
                const probs = (entry.probs ?? []).map((p) => p.prob);
                if (probs.length > 0) {
                  tokenEntropies.push(computeTopKEntropyFromProbs(probs));
                }
              }
            }
            onEvent({
              type: "token",
              text: data.token,
              tokenIndex,
            });
            tokenIndex += 1;
          });
          this.completionTier = tier;
          lastError = null;
          break;
        } catch (tierErr) {
          lastError = tierErr;
          // Only fall back to a simpler completion tier if the native call failed
          // before streaming any tokens and was not cancelled by the user.
          if (tokenIndex > 0 || this.cancelRequested) {
            throw tierErr;
          }
        }
      }

      if (!result) {
        throw lastError ?? new Error("On-device completion failed.");
      }

      if (
        tokenEntropies.length === 0 &&
        result.completion_probabilities &&
        result.completion_probabilities.length > 0
      ) {
        for (const entry of result.completion_probabilities) {
          const probs = (entry.probs ?? []).map((p) => p.prob);
          if (probs.length > 0) {
            tokenEntropies.push(computeTopKEntropyFromProbs(probs));
          }
        }
      }

      const totalLatencyMs = Math.max(0.1, this.nowMs() - startMs);
      const tokenCount = result.tokens_predicted ?? Math.max(1, tokenIndex);
      const decodeTokensPerSec =
        result.timings?.predicted_per_second ??
        (totalLatencyMs > 0 ? tokenCount / (totalLatencyMs / 1000.0) : null);

      const computedMaxEntropy =
        tokenEntropies.length > 0 ? Math.max(...tokenEntropies) : null;
      const computedPrefix8Entropy =
        tokenEntropies.length > 0
          ? tokenEntropies.slice(0, 8).reduce((a, b) => a + b, 0) /
            Math.min(8, tokenEntropies.length)
          : null;

      const resolvedText =
        typeof result.content === "string" && result.content.trim().length > 0
          ? result.content
          : result.text;

      onEvent({
        type: "completed",
        fullText: resolvedText,
        tokenCount,
        ttftMs: ttftMs ?? result.timings?.prompt_ms ?? totalLatencyMs,
        totalLatencyMs,
        decodeTokensPerSec,
        meanTokenLogprob: null,
        maxTokenEntropy: result.max_token_entropy ?? computedMaxEntropy,
        prefix8TokenEntropy: result.prefix8_token_entropy ?? computedPrefix8Entropy,
        cancelled: Boolean(result.interrupted || this.cancelRequested),
      });
    } catch (err) {
      onEvent({
        type: "error",
        code: "LLAMA_RN_ERROR",
        message: err instanceof Error ? err.message : String(err),
        recoverable: true,
      });
    } finally {
      if (!this.closed && this.context && this.loadedConfig) {
        this.setState({
          kind: "ready",
          runtime: this.runtimeId,
          modelId: this.loadedConfig.modelId,
          activeBackend: this.activeBackend,
          fellBackFromGpu: this.fellBackFromGpu,
        });
      }
    }
  }

  async cancelActiveGeneration(): Promise<void> {
    this.cancelRequested = true;
    if (this.context?.stopCompletion) {
      await this.context.stopCompletion();
    }
  }

  async unload(): Promise<void> {
    this.cancelRequested = true;
    this.completionTier = "jinja_schema";
    const ctx = this.context;
    this.context = null;
    this.loadedConfig = null;
    if (ctx) {
      await ctx.release();
    }
    this.setState({ kind: "unloaded" });
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    await this.unload();
  }
}

// ---------------------------------------------------------------------------
// OpenAI-compatible llama-server HTTP engine (with top-5 entropy & 400 fallback)
// ---------------------------------------------------------------------------

export interface OpenAiCompatEngineOptions {
  fetchFn?: typeof fetch;
  nowMs?: () => number;
}

interface ParsedOpenAiCompletion {
  content: string;
  completionTokens: number | null;
  meanLogprob: number | null;
  maxTokenEntropy: number | null;
  prefix8TokenEntropy: number | null;
}

/**
 * Local LLM engine backed by an OpenAI-compatible `llama-server` HTTP endpoint
 * (for example `http://127.0.0.1:8080/v1` via iOS Simulator, LAN, or `adb reverse`).
 *
 * Sends `chat_template_kwargs.enable_thinking = false`, `logprobs = true`, `top_logprobs = 5`,
 * and `response_format.type = "json_schema"` with automatic HTTP 400 fallback to `json_object`.
 * Parses top-5 logprobs into exact renormalized Shannon `maxTokenEntropy` and `prefix8TokenEntropy`.
 */
export class OpenAiCompatLocalLlmEngine implements LocalLlmEngine {
  readonly runtimeId = "llama_server_http";

  private readonly fetchFn: typeof fetch;
  private readonly nowMs: () => number;
  private readonly listeners = new Set<EngineStateListener>();

  private state: EngineState = { kind: "unloaded" };
  private loadedConfig: LocalModelConfig | null = null;
  private activeAbortController: AbortController | null = null;
  private closed = false;

  constructor(options: OpenAiCompatEngineOptions = {}) {
    this.fetchFn = options.fetchFn ?? globalThis.fetch.bind(globalThis);
    this.nowMs = options.nowMs ?? defaultNowMs;
  }

  static normalizeBaseUrl(raw: string): string {
    const trimmed = raw.trim().replace(/\/+$/, "");
    return trimmed.endsWith("/v1") ? trimmed : `${trimmed}/v1`;
  }

  getState(): EngineState {
    return this.state;
  }

  subscribe(listener: EngineStateListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private setState(next: EngineState): void {
    this.state = next;
    for (const listener of this.listeners) {
      listener(next);
    }
  }

  async loadModel(config: LocalModelConfig): Promise<void> {
    if (this.closed) {
      throw new Error("OpenAiCompatLocalLlmEngine is closed.");
    }
    validateLocalModelConfig(config);

    const baseUrl = OpenAiCompatLocalLlmEngine.normalizeBaseUrl(config.modelPath);
    const backend: LlmBackend = config.preferredBackend ?? "http";
    this.setState({ kind: "loading", modelId: config.modelId, backend });

    const healthy = await this.probeServerHealth(baseUrl);
    if (!healthy) {
      const msg =
        `Could not reach llama-server at ${baseUrl}. ` +
        "Start llama-server with --reasoning-budget 0 and confirm host connectivity.";
      this.setState({ kind: "error", message: msg, modelId: config.modelId, recoverable: true });
      throw new Error(msg);
    }

    this.loadedConfig = { ...config, modelPath: baseUrl, preferredBackend: backend };
    this.setState({
      kind: "ready",
      runtime: this.runtimeId,
      modelId: config.modelId,
      activeBackend: backend,
    });
  }

  async generateConstrainedStream(
    options: ConstrainedGenerationOptions,
    onEvent: (event: LocalStreamEvent) => void,
  ): Promise<void> {
    const cfg = this.loadedConfig;
    if (this.closed || !cfg) {
      onEvent({
        type: "error",
        code: "ENGINE_NOT_LOADED",
        message: "Connect to llama-server in Settings before running Offline-First mode.",
        recoverable: true,
      });
      return;
    }

    const startMs = this.nowMs();
    const backend = cfg.preferredBackend ?? "http";
    this.setState({
      kind: "generating",
      runtime: this.runtimeId,
      modelId: cfg.modelId,
      activeBackend: backend,
    });

    try {
      const parsed = await this.executeCompletionWithFallback(
        cfg,
        options.prompt,
        options.systemPrompt ?? null,
        options.history ?? null,
        options.maxTokens ?? 512,
        options.jsonSchema ?? null,
        options.disableThinking ?? true,
      );
      const totalLatencyMs = Math.max(0.1, this.nowMs() - startMs);
      const tokenCount =
        parsed.completionTokens ??
        Math.max(1, parsed.content.trim().split(/\s+/).filter(Boolean).length);
      const decodeTokensPerSec =
        totalLatencyMs > 0 ? tokenCount / (totalLatencyMs / 1000.0) : null;

      onEvent({ type: "token", text: parsed.content, tokenIndex: 0 });
      onEvent({
        type: "completed",
        fullText: parsed.content,
        tokenCount,
        ttftMs: totalLatencyMs,
        totalLatencyMs,
        decodeTokensPerSec,
        meanTokenLogprob: parsed.meanLogprob,
        maxTokenEntropy: parsed.maxTokenEntropy,
        prefix8TokenEntropy: parsed.prefix8TokenEntropy,
        cancelled: false,
      });
    } catch (err) {
      const aborted = err instanceof Error && err.name === "AbortError";
      onEvent({
        type: "error",
        code: aborted ? "GENERATION_CANCELLED" : "LLAMA_SERVER_ERROR",
        message: err instanceof Error ? err.message : "llama-server request failed",
        recoverable: true,
      });
    } finally {
      this.activeAbortController = null;
      if (!this.closed && this.loadedConfig) {
        this.setState({
          kind: "ready",
          runtime: this.runtimeId,
          modelId: this.loadedConfig.modelId,
          activeBackend: this.loadedConfig.preferredBackend ?? "http",
        });
      }
    }
  }

  async cancelActiveGeneration(): Promise<void> {
    if (this.activeAbortController) {
      this.activeAbortController.abort();
      this.activeAbortController = null;
    }
  }

  async unload(): Promise<void> {
    await this.cancelActiveGeneration();
    this.loadedConfig = null;
    this.setState({ kind: "unloaded" });
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    await this.unload();
  }

  private async executeCompletionWithFallback(
    cfg: LocalModelConfig,
    prompt: string,
    systemPrompt: string | null,
    history: readonly ChatHistoryMessage[] | null,
    maxTokens: number,
    jsonSchema: string | null,
    disableThinking: boolean,
  ): Promise<ParsedOpenAiCompletion> {
    const url = `${cfg.modelPath.replace(/\/+$/, "")}/chat/completions`;
    const primaryBody = this.buildRequestBody({
      cfg,
      prompt,
      systemPrompt,
      history,
      maxTokens,
      jsonSchema,
      useJsonSchemaFormat: jsonSchema !== null,
      disableThinking,
      includeLogprobs: true,
    });
    const primaryResp = await this.sendPost(url, primaryBody);
    if (primaryResp.status === 400 && jsonSchema !== null) {
      const fallbackBody = this.buildRequestBody({
        cfg,
        prompt,
        systemPrompt,
        history,
        maxTokens,
        jsonSchema,
        useJsonSchemaFormat: false,
        disableThinking,
        includeLogprobs: false,
      });
      const fallbackResp = await this.sendPost(url, fallbackBody);
      if (!fallbackResp.ok) {
        throw new Error(`HTTP ${fallbackResp.status}: ${fallbackResp.body}`);
      }
      return OpenAiCompatLocalLlmEngine.parseOpenAiResponse(fallbackResp.body);
    }
    if (!primaryResp.ok) {
      throw new Error(`HTTP ${primaryResp.status}: ${primaryResp.body}`);
    }
    return OpenAiCompatLocalLlmEngine.parseOpenAiResponse(primaryResp.body);
  }

  private async sendPost(
    url: string,
    bodyJson: string,
  ): Promise<{ status: number; ok: boolean; body: string }> {
    const controller = new AbortController();
    this.activeAbortController = controller;
    const resp = await this.fetchFn(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: bodyJson,
      signal: controller.signal,
    });
    const body = await resp.text();
    return { status: resp.status, ok: resp.ok, body };
  }

  private buildRequestBody(args: {
    cfg: LocalModelConfig;
    prompt: string;
    systemPrompt: string | null;
    history: readonly ChatHistoryMessage[] | null;
    maxTokens: number;
    jsonSchema: string | null;
    useJsonSchemaFormat: boolean;
    disableThinking: boolean;
    includeLogprobs: boolean;
  }): string {
    const messages: Array<{ role: string; content: string }> = [];
    if (args.systemPrompt && args.systemPrompt.trim().length > 0) {
      messages.push({ role: "system", content: args.systemPrompt });
    }
    if (args.history) {
      for (const turn of args.history) {
        const content = turn.content.trim();
        if ((turn.role === "user" || turn.role === "assistant") && content.length > 0) {
          messages.push({ role: turn.role, content });
        }
      }
    }
    messages.push({ role: "user", content: args.prompt });

    const payload: Record<string, unknown> = {
      model: args.cfg.modelId,
      messages,
      temperature:
        args.useJsonSchemaFormat || args.jsonSchema !== null
          ? 0.0
          : (args.cfg.temperature ?? 0.7),
      max_tokens: args.maxTokens,
    };

    if (args.includeLogprobs) {
      payload.logprobs = true;
      payload.top_logprobs = 5;
    }
    if (args.disableThinking) {
      payload.chat_template_kwargs = { enable_thinking: false };
    }
    if (args.useJsonSchemaFormat && args.jsonSchema !== null) {
      payload.response_format = {
        type: "json_schema",
        json_schema: {
          name: "offline_first_contract",
          strict: true,
          schema: JSON.parse(args.jsonSchema),
        },
      };
    } else if (args.jsonSchema !== null) {
      payload.response_format = { type: "json_object" };
    }

    return JSON.stringify(payload);
  }

  static parseOpenAiResponse(body: string): ParsedOpenAiCompletion {
    const root = JSON.parse(body) as Record<string, unknown>;
    const choices = root.choices;
    if (!Array.isArray(choices) || choices.length === 0) {
      throw new Error("Missing or empty choices in OpenAI response.");
    }
    const first = choices[0] as Record<string, unknown>;
    const message = first.message as Record<string, unknown> | undefined;
    const content = message?.content;
    if (typeof content !== "string") {
      throw new Error("Missing message.content in OpenAI response.");
    }

    const usage = root.usage as Record<string, unknown> | undefined;
    const completionTokens =
      typeof usage?.completion_tokens === "number" && Number.isFinite(usage.completion_tokens)
        ? Math.trunc(usage.completion_tokens)
        : null;

    const logprobsObj = first.logprobs as Record<string, unknown> | undefined;
    const logprobsContent = Array.isArray(logprobsObj?.content)
      ? (logprobsObj.content as Array<Record<string, unknown>>)
      : null;

    let meanLogprob: number | null = null;
    let maxTokenEntropy: number | null = null;
    let prefix8TokenEntropy: number | null = null;

    if (logprobsContent && logprobsContent.length > 0) {
      const tokenLogprobs: number[] = [];
      const tokenEntropies: number[] = [];
      for (const item of logprobsContent) {
        if (!item || typeof item !== "object") continue;
        if (typeof item.logprob === "number" && Number.isFinite(item.logprob)) {
          tokenLogprobs.push(item.logprob);
        }
        const topValues = extractTopLogprobsValues(item.top_logprobs);
        if (topValues.length > 0) {
          tokenEntropies.push(computeTopKEntropy(topValues));
        }
      }
      if (tokenLogprobs.length > 0) {
        meanLogprob =
          tokenLogprobs.reduce((sum, lp) => sum + lp, 0) / tokenLogprobs.length;
      }
      if (tokenEntropies.length > 0) {
        maxTokenEntropy = Math.max(...tokenEntropies);
        const prefixCount = Math.min(8, tokenEntropies.length);
        let prefixSum = 0.0;
        for (let i = 0; i < prefixCount; i += 1) {
          prefixSum += tokenEntropies[i];
        }
        prefix8TokenEntropy = prefixSum / prefixCount;
      }
    }

    return {
      content,
      completionTokens,
      meanLogprob,
      maxTokenEntropy,
      prefix8TokenEntropy,
    };
  }

  private async probeServerHealth(baseUrl: string): Promise<boolean> {
    const rootUrl = baseUrl.replace(/\/v1$/, "").replace(/\/+$/, "");
    const candidates = [`${rootUrl}/health`, `${baseUrl}/models`];
    for (const url of candidates) {
      try {
        const resp = await this.fetchFn(url, { method: "GET" });
        if (resp.ok) return true;
      } catch {
        // Try next health endpoint.
      }
    }
    return false;
  }
}
