package com.hybridai.router.ondevice

import kotlinx.serialization.Serializable

@Serializable
data class ModelSpec(
    val id: String,
    val displayName: String,
    val fileName: String,
    val downloadUrl: String,
    val expectedSizeBytes: Long,
    val sha256: String?,
    val minFreeRamMb: Int,
    val recommendedMaxTokens: Int,
    val requiresAuth: Boolean,
    val huggingFaceRepo: String,
    val quantization: String,
    val draftSchemaOrder: String = "draft_first",
)

/**
 * Verified HuggingFace `litert-community` on-device `.litertlm` catalog.
 *
 * Weights are downloaded externally into `context.filesDir/models/` or sideloaded via `adb push` —
 * NEVER bundled inside APK `assets/` or `res/raw/`.
 */
object ModelCatalog {

    val QWEN3_0_6B: ModelSpec = ModelSpec(
        id = "qwen3-0.6b",
        displayName = "Qwen3 0.6B (LiteRT-LM)",
        fileName = "Qwen3-0.6B.litertlm",
        downloadUrl = "https://huggingface.co/litert-community/Qwen3-0.6B/resolve/main/Qwen3-0.6B.litertlm",
        expectedSizeBytes = 613_722_264L,
        sha256 = "c5f39b4191926786c3e6668b62af4d6eb15248dfc7a5348252a9b406f33f2108",
        minFreeRamMb = 1536,
        recommendedMaxTokens = 2048,
        requiresAuth = false,
        huggingFaceRepo = "litert-community/Qwen3-0.6B",
        quantization = "INT4/INT8",
    )

    val GEMMA3_1B_IT_INT4: ModelSpec = ModelSpec(
        id = "gemma3-1b-it-int4",
        displayName = "Gemma 3 1B IT INT4 (LiteRT-LM)",
        fileName = "gemma3-1b-it-int4.litertlm",
        downloadUrl = "https://huggingface.co/litert-community/Gemma3-1B-IT/resolve/main/gemma3-1b-it-int4.litertlm",
        expectedSizeBytes = 584_417_280L,
        sha256 = null, // Gated repo: pass HF Bearer token or sideload with explicit expectedSha256
        minFreeRamMb = 1536,
        recommendedMaxTokens = 2048,
        requiresAuth = true,
        huggingFaceRepo = "litert-community/Gemma3-1B-IT",
        quantization = "INT4",
    )

    val GEMMA4_E2B_IT: ModelSpec = ModelSpec(
        id = "gemma-4-e2b-it",
        displayName = "Gemma 4 E2B IT (LiteRT-LM)",
        fileName = "gemma-4-E2B-it.litertlm",
        downloadUrl = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm",
        expectedSizeBytes = 2_588_147_712L,
        sha256 = "181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c",
        minFreeRamMb = 3584,
        recommendedMaxTokens = 4096,
        requiresAuth = false,
        huggingFaceRepo = "litert-community/gemma-4-E2B-it-litert-lm",
        quantization = "INT4",
    )

    val OFFLINE_FIRST_QWEN3_1_7B_Q4KM: ModelSpec = ModelSpec(
        id = "offline-first-qwen3-1.7b-v30-q4km",
        displayName = "Offline-First Qwen3 1.7B v3.0 (GGUF Q4_K_M)",
        fileName = "qwen3_1_7b_offline_first_v30_grpo-imatrix-Q4_K_M.gguf",
        downloadUrl = "https://huggingface.co/adriczuczka/offline-first-qwen3-gguf/resolve/1.7b-v3.0/qwen3-1.7b-offline-first-imatrix-Q4_K_M.gguf",
        expectedSizeBytes = 1_107_414_816L,
        sha256 = "3d6cdfc514679a333312ef0b0676f1acbd491f3170e0f9953d456ba2e0f08ffc",
        minFreeRamMb = 1536,
        recommendedMaxTokens = 2048,
        requiresAuth = false,
        huggingFaceRepo = "adriczuczka/offline-first-qwen3-gguf",
        quantization = "imatrix-Q4_K_M",
        draftSchemaOrder = "plan_first",
    )

    val OFFLINE_FIRST_QWEN3_4B_Q4KM: ModelSpec = ModelSpec(
        id = "offline-first-qwen3-4b-v12-q4km",
        displayName = "Offline-First Qwen3 4B v1.2 (GGUF Q4_K_M)",
        fileName = "qwen3_4b_offline_first_v12_grpo-imatrix-Q4_K_M.gguf",
        downloadUrl = "https://huggingface.co/adriczuczka/offline-first-qwen3-gguf/resolve/4b-v1.2/qwen3-4b-offline-first-imatrix-Q4_K_M.gguf",
        expectedSizeBytes = 2_497_288_224L,
        sha256 = "8f98a43ad21a1c1c7823a50c376288d8edcc7ee5bf0e0c232cd46645272825cc",
        // llama.cpp memory-maps GGUF weights from flash (LLAMA_LOAD_MODE_MMAP), so only KV cache +
        // compute buffers allocate anonymous RAM and Android reclaims cached apps on demand.
        minFreeRamMb = 1792,
        recommendedMaxTokens = 2048,
        requiresAuth = false,
        huggingFaceRepo = "adriczuczka/offline-first-qwen3-gguf",
        quantization = "imatrix-Q4_K_M",
        draftSchemaOrder = "draft_first",
    )

    val ALL: List<ModelSpec> = listOf(
        QWEN3_0_6B,
        GEMMA3_1B_IT_INT4,
        GEMMA4_E2B_IT,
    )

    /**
     * Local GGUF models for `llama-server` HTTP or standalone `llama.cpp` JNI runtimes.
     * Kept separate from [ALL] so the LiteRT-LM downloadable catalog contract stays unchanged.
     */
    val GGUF_MODELS: List<ModelSpec> = listOf(
        OFFLINE_FIRST_QWEN3_1_7B_Q4KM,
        OFFLINE_FIRST_QWEN3_4B_Q4KM,
    )

    val DEFAULT: ModelSpec = QWEN3_0_6B

    fun findById(modelId: String): ModelSpec? =
        (ALL + GGUF_MODELS).firstOrNull { it.id == modelId }
}
