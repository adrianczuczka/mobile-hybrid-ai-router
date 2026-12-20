#include <jni.h>

#ifdef __ANDROID__
#include <android/log.h>
#include <dlfcn.h>
#define LOG_TAG "LlamaOfflineJni"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#else
#include <cstdio>
#define LOGI(...) do { std::fprintf(stderr, "[LlamaOfflineJni INFO] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#define LOGE(...) do { std::fprintf(stderr, "[LlamaOfflineJni ERROR] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

#if defined(__ANDROID__) && defined(GGML_USE_VULKAN) && (__ANDROID_API__ < 29)
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan_core.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "llama.h"
#include "json.h"
#include "json-schema-to-grammar.h"

#if defined(__ANDROID__) && defined(GGML_USE_VULKAN) && (__ANDROID_API__ < 29)
// Android NDK API 24-28 libvulkan.so stubs do not export Vulkan 1.1 vkGetPhysicalDeviceFeatures2,
// while ggml-vulkan.cpp calls it directly. Resolve dynamically from system libvulkan.so on Android
// 10+ (preserving full Vulkan 1.1-1.4 feature probing) and fall back cleanly on API 24-28.
extern "C" __attribute__((visibility("hidden")))
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFeatures2(
    VkPhysicalDevice physicalDevice,
    VkPhysicalDeviceFeatures2 * pFeatures
) {
    static std::once_flag init_flag;
    static PFN_vkGetPhysicalDeviceFeatures2 real_fn2 = nullptr;
    static PFN_vkGetPhysicalDeviceFeatures real_fn1 = nullptr;
    std::call_once(init_flag, []() {
        void * lib = dlopen("libvulkan.so", RTLD_LAZY | RTLD_NOLOAD);
        if (lib == nullptr) {
            lib = dlopen("libvulkan.so", RTLD_LAZY);
        }
        if (lib != nullptr) {
            real_fn2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
                dlsym(lib, "vkGetPhysicalDeviceFeatures2")
            );
            if (real_fn2 == nullptr) {
                real_fn2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
                    dlsym(lib, "vkGetPhysicalDeviceFeatures2KHR")
                );
            }
            real_fn1 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(
                dlsym(lib, "vkGetPhysicalDeviceFeatures")
            );
        }
    });
    if (real_fn2 != nullptr) {
        real_fn2(physicalDevice, pFeatures);
    } else if (real_fn1 != nullptr && pFeatures != nullptr) {
        real_fn1(physicalDevice, &pFeatures->features);
    }
}
#endif

namespace {

struct OfflineLlamaSession {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    int32_t n_ctx = 4096;
    bool used_gpu = false;
    std::vector<llama_token> cached_tokens;
    std::atomic<bool> cancel_requested{false};
    std::mutex generate_mutex;

    ~OfflineLlamaSession() {
        std::lock_guard<std::mutex> lock(generate_mutex);
        if (ctx != nullptr) {
            llama_free(ctx);
            ctx = nullptr;
        }
        if (model != nullptr) {
            llama_model_free(model);
            model = nullptr;
        }
    }
};

std::string jstring_to_utf8(JNIEnv * env, jstring value) {
    if (value == nullptr) return "";
    const char * chars = env->GetStringUTFChars(value, nullptr);
    if (chars == nullptr) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(value, chars);
    return out;
}

/**
 * Extracts the largest valid UTF-8 prefix from [buf] so JNI NewStringUTF never receives
 * a truncated multi-byte character (which triggers CheckJNI aborts on Android ART).
 * Any incomplete trailing UTF-8 bytes remain in [buf] for the next token.
 */
std::string pop_valid_utf8_prefix(std::string & buf) {
    if (buf.empty()) return "";
    const size_t n = buf.size();
    size_t i = 0;
    size_t valid_end = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(buf[i]);
        size_t seq_len = 1;
        if ((c & 0x80) == 0x00) {
            seq_len = 1;
        } else if ((c & 0xE0) == 0xC0) {
            seq_len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            seq_len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            seq_len = 4;
        } else {
            // Invalid leading byte; replace with '?' so UTF-8 stays clean
            buf[i] = '?';
            seq_len = 1;
        }
        if (i + seq_len > n) {
            break;  // Incomplete multi-byte sequence at tail; wait for next token
        }
        bool ok = true;
        for (size_t k = 1; k < seq_len; ++k) {
            if ((static_cast<unsigned char>(buf[i + k]) & 0xC0) != 0x80) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            buf[i] = '?';
            i += 1;
        } else {
            i += seq_len;
        }
        valid_end = i;
    }
    if (valid_end == 0) return "";
    std::string ready = buf.substr(0, valid_end);
    buf.erase(0, valid_end);
    return ready;
}

/**
 * Computes chosen-token logprob log(p[tok]) and exact top-5 renormalized Shannon entropy H(p_top5)
 * (in nats, bounded by ln(5) = 1.6094) matching `offline_first_llm/uncertainty.py:token_entropy`
 * and `llama-server` `top_logprobs=5` so the companion uncertainty calibrator receives identical
 * feature distributions across HF eval, llama-server HTTP, and Android JNI.
 */
void compute_token_uncertainty(
    const float * logits,
    int32_t n_vocab,
    llama_token chosen_token,
    double & out_logprob,
    double & out_entropy
) {
    out_logprob = 0.0;
    out_entropy = 0.0;
    if (logits == nullptr || n_vocab <= 0) return;

    // Single pass to find top-5 logits (descending) for exact top-5 renormalized entropy
    constexpr int kTopK = 5;
    float top_k[kTopK];
    int top_count = 0;
    for (int i = 0; i < kTopK; ++i) {
        top_k[i] = -std::numeric_limits<float>::infinity();
    }

    for (int32_t v = 0; v < n_vocab; ++v) {
        const float lv = logits[v];
        if (!std::isfinite(lv)) continue;
        if (top_count < kTopK || lv > top_k[kTopK - 1]) {
            int pos = top_count < kTopK ? top_count++ : kTopK - 1;
            while (pos > 0 && lv > top_k[pos - 1]) {
                top_k[pos] = top_k[pos - 1];
                --pos;
            }
            top_k[pos] = lv;
        }
    }
    if (top_count == 0 || !std::isfinite(top_k[0])) return;

    const float max_logit = top_k[0];

    // Exact top-5 renormalized Shannon entropy (log_z cancels out in logit - max_logit)
    double top_sum_exp = 0.0;
    double top_weighted = 0.0;
    for (int i = 0; i < top_count; ++i) {
        const double shifted = static_cast<double>(top_k[i] - max_logit);
        const double w = std::exp(shifted);
        top_sum_exp += w;
        top_weighted += w * shifted;
    }
    if (top_sum_exp > 0.0) {
        out_entropy = std::max(0.0, std::log(top_sum_exp) - (top_weighted / top_sum_exp));
    }

    // Chosen-token log-probability over full vocab (fast tail cutoff exp(-16) ~ 1.1e-7)
    if (chosen_token >= 0 && chosen_token < n_vocab) {
        const float cutoff = max_logit - 16.0f;
        double sum_exp = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            const float lv = logits[v];
            if (lv < cutoff) continue;
            sum_exp += std::exp(static_cast<double>(lv - max_logit));
        }
        if (sum_exp > 0.0) {
            out_logprob = static_cast<double>(logits[chosen_token] - max_logit) - std::log(sum_exp);
        }
    }
}

std::string format_qwen3_chat(
    const std::string & system_prompt,
    const std::string & user_prompt,
    bool disable_thinking
) {
    std::string prompt;
    if (!system_prompt.empty()) {
        prompt += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
    }
    prompt += "<|im_start|>user\n" + user_prompt + "<|im_end|>\n<|im_start|>assistant\n";
    if (disable_thinking) {
        // Matches Qwen3 enable_thinking=False chat template prefix
        prompt += "<think>\n\n</think>\n\n";
    }
    return prompt;
}

void batch_set_tokens(
    llama_batch_ext * batch,
    const llama_token * tokens,
    int32_t n_tokens,
    llama_pos pos_0
) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = pos_0 + i;
        llama_batch_ext_set_pos(batch, idx, &pos);
    }
    if (n_tokens > 0) {
        llama_batch_ext_set_output_logits(batch, n_tokens - 1, true);
    }
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_hybridai_router_ondevice_RealLlamaCppNativeBridge_nativeLoadModel(
    JNIEnv * env,
    jobject /* thiz */,
    jstring j_model_path,
    jint n_ctx,
    jint n_threads,
    jint n_gpu_layers
) {
    static std::once_flag backend_init_flag;
    std::call_once(backend_init_flag, []() {
        llama_backend_init();
    });

    const std::string model_path = jstring_to_utf8(env, j_model_path);
    const bool gpu_backend_present = llama_supports_gpu_offload();
    int32_t active_gpu_layers = (n_gpu_layers > 0 && gpu_backend_present) ? n_gpu_layers : 0;

    auto try_init_session = [&](int32_t ngl) -> std::pair<llama_model *, llama_context *> {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = ngl;
        mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
        llama_model * m = llama_model_load_from_file(model_path.c_str(), mparams);
        if (m == nullptr) {
            return {nullptr, nullptr};
        }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = n_ctx > 0 ? n_ctx : 2048;
        cparams.n_threads = n_threads > 0 ? n_threads : 4;
        cparams.n_threads_batch = cparams.n_threads;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_context * c = llama_init_from_model(m, cparams);
        if (c == nullptr) {
            llama_model_free(m);
            return {nullptr, nullptr};
        }
        return {m, c};
    };

    auto [model, ctx] = try_init_session(active_gpu_layers);
    if (model == nullptr && active_gpu_layers > 0) {
        LOGE("Vulkan GPU initialization failed for %s (ngl=%d); falling back to CPU.",
             model_path.c_str(), active_gpu_layers);
        active_gpu_layers = 0;
        std::tie(model, ctx) = try_init_session(0);
    }
    if (model == nullptr || ctx == nullptr) {
        LOGE("Failed to load GGUF model: %s", model_path.c_str());
        return 0L;
    }

    auto * session = new OfflineLlamaSession();
    session->model = model;
    session->ctx = ctx;
    session->n_ctx = n_ctx > 0 ? n_ctx : 2048;
    session->used_gpu = (active_gpu_layers > 0);
    LOGI("Loaded GGUF model (%s) n_ctx=%d n_threads=%d n_gpu_layers=%d used_gpu=%d",
         model_path.c_str(), session->n_ctx, n_threads > 0 ? n_threads : 4,
         active_gpu_layers, session->used_gpu ? 1 : 0);
    return reinterpret_cast<jlong>(session);
}

JNIEXPORT jboolean JNICALL
Java_com_hybridai_router_ondevice_RealLlamaCppNativeBridge_nativeIsUsingGpu(
    JNIEnv * /* env */,
    jobject /* thiz */,
    jlong handle
) {
    auto * session = reinterpret_cast<OfflineLlamaSession *>(handle);
    return (session != nullptr && session->used_gpu) ? JNI_TRUE : JNI_FALSE;
}

/**
 * Generates tokens with optional GBNF JSON Schema constrained decoding, live UTF-8-safe
 * token callback, and per-token logprob/entropy metrics written to [j_out_stats]:
 *   out_stats[0] = mean_token_logprob
 *   out_stats[1] = max_token_entropy
 *   out_stats[2] = prefix8_mean_entropy
 *   out_stats[3] = generated_token_count
 *   out_stats[4] = cancelled_flag (1.0 if cancelled, else 0.0)
 */
JNIEXPORT jstring JNICALL
Java_com_hybridai_router_ondevice_RealLlamaCppNativeBridge_nativeGenerateStream(
    JNIEnv * env,
    jobject /* thiz */,
    jlong handle,
    jstring j_system_prompt,
    jstring j_user_prompt,
    jint max_tokens,
    jfloat temperature,
    jstring j_json_schema,
    jboolean disable_thinking,
    jobject j_token_listener,
    jdoubleArray j_out_stats
) {
    auto * session = reinterpret_cast<OfflineLlamaSession *>(handle);
    if (session == nullptr || session->ctx == nullptr || session->model == nullptr) {
        return env->NewStringUTF("");
    }

    std::lock_guard<std::mutex> lock(session->generate_mutex);
    session->cancel_requested.store(false);

    jmethodID on_token_method = nullptr;
    if (j_token_listener != nullptr) {
        jclass listener_cls = env->GetObjectClass(j_token_listener);
        if (listener_cls != nullptr) {
            on_token_method = env->GetMethodID(listener_cls, "onToken", "(Ljava/lang/String;I)Z");
            env->DeleteLocalRef(listener_cls);
        }
    }

    const std::string sys = jstring_to_utf8(env, j_system_prompt);
    const std::string usr = jstring_to_utf8(env, j_user_prompt);
    const std::string schema_str = jstring_to_utf8(env, j_json_schema);
    const std::string full_prompt = format_qwen3_chat(sys, usr, disable_thinking == JNI_TRUE);

    const llama_vocab * vocab = llama_model_get_vocab(session->model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> prompt_tokens(full_prompt.size() + 32);
    int n_prompt = llama_tokenize(
        vocab,
        full_prompt.c_str(),
        static_cast<int32_t>(full_prompt.size()),
        prompt_tokens.data(),
        static_cast<int32_t>(prompt_tokens.size()),
        true,
        true
    );
    if (n_prompt < 0) {
        prompt_tokens.resize(static_cast<size_t>(-n_prompt));
        n_prompt = llama_tokenize(
            vocab,
            full_prompt.c_str(),
            static_cast<int32_t>(full_prompt.size()),
            prompt_tokens.data(),
            static_cast<int32_t>(prompt_tokens.size()),
            true,
            true
        );
    }
    if (n_prompt <= 0) {
        LOGE("Tokenization failed for prompt (n_prompt=%d)", n_prompt);
        return env->NewStringUTF("");
    }
    prompt_tokens.resize(static_cast<size_t>(n_prompt));

    if (n_prompt >= session->n_ctx) {
        LOGE("Prompt length %d exceeds n_ctx %d", n_prompt, session->n_ctx);
        return env->NewStringUTF("");
    }

    llama_batch_ext * batch = llama_batch_ext_init(session->ctx);
    if (batch == nullptr) {
        LOGE("Failed to allocate llama_batch_ext");
        return env->NewStringUTF("");
    }

    // Reuse KV cache across turns for the shared static system prompt prefix (leaves >= 1 token to decode).
    size_t common_len = 0;
    const size_t max_common = std::min(
        session->cached_tokens.size(),
        prompt_tokens.size() > 0 ? prompt_tokens.size() - 1 : static_cast<size_t>(0)
    );
    while (common_len < max_common && session->cached_tokens[common_len] == prompt_tokens[common_len]) {
        common_len += 1;
    }

    llama_memory_t mem = llama_get_memory(session->ctx);
    if (common_len > 0) {
        if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(common_len), -1)) {
            llama_memory_clear(mem, true);
            common_len = 0;
            session->cached_tokens.clear();
        } else {
            session->cached_tokens.resize(common_len);
        }
    } else {
        llama_memory_clear(mem, true);
        session->cached_tokens.clear();
    }

    // Decode remaining prompt tokens in responsive chunks so cancellation is prompt.
    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(session->ctx));
    const int32_t chunk_size = std::min<int32_t>(n_batch > 0 ? n_batch : 512, 256);
    llama_pos cur_pos = static_cast<llama_pos>(common_len);
    for (int32_t offset = static_cast<int32_t>(common_len); offset < n_prompt; offset += chunk_size) {
        if (session->cancel_requested.load()) {
            llama_batch_ext_free(batch);
            return env->NewStringUTF("");
        }
        const int32_t count = std::min(chunk_size, n_prompt - offset);
        batch_set_tokens(batch, prompt_tokens.data() + offset, count, cur_pos);
        if (llama_process(session->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            LOGE("Prompt decode failed at offset=%d count=%d", offset, count);
            llama_memory_clear(mem, true);
            session->cached_tokens.clear();
            llama_batch_ext_free(batch);
            return env->NewStringUTF("");
        }
        session->cached_tokens.insert(
            session->cached_tokens.end(),
            prompt_tokens.begin() + offset,
            prompt_tokens.begin() + offset + count
        );
        cur_pos += count;
    }

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);

    if (!schema_str.empty()) {
        try {
            const common_json parsed_schema = common_json::parse(schema_str);
            const std::string gbnf = json_schema_to_grammar(parsed_schema, true);
            llama_sampler_chain_add(smpl, llama_sampler_init_grammar(vocab, gbnf.c_str(), "root"));
        } catch (const std::exception & ex) {
            LOGE("JSON schema grammar compilation failed: %s", ex.what());
        }
    }

    if (temperature <= 0.0f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    std::string full_output;
    std::string utf8_pending;
    double sum_logprob = 0.0;
    double max_entropy = 0.0;
    double prefix8_sum_entropy = 0.0;
    int32_t prefix8_count = 0;
    int32_t generated_count = 0;
    bool cancelled = false;

    const int32_t max_allowed = std::max<int32_t>(1, session->n_ctx - n_prompt - 1);
    const int32_t limit = std::min(max_tokens > 0 ? max_tokens : 512, max_allowed);

    for (int32_t i = 0; i < limit; ++i) {
        if (session->cancel_requested.load()) {
            cancelled = true;
            break;
        }

        const float * logits = llama_get_logits_ith(session->ctx, -1);
        const llama_token tok = llama_sampler_sample(smpl, session->ctx, -1);

        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }

        double lp = 0.0;
        double ent = 0.0;
        compute_token_uncertainty(logits, n_vocab, tok, lp, ent);
        sum_logprob += lp;
        if (ent > max_entropy) max_entropy = ent;
        if (prefix8_count < 8) {
            prefix8_sum_entropy += ent;
            prefix8_count += 1;
        }

        char piece_buf[256];
        const int n = llama_token_to_piece(vocab, tok, piece_buf, sizeof(piece_buf), 0, true);
        if (n > 0) {
            utf8_pending.append(piece_buf, static_cast<size_t>(n));
            const std::string clean_chunk = pop_valid_utf8_prefix(utf8_pending);
            if (!clean_chunk.empty()) {
                full_output.append(clean_chunk);
                if (on_token_method != nullptr && j_token_listener != nullptr) {
                    jstring j_piece = env->NewStringUTF(clean_chunk.c_str());
                    if (j_piece != nullptr) {
                        const jboolean keep_going = env->CallBooleanMethod(
                            j_token_listener,
                            on_token_method,
                            j_piece,
                            static_cast<jint>(generated_count)
                        );
                        env->DeleteLocalRef(j_piece);
                        if (env->ExceptionCheck()) {
                            env->ExceptionClear();
                            cancelled = true;
                            break;
                        }
                        if (keep_going == JNI_FALSE) {
                            cancelled = true;
                            break;
                        }
                    }
                }
            }
        }

        generated_count += 1;

        batch_set_tokens(batch, &tok, 1, cur_pos);
        if (llama_process(session->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            LOGE("Token decode failed at step=%d", i);
            llama_memory_clear(mem, true);
            session->cached_tokens.clear();
            break;
        }
        session->cached_tokens.push_back(tok);
        cur_pos += 1;
    }

    llama_sampler_free(smpl);
    llama_batch_ext_free(batch);

    if (j_out_stats != nullptr && env->GetArrayLength(j_out_stats) >= 5) {
        jdouble stats[5];
        stats[0] = generated_count > 0 ? (sum_logprob / static_cast<double>(generated_count)) : 0.0;
        stats[1] = max_entropy;
        stats[2] = prefix8_count > 0 ? (prefix8_sum_entropy / static_cast<double>(prefix8_count)) : 0.0;
        stats[3] = static_cast<double>(generated_count);
        stats[4] = cancelled ? 1.0 : 0.0;
        env->SetDoubleArrayRegion(j_out_stats, 0, 5, stats);
    }

    return env->NewStringUTF(full_output.c_str());
}

JNIEXPORT void JNICALL
Java_com_hybridai_router_ondevice_RealLlamaCppNativeBridge_nativeCancel(
    JNIEnv * /* env */,
    jobject /* thiz */,
    jlong handle
) {
    auto * session = reinterpret_cast<OfflineLlamaSession *>(handle);
    if (session != nullptr) {
        session->cancel_requested.store(true);
    }
}

JNIEXPORT void JNICALL
Java_com_hybridai_router_ondevice_RealLlamaCppNativeBridge_nativeFreeModel(
    JNIEnv * /* env */,
    jobject /* thiz */,
    jlong handle
) {
    auto * session = reinterpret_cast<OfflineLlamaSession *>(handle);
    delete session;
}

}  // extern "C"
