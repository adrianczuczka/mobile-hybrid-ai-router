package com.hybridai.router.ondevice

import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.Closeable
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Thin runtime abstraction over `com.google.ai.edge.litertlm:litertlm-android:0.18.0`.
 *
 * Production uses [RealLiteRtRuntimeAdapter]. Test doubles belong strictly under `src/test/`.
 */
interface LiteRtRuntimeAdapter {
    fun createAndInitializeEngine(
        config: LocalModelConfig,
        backend: LlmBackend,
    ): LiteRtEngineHandle
}

interface LiteRtEngineHandle : Closeable {
    val isInitialized: Boolean

    fun createConversation(
        systemPrompt: String?,
        samplerTopK: Int,
        samplerTopP: Double,
        samplerTemperature: Double,
        maxOutputTokens: Int?,
        initialMessages: List<String> = emptyList(),
        prefillPrefaceOnInit: Boolean = false,
    ): LiteRtConversationHandle
}

interface LiteRtConversationHandle : Closeable {
    val isAlive: Boolean
    val tokenCount: Int? get() = null

    fun sendMessageAsync(
        prompt: String,
        maxOutputTokens: Int?,
        onChunk: (String) -> Unit,
        onDone: () -> Unit,
        onError: (Throwable) -> Unit,
    )

    fun cancelProcess()
}

/**
 * Real production adapter delegating directly to Google AI Edge LiteRT-LM `0.18.0`.
 *
 * Verified API constraints enforced:
 * - Uses `Backend.GPU()`, `Backend.CPU(threadCount = ...)`, `Backend.NPU()` class constructors.
 * - Never calls `engine.close()` if `engine.initialize()` throws (avoids uninitialized close crash).
 * - Uses `Conversation.sendMessageAsync(Message.user(prompt), MessageCallback, maxOutputToken = ...)`
 *   directly (NOT the `Flow<Message>` overload whose `awaitClose` is a no-op).
 * - Guards both `Engine.close()` and `Conversation.close()` with close-once `AtomicBoolean` +
 *   `isInitialized()` / `isAlive()` checks.
 */
class RealLiteRtRuntimeAdapter : LiteRtRuntimeAdapter {

    override fun createAndInitializeEngine(
        config: LocalModelConfig,
        backend: LlmBackend,
    ): LiteRtEngineHandle {
        val liteRtBackend: Backend = when (backend) {
            LlmBackend.GPU -> Backend.GPU()
            LlmBackend.CPU -> Backend.CPU(threadCount = config.cpuThreadCount)
            LlmBackend.NPU -> Backend.NPU()
        }
        val engineConfig = EngineConfig(
            modelPath = config.modelPath,
            backend = liteRtBackend,
            maxNumTokens = config.maxNumTokens.takeIf { it > 0 },
            cacheDir = config.cacheDir,
        )
        val engine = Engine(engineConfig)
        // If initialize() fails, propagate immediately WITHOUT closing an uninitialized engine.
        engine.initialize()
        return RealLiteRtEngineHandle(engine)
    }

    private class RealLiteRtEngineHandle(
        private val engine: Engine,
    ) : LiteRtEngineHandle {
        private val closed = AtomicBoolean(false)

        override val isInitialized: Boolean
            get() = !closed.get() && engine.isInitialized()

        override fun createConversation(
            systemPrompt: String?,
            samplerTopK: Int,
            samplerTopP: Double,
            samplerTemperature: Double,
            maxOutputTokens: Int?,
            initialMessages: List<String>,
            prefillPrefaceOnInit: Boolean,
        ): LiteRtConversationHandle {
            val conversationConfig = ConversationConfig(
                systemInstruction = systemPrompt?.takeIf { it.isNotBlank() }?.let { Contents.of(it) },
                initialMessages = initialMessages
                    .filter { it.isNotBlank() }
                    .map { Message.user(it) },
                samplerConfig = SamplerConfig(
                    topK = samplerTopK,
                    topP = samplerTopP,
                    temperature = samplerTemperature,
                ),
                prefillPrefaceOnInit = prefillPrefaceOnInit,
                maxOutputToken = maxOutputTokens?.takeIf { it > 0 },
            )
            return RealLiteRtConversationHandle(engine.createConversation(conversationConfig))
        }

        override fun close() {
            if (closed.compareAndSet(false, true)) {
                if (engine.isInitialized()) {
                    engine.close()
                }
            }
        }
    }

    private class RealLiteRtConversationHandle(
        private val conversation: Conversation,
    ) : LiteRtConversationHandle {
        private val closed = AtomicBoolean(false)

        override val isAlive: Boolean
            get() = !closed.get() && conversation.isAlive

        override val tokenCount: Int?
            get() = if (closed.get() || !conversation.isAlive) {
                null
            } else {
                runCatching { conversation.getTokenCount() }.getOrNull()
            }

        override fun sendMessageAsync(
            prompt: String,
            maxOutputTokens: Int?,
            onChunk: (String) -> Unit,
            onDone: () -> Unit,
            onError: (Throwable) -> Unit,
        ) {
            val callback = object : MessageCallback {
                override fun onMessage(message: Message) {
                    val text = extractText(message)
                    if (text.isNotEmpty()) {
                        onChunk(text)
                    }
                }

                override fun onDone() {
                    onDone.invoke()
                }

                override fun onError(throwable: Throwable) {
                    onError.invoke(throwable)
                }
            }
            conversation.sendMessageAsync(
                message = Message.user(prompt),
                callback = callback,
                maxOutputToken = maxOutputTokens?.takeIf { it > 0 },
            )
        }

        override fun cancelProcess() {
            if (!closed.get() && conversation.isAlive) {
                conversation.cancelProcess()
            }
        }

        override fun close() {
            if (closed.compareAndSet(false, true)) {
                if (conversation.isAlive) {
                    conversation.close()
                }
            }
        }

        private fun extractText(message: Message): String {
            val parts = message.contents.contents
            if (parts.isEmpty()) {
                return message.toString()
            }
            return parts
                .filterIsInstance<Content.Text>()
                .joinToString("") { it.text }
        }
    }
}
