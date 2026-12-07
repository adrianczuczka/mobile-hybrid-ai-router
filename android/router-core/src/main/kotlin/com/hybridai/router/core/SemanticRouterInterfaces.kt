package com.hybridai.router.core

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * Pluggable 4-class intent classifier interface implemented by [MlRouterClassifier]
 * and [EmbeddingLinearRouterClassifier] (F26).
 */
interface RouterClassifier {
    val modelId: String
    fun predict(query: String, topK: Int = 8): MlPrediction
}

/**
 * Pluggable on-device dense text embedding provider seam (F26).
 *
 * Returns `null` when unavailable/unloaded or when embedding fails so callers
 * can degrade cleanly to the fallback TF-IDF classifier.
 */
interface SemanticEmbeddingProvider {
    val providerId: String
    val embeddingDimension: Int
    val isAvailable: Boolean
    fun embed(text: String): DoubleArray?
}

/**
 * Calibrated linear classification `.head` over L2-normalized dense embeddings
 * plus optional clipped, norm-balanced 18 structural dense features.
 */
data class EmbeddingHeadSpec(
    val modelId: String,
    val embeddingDim: Int,
    val temperature: Double,
    val intercepts: DoubleArray,
    val embeddingWeights: List<DoubleArray>,
    val denseFeatures: List<DenseFeatureSpec> = emptyList(),
    val denseZClip: Double = 3.0,
    val denseBlockScale: Double = 1.0,
    val cueLists: Map<String, List<String>> = FeatureExtractor.DEFAULT_CUE_LISTS,
    val canaryText: String? = null,
    val canaryEmbedding: DoubleArray? = null,
    val canaryMinCosine: Double = 0.95,
) {
    init {
        require(embeddingDim > 0) { "embeddingDim must be > 0, got $embeddingDim" }
        require(temperature.isFinite() && temperature >= 1e-6) {
            "temperature must be finite and >= 1e-6, got $temperature"
        }
        require(intercepts.size == 4 && intercepts.all { it.isFinite() }) {
            "intercepts must contain 4 finite Doubles."
        }
        require(embeddingWeights.size == 4) {
            "embeddingWeights must have exactly 4 class weight rows."
        }
        for (k in 0 until 4) {
            val row = embeddingWeights[k]
            require(row.size == embeddingDim) {
                "embeddingWeights[$k] length ${row.size} != embeddingDim $embeddingDim"
            }
            require(row.all { it.isFinite() }) {
                "embeddingWeights[$k] contains non-finite value."
            }
        }
        if (denseFeatures.isNotEmpty()) {
            val names = denseFeatures.map { it.name }
            require(names == FeatureExtractor.DENSE_FEATURE_NAMES) {
                "denseFeatures must either be empty or match canonical 18 DENSE_FEATURE_NAMES."
            }
            for (df in denseFeatures) {
                require(df.mean.isFinite() && df.std.isFinite() && df.std >= 0.0) {
                    "Invalid mean/std on dense feature '${df.name}'"
                }
                require(df.weights.size == 4 && df.weights.all { it.isFinite() }) {
                    "Invalid weights on dense feature '${df.name}'"
                }
            }
        }
        require(denseZClip.isFinite() && denseZClip > 0.0) {
            "denseZClip must be finite and > 0, got $denseZClip"
        }
        require(denseBlockScale.isFinite() && denseBlockScale >= 0.0) {
            "denseBlockScale must be finite and >= 0, got $denseBlockScale"
        }
        if (canaryEmbedding != null) {
            require(canaryEmbedding.size == embeddingDim) {
                "canaryEmbedding length must equal embeddingDim."
            }
            require(canaryEmbedding.all { it.isFinite() }) {
                "canaryEmbedding contains non-finite value."
            }
        }
        require(canaryMinCosine.isFinite() && canaryMinCosine in -1.0..1.0) {
            "canaryMinCosine must be in [-1.0, 1.0], got $canaryMinCosine"
        }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is EmbeddingHeadSpec) return false
        return modelId == other.modelId &&
            embeddingDim == other.embeddingDim &&
            temperature == other.temperature &&
            intercepts.contentEquals(other.intercepts) &&
            embeddingWeights.size == other.embeddingWeights.size &&
            embeddingWeights.indices.all { embeddingWeights[it].contentEquals(other.embeddingWeights[it]) } &&
            denseFeatures == other.denseFeatures &&
            denseZClip == other.denseZClip &&
            denseBlockScale == other.denseBlockScale &&
            cueLists == other.cueLists &&
            canaryText == other.canaryText &&
            ((canaryEmbedding == null && other.canaryEmbedding == null) ||
                (canaryEmbedding != null && other.canaryEmbedding != null && canaryEmbedding.contentEquals(other.canaryEmbedding))) &&
            canaryMinCosine == other.canaryMinCosine
    }

    override fun hashCode(): Int {
        var result = modelId.hashCode()
        result = 31 * result + embeddingDim
        result = 31 * result + temperature.hashCode()
        result = 31 * result + intercepts.contentHashCode()
        return result
    }
}

fun l2Normalize(vector: DoubleArray): DoubleArray {
    var maxAbs = 0.0
    for (i in vector.indices) {
        val v = vector[i]
        require(v.isFinite()) { "Vector element at index $i is non-finite: $v" }
        val a = abs(v)
        if (a > maxAbs) {
            maxAbs = a
        }
    }
    if (maxAbs == 0.0) {
        return DoubleArray(vector.size) { 0.0 }
    }
    var scaledNormSq = 0.0
    for (i in vector.indices) {
        val s = vector[i] / maxAbs
        scaledNormSq += s * s
    }
    val scaledNorm = sqrt(scaledNormSq)
    return DoubleArray(vector.size) { i -> (vector[i] / maxAbs) / scaledNorm }
}

fun cosineSimilarity(a: DoubleArray, b: DoubleArray): Double {
    require(a.size == b.size) { "Vector length mismatch: ${a.size} != ${b.size}" }
    val aNorm = l2Normalize(a)
    val bNorm = l2Normalize(b)
    var dot = 0.0
    for (i in aNorm.indices) {
        dot += aNorm[i] * bNorm[i]
    }
    return dot.coerceIn(-1.0, 1.0)
}

/**
 * Pure IEEE-754 Double temperature-scaled linear `.head` classifier over
 * L2-normalized semantic embeddings + optional clipped/norm-balanced dense features.
 * Mirrors `router_core/src/router_core/semantic_interfaces.py` to `<= 1e-12` parity.
 */
class EmbeddingLinearRouterClassifier(
    val head: EmbeddingHeadSpec,
    val embeddingProvider: SemanticEmbeddingProvider? = null,
    val fallbackClassifier: RouterClassifier? = null,
) : RouterClassifier {

    private val cueMatchers = FeatureExtractor.CompiledCueMatchers(head.cueLists)

    override val modelId: String
        get() = head.modelId

    fun verifyCanary(): Boolean {
        val text = head.canaryText ?: return false
        val expected = head.canaryEmbedding ?: return false
        val provider = embeddingProvider ?: return false
        val actual = try {
            if (!provider.isAvailable) return false
            provider.embed(text)
        } catch (_: Throwable) {
            return false
        } ?: return false
        if (actual.size != head.embeddingDim) return false
        if (!actual.all { it.isFinite() }) return false
        return cosineSimilarity(actual, expected) >= head.canaryMinCosine
    }

    override fun predict(query: String, topK: Int): MlPrediction {
        var providerError: Throwable? = null
        val embedding: DoubleArray? = if (embeddingProvider != null) {
            try {
                if (embeddingProvider.isAvailable) {
                    embeddingProvider.embed(query)
                } else {
                    null
                }
            } catch (err: Throwable) {
                providerError = err
                null
            }
        } else {
            null
        }
        if (embedding != null) {
            val fallback = fallbackClassifier
            if (fallback != null) {
                return try {
                    predictFromEmbedding(query = query, embedding = embedding, topK = topK)
                } catch (_: IllegalArgumentException) {
                    fallback.predict(query, topK = topK)
                }
            }
            return predictFromEmbedding(query = query, embedding = embedding, topK = topK)
        }
        val fallback = fallbackClassifier
        if (fallback != null) {
            return fallback.predict(query, topK = topK)
        }
        if (providerError != null) {
            throw IllegalStateException(
                "SemanticEmbeddingProvider raised ${providerError::class.java.simpleName} and no fallbackClassifier is configured.",
                providerError,
            )
        }
        throw IllegalStateException(
            "SemanticEmbeddingProvider returned null/unavailable and no fallbackClassifier is configured.",
        )
    }

    fun predictFromEmbedding(
        query: String,
        embedding: DoubleArray,
        topK: Int = 8,
    ): MlPrediction {
        require(embedding.size == head.embeddingDim) {
            "Expected embedding of dimension ${head.embeddingDim}, got ${embedding.size}"
        }

        // 1. L2-normalize embedding in strict ascending index order
        val embNorm = l2Normalize(embedding)

        // 2. Optional clipped & norm-balanced 18 structural dense features
        val normalized = FeatureExtractor.normalizeText(query)
        val words = FeatureExtractor.tokenizeWords(normalized)
        val rawDense: DoubleArray
        val denseScaled: DoubleArray
        if (head.denseFeatures.isNotEmpty()) {
            rawDense = FeatureExtractor.extractDenseFeatures(
                rawText = query,
                normalized = normalized,
                wordTokens = words,
                cueMatchers = cueMatchers,
            )
            denseScaled = DoubleArray(head.denseFeatures.size)
            val zClip = head.denseZClip
            val scale = head.denseBlockScale
            for (i in head.denseFeatures.indices) {
                val spec = head.denseFeatures[i]
                val z = if (spec.std > 0.0) (rawDense[i] - spec.mean) / spec.std else 0.0
                val zClipped = z.coerceIn(-zClip, zClip)
                denseScaled[i] = zClipped * scale
            }
        } else {
            rawDense = DoubleArray(0)
            denseScaled = DoubleArray(0)
        }

        // 3. Temperature-scaled logits (strict ascending index dot products)
        val temperature = head.temperature
        val intercepts = head.intercepts
        val logits = DoubleArray(4)
        for (k in 0 until 4) {
            val wEmb = head.embeddingWeights[k]
            var dotEmb = 0.0
            for (i in 0 until head.embeddingDim) {
                dotEmb += embNorm[i] * wEmb[i]
            }
            var dotDense = 0.0
            for (i in head.denseFeatures.indices) {
                dotDense += denseScaled[i] * head.denseFeatures[i].weights[k]
            }
            val zK = (dotEmb + dotDense + intercepts[k]) / temperature
            require(zK.isFinite()) { "Non-finite logit computed for class $k: $zK" }
            logits[k] = zK
        }

        // 4. Numerically stable softmax
        val maxZ = maxOf(maxOf(logits[0], logits[1]), maxOf(logits[2], logits[3]))
        val exp0 = exp(logits[0] - maxZ)
        val exp1 = exp(logits[1] - maxZ)
        val exp2 = exp(logits[2] - maxZ)
        val exp3 = exp(logits[3] - maxZ)
        val sumExp = exp0 + exp1 + exp2 + exp3

        val probs = doubleArrayOf(
            exp0 / sumExp,
            exp1 / sumExp,
            exp2 / sumExp,
            exp3 / sumExp,
        )

        // Deterministic lowest-index argmax tie-breaker
        var bestIdx = 0
        var bestProb = probs[0]
        for (k in 1 until 4) {
            if (probs[k] > bestProb) {
                bestProb = probs[k]
                bestIdx = k
            }
        }
        val predictedClass = IntentClass.ORDER[bestIdx]

        val pCloud = (probs[2] + probs[3]).coerceIn(0.0, 1.0)
        val confidence = maxOf(pCloud, 1.0 - pCloud)

        var entropySum = 0.0
        for (k in 0 until 4) {
            entropySum += probs[k] * ln(maxOf(probs[k], 1e-12))
        }
        var normalizedEntropy = (-entropySum / FeatureExtractor.LOG_4).coerceIn(0.0, 1.0)
        if (normalizedEntropy == 0.0) {
            normalizedEntropy = 0.0 // eliminate -0.0
        }

        // 5. Deterministic additive top-feature explainability
        val contributions = ArrayList<FeatureContribution>(head.embeddingDim + head.denseFeatures.size)
        val w0 = head.embeddingWeights[0]
        val w1 = head.embeddingWeights[1]
        val w2 = head.embeddingWeights[2]
        val w3 = head.embeddingWeights[3]
        for (i in 0 until head.embeddingDim) {
            val valE = embNorm[i]
            val contrib = 0.5 * ((w2[i] + w3[i]) - (w0[i] + w1[i])) * valE / temperature
            if (abs(contrib) > 1e-9) {
                contributions.add(
                    FeatureContribution(
                        name = "emb:$i",
                        featureType = "embedding",
                        value = valE,
                        cloudContribution = contrib,
                        direction = if (contrib >= 0.0) "CLOUD" else "LOCAL",
                    ),
                )
            }
        }
        for (i in head.denseFeatures.indices) {
            val spec = head.denseFeatures[i]
            val dw = spec.weights
            val valD = denseScaled[i]
            val contrib = 0.5 * ((dw[2] + dw[3]) - (dw[0] + dw[1])) * valD / temperature
            if (abs(contrib) > 1e-9) {
                contributions.add(
                    FeatureContribution(
                        name = "dense:${spec.name}",
                        featureType = "dense",
                        value = valD,
                        cloudContribution = contrib,
                        direction = if (contrib >= 0.0) "CLOUD" else "LOCAL",
                    ),
                )
            }
        }
        contributions.sortWith(compareBy<FeatureContribution>({ -abs(it.cloudContribution) }, { it.name }))
        val topFeatures = contributions.take(maxOf(0, topK))

        val classProbabilities = LinkedHashMap<String, Double>(4)
        for (k in 0 until 4) {
            classProbabilities[IntentClass.ORDER[k].wireValue] = probs[k]
        }

        return MlPrediction(
            modelId = head.modelId,
            classProbabilities = classProbabilities,
            predictedClass = predictedClass,
            pCloud = pCloud,
            confidence = confidence,
            normalizedEntropy = normalizedEntropy,
            topFeatures = topFeatures,
            logits = logits,
            denseFeatures = rawDense,
            estimatedTokens = FeatureExtractor.estimateTokens(query),
        )
    }
}
