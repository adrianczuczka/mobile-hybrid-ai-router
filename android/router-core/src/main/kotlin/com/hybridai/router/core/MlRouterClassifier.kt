package com.hybridai.router.core

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

class MlRouterClassifier(val model: RouterModelArtifact) : RouterClassifier {

    override val modelId: String
        get() = model.modelId

    private val cueMatchers = FeatureExtractor.CompiledCueMatchers(model.cueLists)

    private class MatchedTerm(
        val index: Int,
        val term: String,
        val value: Double,
        val weights: DoubleArray,
    )

    override fun predict(query: String, topK: Int): MlPrediction {
        val normalized = FeatureExtractor.normalizeText(query)
        val words = FeatureExtractor.tokenizeWords(normalized)

        // 1. Sparse TF-IDF (sublinear TF + frozen IDF + ascending-index L2 normalization)
        val vocab = model.tfidfVocab
        val termCounts = HashMap<String, Int>()

        if (words.isNotEmpty()) {
            for (word in words) {
                val key = "w:$word"
                if (vocab.containsKey(key)) {
                    termCounts[key] = (termCounts[key] ?: 0) + 1
                }
            }
            for (i in 0 until words.size - 1) {
                val key = "w:${words[i]} ${words[i + 1]}"
                if (vocab.containsKey(key)) {
                    termCounts[key] = (termCounts[key] ?: 0) + 1
                }
            }
        }

        if (normalized.isNotEmpty()) {
            val wsCounts = HashMap<String, Int>()
            for (token in normalized.split(' ')) {
                if (token.isNotEmpty()) {
                    wsCounts[token] = (wsCounts[token] ?: 0) + 1
                }
            }
            for ((token, freq) in wsCounts) {
                val padded = " $token "
                val cps = padded.codePoints().toArray()
                val len = cps.size
                if (len >= 3) {
                    for (i in 0 until len - 2) {
                        val key = "c:" + String(cps, i, 3)
                        if (vocab.containsKey(key)) {
                            termCounts[key] = (termCounts[key] ?: 0) + freq
                        }
                    }
                }
                if (len >= 4) {
                    for (i in 0 until len - 3) {
                        val key = "c:" + String(cps, i, 4)
                        if (vocab.containsKey(key)) {
                            termCounts[key] = (termCounts[key] ?: 0) + freq
                        }
                    }
                }
            }
        }

        val matchedRaw = ArrayList<MatchedTerm>(termCounts.size)
        for ((term, count) in termCounts) {
            val spec = vocab.getValue(term)
            val tf = 1.0 + ln(count.toDouble())
            matchedRaw.add(MatchedTerm(spec.index, term, tf * spec.idf, spec.weights))
        }

        // Strict ascending index order for cross-language float summation parity
        matchedRaw.sortBy { it.index }

        var normSq = 0.0
        for (item in matchedRaw) {
            normSq += item.value * item.value
        }
        val norm = sqrt(normSq)

        val matchedNorm = ArrayList<MatchedTerm>(matchedRaw.size)
        if (norm > 0.0) {
            for (item in matchedRaw) {
                matchedNorm.add(MatchedTerm(item.index, item.term, item.value / norm, item.weights))
            }
        } else {
            for (item in matchedRaw) {
                matchedNorm.add(MatchedTerm(item.index, item.term, 0.0, item.weights))
            }
        }

        // 2. 18 Standardized dense features (ascending index 0..17)
        val rawDense = FeatureExtractor.extractDenseFeatures(
            rawText = query,
            normalized = normalized,
            wordTokens = words,
            cueMatchers = cueMatchers,
        )
        val denseSpecs = model.denseFeatures
        val denseStd = DoubleArray(denseSpecs.size)
        for (i in denseSpecs.indices) {
            val spec = denseSpecs[i]
            denseStd[i] = if (spec.std > 0.0) (rawDense[i] - spec.mean) / spec.std else 0.0
        }

        // 3. Temperature-scaled logits (ascending index dot products)
        val temperature = model.temperature
        val intercepts = model.intercepts
        val logits = DoubleArray(4)
        for (k in 0 until 4) {
            var dotTfidf = 0.0
            for (item in matchedNorm) {
                dotTfidf += item.value * item.weights[k]
            }
            var dotDense = 0.0
            for (i in denseSpecs.indices) {
                dotDense += denseStd[i] * denseSpecs[i].weights[k]
            }
            logits[k] = (dotTfidf + dotDense + intercepts[k]) / temperature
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
        val contributions = ArrayList<FeatureContribution>(matchedNorm.size + denseSpecs.size)
        for (item in matchedNorm) {
            val tw = item.weights
            val contrib = 0.5 * ((tw[2] + tw[3]) - (tw[0] + tw[1])) * item.value / temperature
            if (abs(contrib) > 1e-9) {
                contributions.add(
                    FeatureContribution(
                        name = item.term,
                        featureType = "tfidf",
                        value = item.value,
                        cloudContribution = contrib,
                        direction = if (contrib >= 0.0) "CLOUD" else "LOCAL",
                    ),
                )
            }
        }
        for (i in denseSpecs.indices) {
            val spec = denseSpecs[i]
            val dw = spec.weights
            val valStd = denseStd[i]
            val contrib = 0.5 * ((dw[2] + dw[3]) - (dw[0] + dw[1])) * valStd / temperature
            if (abs(contrib) > 1e-9) {
                contributions.add(
                    FeatureContribution(
                        name = "dense:${spec.name}",
                        featureType = "dense",
                        value = valStd,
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
            modelId = model.modelId,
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
