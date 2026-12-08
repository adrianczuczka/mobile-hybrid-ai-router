package com.hybridai.router.core

import java.io.File
import java.io.FileNotFoundException
import java.nio.charset.CharacterCodingException
import java.util.regex.Pattern
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * Validated `router_model_v2_balanced.json` artifact for [PayloadAwareRouterClassifier].
 *
 * Pure Kotlin JVM with zero `android.*` imports; mirrors Python `PayloadAwareModelArtifact`.
 */
data class PayloadAwareModelArtifact(
    val schemaVersion: String,
    val modelId: String,
    val architecture: String,
    val trainedAtUtc: String,
    val trainDatasetSha256: String,
    val artifactSha256: String,
    val classes: List<String>,
    val temperature: Double,
    val thresholds: ModelThresholds,
    val denseZClip: Double,
    val denseBlockScale: Double,
    val minQuotedBlockChars: Int,
    val maxMultilinePrefixChars: Int,
    val minMultilinePayloadChars: Int,
    val textPreprocessing: Map<String, Any?>,
    val cueLists: Map<String, List<String>>,
    val tfidfVocab: Map<String, TfidfTermSpec>,
    val denseFeatures: List<DenseFeatureSpec>,
    val intercepts: DoubleArray,
    val metadata: Map<String, Any?> = emptyMap(),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PayloadAwareModelArtifact) return false
        return schemaVersion == other.schemaVersion &&
            modelId == other.modelId &&
            architecture == other.architecture &&
            trainedAtUtc == other.trainedAtUtc &&
            trainDatasetSha256 == other.trainDatasetSha256 &&
            artifactSha256 == other.artifactSha256 &&
            classes == other.classes &&
            temperature == other.temperature &&
            thresholds == other.thresholds &&
            denseZClip == other.denseZClip &&
            denseBlockScale == other.denseBlockScale &&
            minQuotedBlockChars == other.minQuotedBlockChars &&
            maxMultilinePrefixChars == other.maxMultilinePrefixChars &&
            minMultilinePayloadChars == other.minMultilinePayloadChars &&
            textPreprocessing == other.textPreprocessing &&
            cueLists == other.cueLists &&
            tfidfVocab == other.tfidfVocab &&
            denseFeatures == other.denseFeatures &&
            intercepts.contentEquals(other.intercepts) &&
            metadata == other.metadata
    }

    override fun hashCode(): Int {
        var result = schemaVersion.hashCode()
        result = 31 * result + modelId.hashCode()
        result = 31 * result + architecture.hashCode()
        result = 31 * result + artifactSha256.hashCode()
        result = 31 * result + temperature.hashCode()
        result = 31 * result + intercepts.contentHashCode()
        return result
    }
}

object PayloadAwareFeatureExtractor {

    private val URL_PATTERN: Pattern = Pattern.compile("https?://", 0)
    private val RECENT_YEAR_PATTERN: Pattern = Pattern.compile("(?<![a-z0-9])202[4-9](?![a-z0-9])", 0)

    val V3_DENSE_FEATURE_NAMES: List<String> = listOf(
        "instruction_char_len_log1p",
        "instruction_word_count_log1p",
        "question_mark_count",
        "has_multiple_questions",
        "url_count",
        "recent_year_count",
        "temporal_recency_cue_count",
        "comparative_research_cue_count",
        "citation_web_cue_count",
        "local_transform_prefix",
        "has_fenced_code",
        "has_quoted_block",
        "has_pasted_multiline_payload",
        "payload_char_ratio",
        "full_estimated_tokens_ratio",
    )

    private fun countCueMatches(normalized: String, patterns: List<Pair<String, Pattern>>): Double {
        if (normalized.isEmpty()) return 0.0
        var total = 0
        for ((phrase, pat) in patterns) {
            if (normalized.contains(phrase)) {
                val matcher = pat.matcher(normalized)
                while (matcher.find()) {
                    total++
                }
            }
        }
        return total.toDouble()
    }

    fun extractDenseFeatures(
        rawText: String,
        split: PayloadSplitResult? = null,
        instructionNormalized: String? = null,
        instructionWords: List<String>? = null,
        cueMatchers: FeatureExtractor.CompiledCueMatchers = FeatureExtractor.DEFAULT_CUE_MATCHERS,
        minQuotedChars: Int = PayloadSplitter.MIN_QUOTED_BLOCK_CHARS,
        maxPrefixChars: Int = PayloadSplitter.MAX_MULTILINE_PREFIX_CHARS,
        minPayloadChars: Int = PayloadSplitter.MIN_MULTILINE_PAYLOAD_CHARS,
    ): DoubleArray {
        val resolvedSplit = split ?: PayloadSplitter.split(
            text = rawText,
            minQuotedChars = minQuotedChars,
            maxPrefixChars = maxPrefixChars,
            minPayloadChars = minPayloadChars,
        )

        val instrTrimmed = FeatureExtractor.trimPortable(resolvedSplit.instructionText)
        val instrCpLen = instrTrimmed.codePointCount(0, instrTrimmed.length)
        val instrNorm = instructionNormalized ?: FeatureExtractor.normalizeText(resolvedSplit.instructionText)
        val words = instructionWords ?: FeatureExtractor.tokenizeWords(instrNorm)

        val rawTrimmed = FeatureExtractor.trimPortable(rawText)
        val rawCpLen = rawTrimmed.codePointCount(0, rawTrimmed.length)

        val instructionCharLenLog1p = Math.log1p(instrCpLen.toDouble())
        val instructionWordCountLog1p = Math.log1p(words.size.toDouble())

        var qMarks = 0
        for (i in 0 until instrTrimmed.length) {
            if (instrTrimmed[i] == '?') qMarks++
        }
        val questionMarkCount = qMarks.toDouble()
        val hasMultipleQuestions = if (questionMarkCount >= 2.0) 1.0 else 0.0

        val urlCount = if (instrNorm.contains("://")) {
            var c = 0
            val m = URL_PATTERN.matcher(instrNorm)
            while (m.find()) c++
            c.toDouble()
        } else {
            0.0
        }

        val recentYearCount = if (instrNorm.contains("202")) {
            var c = 0
            val m = RECENT_YEAR_PATTERN.matcher(instrNorm)
            while (m.find()) c++
            c.toDouble()
        } else {
            0.0
        }

        val temporalRecencyCueCount = countCueMatches(instrNorm, cueMatchers.temporalRecency)
        val comparativeResearchCueCount = countCueMatches(instrNorm, cueMatchers.comparativeResearch)
        val citationWebCueCount = countCueMatches(instrNorm, cueMatchers.citationWeb)
        val localTransformPrefix =
            if (instrNorm.isNotEmpty() && cueMatchers.localTransformPrefix.matcher(instrNorm).lookingAt()) 1.0 else 0.0

        val hasFencedCode = if (resolvedSplit.hasFencedCode) 1.0 else 0.0
        val hasQuotedBlock = if (resolvedSplit.hasQuotedBlock) 1.0 else 0.0
        val hasPastedMultilinePayload = if (resolvedSplit.hasPastedMultilinePayload) 1.0 else 0.0
        val payloadCharRatio = resolvedSplit.payloadCharRatio
        val fullEstimatedTokensRatio = minOf(4.0, (rawCpLen.toDouble() / 4.0) / 768.0)

        return doubleArrayOf(
            instructionCharLenLog1p,
            instructionWordCountLog1p,
            questionMarkCount,
            hasMultipleQuestions,
            urlCount,
            recentYearCount,
            temporalRecencyCueCount,
            comparativeResearchCueCount,
            citationWebCueCount,
            localTransformPrefix,
            hasFencedCode,
            hasQuotedBlock,
            hasPastedMultilinePayload,
            payloadCharRatio,
            fullEstimatedTokensRatio,
        )
    }
}

object PayloadAwareModelLoader {

    const val V2_BALANCED_MODEL_FILENAME: String = "router_model_v2_balanced.json"
    const val V3_SCHEMA_VERSION: String = "2.0.0"
    const val V3_ARCHITECTURE: String = "payload_aware_norm_balanced_tfidf_dense_logreg"

    private val HEX64_PATTERN: Pattern = Pattern.compile("^[0-9a-f]{64}$", 0)

    fun resolveModelFile(artifactsDir: File? = null): File =
        File(ModelLoader.resolveArtifactsDir(artifactsDir), V2_BALANCED_MODEL_FILENAME)

    private fun readUtf8Raw(file: File, integrityMode: Boolean): String {
        if (!file.isFile) {
            throw FileNotFoundException("Artifact file does not exist: ${file.absolutePath}")
        }
        val bytes = file.readBytes()
        return try {
            bytes.decodeToString(throwOnInvalidSequence = true)
        } catch (exc: CharacterCodingException) {
            val msg = "Artifact file ${file.path} is not valid UTF-8: ${exc.message}"
            if (integrityMode) throw ModelIntegrityError(msg, exc)
            throw ArtifactValidationError(msg, exc)
        }
    }

    private fun parseStrict(rawText: String, integrityMode: Boolean): StrictJsonValue =
        try {
            StrictJsonParser.parse(rawText)
        } catch (exc: StrictJsonException) {
            val msg = "Invalid strict RFC-8259 JSON: ${exc.message}"
            if (integrityMode) throw ModelIntegrityError(msg, exc)
            throw ArtifactValidationError(msg, exc)
        }

    private fun requireObject(value: StrictJsonValue?, name: String): StrictJsonObject =
        value as? StrictJsonObject
            ?: throw ArtifactValidationError("Expected object for '$name'.")

    private fun requireString(value: StrictJsonValue?, name: String): String =
        (value as? StrictJsonString)?.value
            ?: throw ArtifactValidationError("Expected string for '$name'.")

    private fun requireInt(value: StrictJsonValue?, name: String): Int {
        val num = value as? StrictJsonNumber
            ?: throw ArtifactValidationError("Expected integer for '$name'.")
        return num.toExactIntOrNull()
            ?: throw ArtifactValidationError("Expected integer for '$name', got '${num.raw}'.")
    }

    private fun requirePositiveInt(value: StrictJsonValue?, name: String): Int {
        val v = requireInt(value, name)
        if (v <= 0) {
            throw ArtifactValidationError("Expected positive integer for '$name', got $v.")
        }
        return v
    }

    private fun requireFiniteDouble(value: StrictJsonValue?, name: String): Double {
        val num = value as? StrictJsonNumber
            ?: throw ArtifactValidationError("Expected numeric value for '$name'.")
        val d = num.doubleValue
        if (!d.isFinite()) {
            throw ArtifactValidationError("Expected finite float for '$name', got '${num.raw}'.")
        }
        return d
    }

    private fun requireFourWeights(value: StrictJsonValue?, name: String): DoubleArray {
        val arr = value as? StrictJsonArray
        if (arr == null || arr.elements.size != 4) {
            throw ArtifactValidationError("Expected 4 weights for '$name'.")
        }
        return DoubleArray(4) { i -> requireFiniteDouble(arr.elements[i], "$name[$i]") }
    }

    fun load(file: File, verifySha256: Boolean = true): PayloadAwareModelArtifact {
        val rawText = readUtf8Raw(file, integrityMode = verifySha256)
        return loadFromJsonText(rawText, verifySha256 = verifySha256)
    }

    fun loadFromJsonText(rawText: String, verifySha256: Boolean = true): PayloadAwareModelArtifact {
        val verifiedSha = if (verifySha256) {
            ModelLoader.verifyModelSha256Text(rawText)
        } else {
            ""
        }
        val parsed = parseStrict(rawText, integrityMode = verifySha256)
        val doc = parsed as? StrictJsonObject
            ?: if (verifySha256) {
                throw ModelIntegrityError("Payload-aware router model JSON root must be an object.")
            } else {
                throw ArtifactValidationError("Payload-aware router model JSON root must be an object.")
            }

        val schemaVersion = (doc["schema_version"] as? StrictJsonString)?.value ?: ""
        if (schemaVersion != V3_SCHEMA_VERSION) {
            throw ArtifactValidationError("Unsupported payload-aware model schema_version: '$schemaVersion'")
        }
        val modelId = (doc["model_id"] as? StrictJsonString)?.value ?: ""
        if (modelId.isEmpty()) {
            throw ArtifactValidationError("model_id must be a non-empty string.")
        }
        val architecture = (doc["architecture"] as? StrictJsonString)?.value ?: ""
        if (architecture != V3_ARCHITECTURE) {
            throw ArtifactValidationError("Unsupported architecture: '$architecture'")
        }
        val trainedAtUtc = (doc["trained_at_utc"] as? StrictJsonString)?.value ?: ""
        if (trainedAtUtc.isEmpty()) {
            throw ArtifactValidationError("trained_at_utc must be a non-empty string.")
        }
        val trainDatasetSha256 = (doc["train_dataset_sha256"] as? StrictJsonString)?.value ?: ""
        if (!HEX64_PATTERN.matcher(trainDatasetSha256).matches()) {
            throw ArtifactValidationError("train_dataset_sha256 must be a 64-char lowercase hex string.")
        }
        val artifactShaVal = doc["artifact_sha256"]
        val artifactSha256 = if (artifactShaVal == null) {
            ""
        } else {
            requireString(artifactShaVal, "artifact_sha256")
        }
        if (verifySha256 && artifactSha256 != verifiedSha) {
            throw ModelIntegrityError("Parsed artifact_sha256 disagrees with verified raw digest.")
        }

        val expectedClasses = IntentClass.ORDER.map { it.wireValue }
        val classesRaw = doc["classes"] as? StrictJsonArray
        val classesList = classesRaw?.elements?.mapNotNull { (it as? StrictJsonString)?.value }
        if (classesRaw == null || classesList == null || classesList.size != classesRaw.elements.size || classesList != expectedClasses) {
            throw ArtifactValidationError("classes must equal $expectedClasses")
        }

        val calibration = requireObject(doc["calibration"], "calibration")
        val temperature = requireFiniteDouble(calibration["temperature"], "calibration.temperature")
        if (temperature < 1e-6) {
            throw ArtifactValidationError("calibration.temperature must be >= 1e-6, got $temperature")
        }

        val rawThresholds = requireObject(doc["thresholds"], "thresholds")
        val tauLow = requireFiniteDouble(rawThresholds["tau_low"], "thresholds.tau_low")
        val tauHigh = requireFiniteDouble(rawThresholds["tau_high"], "thresholds.tau_high")
        val defaultBinaryTau = requireFiniteDouble(rawThresholds["default_binary_tau"], "thresholds.default_binary_tau")
        if (!(0.0 <= tauLow && tauLow <= defaultBinaryTau && defaultBinaryTau <= tauHigh && tauHigh <= 1.0)) {
            throw ArtifactValidationError(
                "Thresholds must satisfy 0 <= tau_low <= default_binary_tau <= tau_high <= 1, " +
                    "got ($tauLow, $defaultBinaryTau, $tauHigh)",
            )
        }
        val thresholds = ModelThresholds(tauLow = tauLow, tauHigh = tauHigh, defaultBinaryTau = defaultBinaryTau)

        val denseNorm = requireObject(doc["dense_normalization"], "dense_normalization")
        val denseZClip = requireFiniteDouble(denseNorm["z_clip"], "dense_normalization.z_clip")
        if (denseZClip <= 0.0) {
            throw ArtifactValidationError("dense_normalization.z_clip must be > 0, got $denseZClip")
        }
        val denseBlockScale = requireFiniteDouble(denseNorm["block_scale"], "dense_normalization.block_scale")
        if (denseBlockScale < 0.0) {
            throw ArtifactValidationError("dense_normalization.block_scale must be >= 0, got $denseBlockScale")
        }

        val splitterCfg = requireObject(doc["payload_splitter"], "payload_splitter")
        val minQuoted = requirePositiveInt(splitterCfg["min_quoted_block_chars"], "payload_splitter.min_quoted_block_chars")
        val maxPrefix = requirePositiveInt(splitterCfg["max_multiline_prefix_chars"], "payload_splitter.max_multiline_prefix_chars")
        val minPayload = requirePositiveInt(splitterCfg["min_multiline_payload_chars"], "payload_splitter.min_multiline_payload_chars")

        val textPrepObj = requireObject(doc["text_preprocessing"], "text_preprocessing")
        val charMode = (textPrepObj["char_mode"] as? StrictJsonString)?.value
        if (charMode != "char_wb_per_whitespace_token_codepoints") {
            throw ArtifactValidationError("Unsupported char_mode: '$charMode'")
        }
        val tfidfTarget = (textPrepObj["tfidf_target"] as? StrictJsonString)?.value
        if (tfidfTarget != "instruction_text") {
            throw ArtifactValidationError("Unsupported tfidf_target: '$tfidfTarget'")
        }
        @Suppress("UNCHECKED_CAST")
        val textPreprocessing = StrictJsonParser.toPlainKotlin(textPrepObj) as Map<String, Any?>

        val rawCues = requireObject(doc["cue_lists"], "cue_lists")
        val requiredCueKeys = listOf(
            "temporal_recency",
            "comparative_research",
            "citation_web",
            "local_transform_prefix",
        )
        val cueLists = LinkedHashMap<String, List<String>>(4)
        for (key in requiredCueKeys) {
            val arr = rawCues[key] as? StrictJsonArray
            if (arr == null || arr.elements.isEmpty()) {
                throw ArtifactValidationError("cue_lists.$key must be a non-empty list of strings.")
            }
            val list = ArrayList<String>(arr.elements.size)
            for (elem in arr.elements) {
                val s = (elem as? StrictJsonString)?.value
                if (s.isNullOrEmpty()) {
                    throw ArtifactValidationError("cue_lists.$key must contain only non-empty strings.")
                }
                list.add(s)
            }
            cueLists[key] = list
        }

        val rawVocab = doc["tfidf_vocab"] as? StrictJsonObject
        if (rawVocab == null || rawVocab.entries.isEmpty()) {
            throw ArtifactValidationError("tfidf_vocab must be a non-empty object.")
        }
        val tfidfVocab = HashMap<String, TfidfTermSpec>(rawVocab.entries.size * 2)
        val seenIndices = HashSet<Int>(rawVocab.entries.size * 2)
        for ((term, specVal) in rawVocab.entries) {
            if (!term.startsWith("w:") && !term.startsWith("c:")) {
                throw ArtifactValidationError("Invalid tfidf_vocab key: '$term'")
            }
            val spec = specVal as? StrictJsonObject
                ?: throw ArtifactValidationError("Invalid tfidf_vocab entry for '$term'")
            val idx = requireInt(spec["index"], "tfidf_vocab[$term].index")
            if (idx < 0) {
                throw ArtifactValidationError("Invalid index for tfidf_vocab[$term]: $idx")
            }
            if (!seenIndices.add(idx)) {
                throw ArtifactValidationError("Duplicate tfidf_vocab index $idx on '$term'")
            }
            val idf = requireFiniteDouble(spec["idf"], "tfidf_vocab[$term].idf")
            if (idf <= 0.0) {
                throw ArtifactValidationError("idf must be > 0 for '$term', got $idf")
            }
            val weights = requireFourWeights(spec["weights"], "tfidf_vocab[$term].weights")
            tfidfVocab[term] = TfidfTermSpec(index = idx, idf = idf, weights = weights)
        }

        val expectedNames = PayloadAwareFeatureExtractor.V3_DENSE_FEATURE_NAMES
        val rawDense = doc["dense_features"] as? StrictJsonArray
        if (rawDense == null || rawDense.elements.size != expectedNames.size) {
            throw ArtifactValidationError("dense_features must have exact length ${expectedNames.size}.")
        }
        val denseSpecs = ArrayList<DenseFeatureSpec>(expectedNames.size)
        for (i in expectedNames.indices) {
            val expectedName = expectedNames[i]
            val item = requireObject(rawDense.elements[i], "dense_features[$i]")
            val name = (item["name"] as? StrictJsonString)?.value ?: ""
            if (name != expectedName) {
                throw ArtifactValidationError("dense_features[$i].name must be '$expectedName', got '$name'")
            }
            val mean = requireFiniteDouble(item["mean"], "dense_features[$i].mean")
            val std = requireFiniteDouble(item["std"], "dense_features[$i].std")
            if (std <= 0.0) {
                throw ArtifactValidationError("dense_features[$i].std must be > 0, got $std")
            }
            val weights = requireFourWeights(item["weights"], "dense_features[$i].weights")
            denseSpecs.add(DenseFeatureSpec(name = name, mean = mean, std = std, weights = weights))
        }

        val intercepts = requireFourWeights(doc["intercepts"], "intercepts")
        val metadataVal = doc["metadata"]
        val metadata: Map<String, Any?> = if (metadataVal == null) {
            emptyMap()
        } else {
            val metaObj = requireObject(metadataVal, "metadata")
            @Suppress("UNCHECKED_CAST")
            StrictJsonParser.toPlainKotlin(metaObj) as Map<String, Any?>
        }

        return PayloadAwareModelArtifact(
            schemaVersion = schemaVersion,
            modelId = modelId,
            architecture = architecture,
            trainedAtUtc = trainedAtUtc,
            trainDatasetSha256 = trainDatasetSha256,
            artifactSha256 = artifactSha256,
            classes = expectedClasses,
            temperature = temperature,
            thresholds = thresholds,
            denseZClip = denseZClip,
            denseBlockScale = denseBlockScale,
            minQuotedBlockChars = minQuoted,
            maxMultilinePrefixChars = maxPrefix,
            minMultilinePayloadChars = minPayload,
            textPreprocessing = textPreprocessing,
            cueLists = cueLists,
            tfidfVocab = tfidfVocab,
            denseFeatures = denseSpecs,
            intercepts = intercepts,
            metadata = metadata,
        )
    }
}

/**
 * Payload-aware, norm-balanced 4-class router classifier conforming to [RouterClassifier].
 *
 * Mirrors `router_core/src/router_core/v3_classifier.py` to `<= 1e-12` IEEE-754 Double parity.
 */
class PayloadAwareRouterClassifier(val model: PayloadAwareModelArtifact) : RouterClassifier {

    override val modelId: String
        get() = model.modelId

    private val cueMatchers = FeatureExtractor.CompiledCueMatchers(model.cueLists)

    private class MatchedTerm(
        val index: Int,
        val term: String,
        val value: Double,
        val weights: DoubleArray,
    )

    override fun predict(query: String, topK: Int): MlPrediction =
        predictWithSplit(query, topK = topK).first

    fun predictWithSplit(query: String, topK: Int = 8): Pair<MlPrediction, PayloadSplitResult> {
        val split = PayloadSplitter.split(
            text = query,
            minQuotedChars = model.minQuotedBlockChars,
            maxPrefixChars = model.maxMultilinePrefixChars,
            minPayloadChars = model.minMultilinePayloadChars,
        )

        // 1. Sparse L2-normalized sublinear TF-IDF strictly over instructionText
        val instrNorm = FeatureExtractor.normalizeText(split.instructionText)
        val instrWords = FeatureExtractor.tokenizeWords(instrNorm)

        val vocab = model.tfidfVocab
        val termCounts = HashMap<String, Int>()

        if (instrWords.isNotEmpty()) {
            for (word in instrWords) {
                val key = "w:$word"
                if (vocab.containsKey(key)) {
                    termCounts[key] = (termCounts[key] ?: 0) + 1
                }
            }
            for (i in 0 until instrWords.size - 1) {
                val key = "w:${instrWords[i]} ${instrWords[i + 1]}"
                if (vocab.containsKey(key)) {
                    termCounts[key] = (termCounts[key] ?: 0) + 1
                }
            }
        }

        if (instrNorm.isNotEmpty()) {
            val wsCounts = HashMap<String, Int>()
            for (token in instrNorm.split(' ')) {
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

        // 2. 15 Instruction-aware + payload structural dense features (clipped & norm-balanced)
        val rawDense = PayloadAwareFeatureExtractor.extractDenseFeatures(
            rawText = query,
            split = split,
            instructionNormalized = instrNorm,
            instructionWords = instrWords,
            cueMatchers = cueMatchers,
            minQuotedChars = model.minQuotedBlockChars,
            maxPrefixChars = model.maxMultilinePrefixChars,
            minPayloadChars = model.minMultilinePayloadChars,
        )
        val denseSpecs = model.denseFeatures
        val denseScaled = DoubleArray(denseSpecs.size)
        val zClip = model.denseZClip
        val blockScale = model.denseBlockScale
        for (i in denseSpecs.indices) {
            val spec = denseSpecs[i]
            val z = if (spec.std > 0.0) (rawDense[i] - spec.mean) / spec.std else 0.0
            denseScaled[i] = z.coerceIn(-zClip, zClip) * blockScale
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
                dotDense += denseScaled[i] * denseSpecs[i].weights[k]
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

        val prediction = MlPrediction(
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
        return prediction to split
    }

    companion object {
        fun fromFile(
            file: File,
            verifySha256: Boolean = true,
        ): PayloadAwareRouterClassifier =
            PayloadAwareRouterClassifier(PayloadAwareModelLoader.load(file, verifySha256 = verifySha256))

        fun default(
            artifactsDir: File? = null,
            verifySha256: Boolean = true,
        ): PayloadAwareRouterClassifier =
            fromFile(PayloadAwareModelLoader.resolveModelFile(artifactsDir), verifySha256 = verifySha256)
    }
}
