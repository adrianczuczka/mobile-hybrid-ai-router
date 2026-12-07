package com.hybridai.router.core

import java.io.File
import java.io.FileNotFoundException
import java.nio.charset.CharacterCodingException
import java.security.MessageDigest
import java.util.Locale
import java.util.regex.Pattern
import java.util.regex.PatternSyntaxException

object ModelLoader {

    const val ARTIFACTS_DIR_ENV: String = "ROUTER_ARTIFACTS_DIR"
    const val MODEL_FILENAME: String = "router_model_v1.json"
    const val PII_RULES_FILENAME: String = "pii_rules_v1.json"
    const val POLICY_DEFAULTS_FILENAME: String = "policy_defaults_v1.json"
    const val PRICING_FILENAME: String = "pricing_v1.json"

    private val SHA_FIELD_PATTERN: Pattern =
        Pattern.compile("(\"artifact_sha256\"[ \\t\\r\\n]*:[ \\t\\r\\n]*\")([0-9a-f]{64})(\")", 0)
    private val HEX64_PATTERN: Pattern = Pattern.compile("^[0-9a-f]{64}$", 0)
    private val VALID_VALIDATORS: Set<String?> = setOf(
        null,
        "luhn",
        "iban_mod97",
        "aba_mod10",
        "ssn_ssa_valid",
        "ipv4_valid",
        "ipv6_valid",
        "phone_valid",
    )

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

    /**
     * Pure iterative check for any occurrence of [targetKey] below the JSON root object.
     * Zero recursion; safe on arbitrarily nested payloads.
     */
    internal fun hasNestedKey(root: StrictJsonValue, targetKey: String): Boolean {
        val stack = ArrayDeque<Pair<StrictJsonValue, Boolean>>()
        stack.addLast(root to true)
        while (stack.isNotEmpty()) {
            val (current, isRoot) = stack.removeLast()
            when (current) {
                is StrictJsonObject -> {
                    for ((k, v) in current.entries) {
                        if (!isRoot && k == targetKey) return true
                        stack.addLast(v to false)
                    }
                }
                is StrictJsonArray -> {
                    for (item in current.elements) {
                        stack.addLast(item to false)
                    }
                }
                else -> Unit
            }
        }
        return false
    }

    private fun precedingNonWsChar(text: String, pos: Int): Char? {
        var i = pos - 1
        while (i >= 0) {
            val ch = text[i]
            if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') {
                return ch
            }
            i--
        }
        return null
    }

    private fun sha256HexUtf8(text: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(text.toByteArray(Charsets.UTF_8))
        val hexChars = CharArray(digest.size * 2)
        val digits = "0123456789abcdef"
        for (i in digest.indices) {
            val b = digest[i].toInt() and 0xFF
            hexChars[i * 2] = digits[b ushr 4]
            hexChars[i * 2 + 1] = digits[b and 0x0F]
        }
        return String(hexChars)
    }

    private data class ShaMatch(val start: Int, val shaStart: Int, val shaEnd: Int, val sha: String)

    private fun verifyModelSha256AndParse(rawText: String): Pair<String, StrictJsonObject> {
        val parsed = parseStrict(rawText, integrityMode = true)
        if (parsed !is StrictJsonObject) {
            throw ModelIntegrityError("Router model JSON root must be an object.")
        }
        if (hasNestedKey(parsed, "artifact_sha256")) {
            throw ModelIntegrityError(
                "Nested 'artifact_sha256' object key is not allowed in router model artifact.",
            )
        }
        val topShaVal = parsed["artifact_sha256"]
        if (topShaVal !is StrictJsonString || !HEX64_PATTERN.matcher(topShaVal.value).matches()) {
            throw ModelIntegrityError(
                "Missing or malformed 64-hex top-level 'artifact_sha256' field in router model artifact.",
            )
        }
        val topSha = topShaVal.value

        val matches = ArrayList<ShaMatch>()
        val matcher = SHA_FIELD_PATTERN.matcher(rawText)
        while (matcher.find()) {
            val prev = precedingNonWsChar(rawText, matcher.start())
            if (prev == '{' || prev == ',') {
                matches.add(ShaMatch(matcher.start(), matcher.start(2), matcher.end(2), matcher.group(2)))
            }
        }
        if (matches.size != 1) {
            throw ModelIntegrityError(
                "Expected exactly one top-level 64-hex 'artifact_sha256' field in router model artifact.",
            )
        }
        val match = matches[0]
        if (match.sha != topSha) {
            throw ModelIntegrityError(
                "Top-level JSON 'artifact_sha256' field does not match verified raw digest token.",
            )
        }

        val canonicalText = rawText.substring(0, match.shaStart) + rawText.substring(match.shaEnd)
        val actualSha = sha256HexUtf8(canonicalText)
        if (!MessageDigest.isEqual(actualSha.toByteArray(Charsets.US_ASCII), match.sha.toByteArray(Charsets.US_ASCII))) {
            throw ModelIntegrityError(
                "Router model SHA-256 mismatch: expected ${match.sha}, computed $actualSha.",
            )
        }
        return match.sha to parsed
    }

    fun verifyModelSha256Text(rawText: String): String = verifyModelSha256AndParse(rawText).first

    fun resolveArtifactsDir(artifactsDir: File? = null): File {
        if (artifactsDir != null) {
            val resolved = artifactsDir.canonicalFile
            if (!resolved.isDirectory) {
                throw FileNotFoundException("Artifacts directory does not exist: ${resolved.path}")
            }
            return resolved
        }

        val envVal = System.getenv(ARTIFACTS_DIR_ENV)
        if (!envVal.isNullOrBlank()) {
            val resolved = File(envVal).canonicalFile
            if (!resolved.isDirectory) {
                throw FileNotFoundException(
                    "$ARTIFACTS_DIR_ENV points to a non-existent directory: ${resolved.path}",
                )
            }
            return resolved
        }

        var cursor: File? = File(System.getProperty("user.dir") ?: ".").canonicalFile
        while (cursor != null) {
            val candidate = File(File(cursor, "shared"), "router_model")
            if (candidate.isDirectory && (
                    File(candidate, MODEL_FILENAME).isFile ||
                        File(candidate, POLICY_DEFAULTS_FILENAME).isFile
                    )
            ) {
                return candidate
            }
            cursor = cursor.parentFile
        }

        throw FileNotFoundException(
            "Could not locate shared/router_model directory. Set $ARTIFACTS_DIR_ENV or pass artifactsDir.",
        )
    }

    // -----------------------------------------------------------------------
    // Strict JSON Field Extraction Helpers
    // -----------------------------------------------------------------------

    private fun requireObject(value: StrictJsonValue?, name: String): StrictJsonObject =
        value as? StrictJsonObject
            ?: throw ArtifactValidationError("Expected object for '$name'.")

    private fun requireArray(value: StrictJsonValue?, name: String): StrictJsonArray =
        value as? StrictJsonArray
            ?: throw ArtifactValidationError("Expected array for '$name'.")

    private fun requireString(value: StrictJsonValue?, name: String): String =
        (value as? StrictJsonString)?.value
            ?: throw ArtifactValidationError("Expected string for '$name'.")

    private fun optionalStrictString(value: StrictJsonValue?, name: String): String = when (value) {
        null, StrictJsonNull -> ""
        is StrictJsonString -> value.value
        else -> throw ArtifactValidationError("Expected string or null for '$name'.")
    }

    private fun requireBoolean(value: StrictJsonValue?, name: String): Boolean =
        (value as? StrictJsonBoolean)?.value
            ?: throw ArtifactValidationError("Expected boolean for '$name'.")

    private fun requireInt(value: StrictJsonValue?, name: String): Int {
        val num = value as? StrictJsonNumber
            ?: throw ArtifactValidationError("Expected integer for '$name'.")
        return num.toExactIntOrNull()
            ?: throw ArtifactValidationError("Expected integer for '$name', got '${num.raw}'.")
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

    private fun requireNonNegativeDouble(value: StrictJsonValue?, name: String): Double {
        val d = requireFiniteDouble(value, name)
        if (d < 0.0) {
            throw ArtifactValidationError("$name must be >= 0.0, got $d")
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

    // -----------------------------------------------------------------------
    // 1. Router Model Loader
    // -----------------------------------------------------------------------

    fun loadRouterModel(file: File, verifySha256: Boolean = true): RouterModelArtifact {
        val rawText = readUtf8Raw(file, integrityMode = verifySha256)
        return loadRouterModelFromJsonText(rawText, verifySha256 = verifySha256)
    }

    fun loadRouterModelFromJsonText(rawText: String, verifySha256: Boolean = true): RouterModelArtifact {
        val (verifiedSha, doc) = if (verifySha256) {
            verifyModelSha256AndParse(rawText)
        } else {
            val parsed = parseStrict(rawText, integrityMode = false)
            if (parsed !is StrictJsonObject) {
                throw ArtifactValidationError("Router model JSON root must be an object.")
            }
            "" to parsed
        }

        val schemaVersion = (doc["schema_version"] as? StrictJsonString)?.value ?: ""
        if (schemaVersion != "1.0.0") {
            throw ArtifactValidationError("Unsupported router model schema_version: '$schemaVersion'")
        }
        val modelId = (doc["model_id"] as? StrictJsonString)?.value ?: ""
        if (modelId.isEmpty()) {
            throw ArtifactValidationError("model_id must be non-empty.")
        }
        val architecture = (doc["architecture"] as? StrictJsonString)?.value ?: ""
        if (architecture != "tfidf_dense_multinomial_logreg") {
            throw ArtifactValidationError("Unsupported architecture: '$architecture'")
        }
        val trainedAtUtc = (doc["trained_at_utc"] as? StrictJsonString)?.value ?: ""
        if (trainedAtUtc.isEmpty()) {
            throw ArtifactValidationError("trained_at_utc must be non-empty.")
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
        if (temperature <= 0.0) {
            throw ArtifactValidationError("calibration.temperature must be > 0, got $temperature")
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

        val textPrepObj = requireObject(doc["text_preprocessing"], "text_preprocessing")
        val charMode = (textPrepObj["char_mode"] as? StrictJsonString)?.value
        if (charMode != "char_wb_per_whitespace_token_codepoints") {
            throw ArtifactValidationError("Unsupported char_mode: '$charMode'")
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

        val rawDense = doc["dense_features"] as? StrictJsonArray
        if (rawDense == null || rawDense.elements.size != FeatureExtractor.DENSE_FEATURE_NAMES.size) {
            throw ArtifactValidationError(
                "dense_features must have exact length ${FeatureExtractor.DENSE_FEATURE_NAMES.size}.",
            )
        }
        val denseSpecs = ArrayList<DenseFeatureSpec>(FeatureExtractor.DENSE_FEATURE_NAMES.size)
        for (i in FeatureExtractor.DENSE_FEATURE_NAMES.indices) {
            val expectedName = FeatureExtractor.DENSE_FEATURE_NAMES[i]
            val item = requireObject(rawDense.elements[i], "dense_features[$i]")
            val name = (item["name"] as? StrictJsonString)?.value ?: ""
            if (name != expectedName) {
                throw ArtifactValidationError(
                    "dense_features[$i].name must be '$expectedName', got '$name'",
                )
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

        return RouterModelArtifact(
            schemaVersion = schemaVersion,
            modelId = modelId,
            architecture = architecture,
            trainedAtUtc = trainedAtUtc,
            trainDatasetSha256 = trainDatasetSha256,
            artifactSha256 = artifactSha256,
            classes = expectedClasses,
            temperature = temperature,
            thresholds = thresholds,
            textPreprocessing = textPreprocessing,
            cueLists = cueLists,
            tfidfVocab = tfidfVocab,
            denseFeatures = denseSpecs,
            intercepts = intercepts,
            metadata = metadata,
        )
    }

    // -----------------------------------------------------------------------
    // 2. PII Rules Loader
    // -----------------------------------------------------------------------

    fun loadPiiRules(file: File): PiiRulesArtifact {
        val rawText = readUtf8Raw(file, integrityMode = false)
        return loadPiiRulesFromJsonText(rawText)
    }

    fun loadPiiRulesFromJsonText(rawText: String): PiiRulesArtifact {
        val parsed = parseStrict(rawText, integrityMode = false)
        val doc = parsed as? StrictJsonObject
            ?: throw ArtifactValidationError("pii_rules_v1.json root must be an object.")

        val engineFlagsVal = doc["engine_flags"]
        val engineFlags = if (engineFlagsVal == null) {
            null
        } else {
            requireObject(engineFlagsVal, "engine_flags")
        }
        val asciiOnlyVal = engineFlags?.get("ascii_only")
        val asciiOnly = if (asciiOnlyVal == null) {
            true
        } else {
            requireBoolean(asciiOnlyVal, "engine_flags.ascii_only")
        }

        val validatorCfg = requireObject(doc["validator_config"], "validator_config")
        val ibanLengthsRaw = requireObject(
            validatorCfg["iban_country_lengths"],
            "validator_config.iban_country_lengths",
        )
        if (ibanLengthsRaw.entries.isEmpty()) {
            throw ArtifactValidationError("validator_config.iban_country_lengths must be non-empty.")
        }
        val ibanLengths = LinkedHashMap<String, Int>(ibanLengthsRaw.entries.size)
        for ((k, v) in ibanLengthsRaw.entries) {
            val len = requireInt(v, "iban_country_lengths.$k")
            if (len <= 0) {
                throw ArtifactValidationError("iban_country_lengths.$k must be > 0, got $len")
            }
            ibanLengths[k.uppercase(Locale.ROOT)] = len
        }

        val rawRules = doc["rules"] as? StrictJsonArray
        if (rawRules == null || rawRules.elements.isEmpty()) {
            throw ArtifactValidationError("pii_rules_v1.json 'rules' must be a non-empty list.")
        }

        val rules = ArrayList<PiiRuleSpec>(rawRules.elements.size)
        val seenIds = HashSet<String>()
        for (i in rawRules.elements.indices) {
            val entry = requireObject(rawRules.elements[i], "rules[$i]")
            val ruleId = requireString(entry["id"], "rules[$i].id")
            if (ruleId.isBlank()) {
                throw ArtifactValidationError("rules[$i].id must be non-empty.")
            }
            if (!seenIds.add(ruleId)) {
                throw ArtifactValidationError("Duplicate PII rule id: '$ruleId'")
            }
            val category = try {
                PiiCategory.fromWireValue(requireString(entry["category"], "rules[$i].category"))
            } catch (e: IllegalArgumentException) {
                throw ArtifactValidationError(e.message ?: "Invalid category", e)
            }
            val riskTier = try {
                PiiRiskTier.fromWireValue(requireString(entry["risk_tier"], "rules[$i].risk_tier"))
            } catch (e: IllegalArgumentException) {
                throw ArtifactValidationError(e.message ?: "Invalid risk_tier", e)
            }
            val priority = requireInt(entry["priority"], "rules[$i].priority")
            val pattern = requireString(entry["pattern"], "rules[$i].pattern")
            val ignoreCaseVal = entry["ignore_case"]
            val ignoreCase = if (ignoreCaseVal == null) {
                false
            } else {
                requireBoolean(ignoreCaseVal, "rules[$i].ignore_case")
            }
            val matchGroup = entry["match_group"]?.let { requireInt(it, "rules[$i].match_group") } ?: 0
            val validatorVal = entry["validator"]
            val validator: String? = when (validatorVal) {
                null, StrictJsonNull -> null
                is StrictJsonString -> validatorVal.value
                else -> throw ArtifactValidationError("Invalid validator type on rule '$ruleId'")
            }
            if (validator !in VALID_VALIDATORS) {
                throw ArtifactValidationError("Unknown PII validator '$validator' on rule '$ruleId'")
            }

            val flags = compilePiiRegexFlags(asciiOnly, ignoreCase)
            val compiled = try {
                Pattern.compile(pattern, flags)
            } catch (exc: PatternSyntaxException) {
                throw ArtifactValidationError("Invalid regex in PII rule '$ruleId': ${exc.message}", exc)
            }
            val groupCount = compiled.matcher("").groupCount()
            if (matchGroup < 0 || matchGroup > groupCount) {
                throw ArtifactValidationError(
                    "match_group=$matchGroup out of bounds for rule '$ruleId' (groups=$groupCount)",
                )
            }
            rules.add(
                PiiRuleSpec(
                    id = ruleId,
                    category = category,
                    riskTier = riskTier,
                    priority = priority,
                    pattern = pattern,
                    ignoreCase = ignoreCase,
                    matchGroup = matchGroup,
                    validator = validator,
                ),
            )
        }

        return PiiRulesArtifact(
            schemaVersion = requireString(doc["schema_version"], "schema_version"),
            rulesVersion = requireString(doc["rules_version"], "rules_version"),
            asciiOnly = asciiOnly,
            placeholderTemplate = requireString(doc["placeholder_template"], "placeholder_template"),
            overlapPolicy = requireString(doc["overlap_policy"], "overlap_policy"),
            ibanCountryLengths = ibanLengths,
            rules = rules,
        )
    }

    internal fun compilePiiRegexFlags(asciiOnly: Boolean, ignoreCase: Boolean): Int =
        if (asciiOnly) {
            if (ignoreCase) Pattern.CASE_INSENSITIVE else 0
        } else {
            Pattern.UNICODE_CHARACTER_CLASS or
                (if (ignoreCase) Pattern.CASE_INSENSITIVE or Pattern.UNICODE_CASE else 0)
        }

    // -----------------------------------------------------------------------
    // 3. Policy Defaults Loader
    // -----------------------------------------------------------------------

    fun loadPolicyDefaults(file: File): PolicyDefaultsArtifact {
        val rawText = readUtf8Raw(file, integrityMode = false)
        return loadPolicyDefaultsFromJsonText(rawText)
    }

    fun loadPolicyDefaultsFromJsonText(rawText: String): PolicyDefaultsArtifact {
        val parsed = parseStrict(rawText, integrityMode = false)
        val doc = parsed as? StrictJsonObject
            ?: throw ArtifactValidationError("policy_defaults_v1.json root must be an object.")

        val t = requireObject(doc["thresholds"], "thresholds")
        val charsPerToken = requireFiniteDouble(t["chars_per_token_estimate"], "chars_per_token_estimate")
        if (charsPerToken <= 0.0) {
            throw ArtifactValidationError("chars_per_token_estimate must be > 0, got $charsPerToken")
        }
        val thermalSevereMinStatus = try {
            ThermalStatus.fromWireValue(requireString(t["thermal_severe_min_status"], "thermal_severe_min_status"))
        } catch (e: IllegalArgumentException) {
            throw ArtifactValidationError(e.message ?: "Invalid thermal status", e)
        }

        val maxEffectiveThreshold = requireFiniteDouble(
            t["max_effective_threshold"],
            "max_effective_threshold",
        )
        if (maxEffectiveThreshold !in 0.0..1.0) {
            throw ArtifactValidationError(
                "thresholds.max_effective_threshold must be in [0.0, 1.0], got $maxEffectiveThreshold",
            )
        }

        val thresholds = PolicyThresholds(
            minFreeRamMb = requireInt(t["min_free_ram_mb"], "min_free_ram_mb"),
            minFreeRamBeforeLoadMb = requireInt(t["min_free_ram_before_load_mb"], "min_free_ram_before_load_mb"),
            lowBatteryPct = requireInt(t["low_battery_pct"], "low_battery_pct"),
            lowBatteryPCloud = requireFiniteDouble(t["low_battery_p_cloud"], "low_battery_p_cloud"),
            lowBatteryTokenThreshold = requireInt(t["low_battery_token_threshold"], "low_battery_token_threshold"),
            thermalModeratePCloud = requireFiniteDouble(t["thermal_moderate_p_cloud"], "thermal_moderate_p_cloud"),
            thermalSevereMinStatus = thermalSevereMinStatus,
            thermalHeadroomLight = requireFiniteDouble(t["thermal_headroom_light"], "thermal_headroom_light"),
            thermalHeadroomModerate = requireFiniteDouble(t["thermal_headroom_moderate"], "thermal_headroom_moderate"),
            thermalHeadroomSevere = requireFiniteDouble(t["thermal_headroom_severe"], "thermal_headroom_severe"),
            maxLocalInputTokens = requireInt(t["max_local_input_tokens"], "max_local_input_tokens"),
            charsPerTokenEstimate = charsPerToken,
            poorNetworkMaxKbps = requireInt(t["poor_network_max_kbps"], "poor_network_max_kbps"),
            poorNetworkFreshnessOverride = requireFiniteDouble(
                t["poor_network_freshness_override"],
                "poor_network_freshness_override",
            ),
            poorNetworkThresholdBoost = requireFiniteDouble(
                t["poor_network_threshold_boost"],
                "poor_network_threshold_boost",
            ),
            maxEffectiveThreshold = maxEffectiveThreshold,
        )

        val p = requireObject(doc["privacy"], "privacy")
        val defaultMode = try {
            PrivacyMode.fromWireValue(requireString(p["default_mode"], "privacy.default_mode"))
        } catch (e: IllegalArgumentException) {
            throw ArtifactValidationError(e.message ?: "Invalid privacy mode", e)
        }
        val privacy = PrivacyConfig(
            defaultMode = defaultMode,
            pinOnHighRiskOnly = requireBoolean(p["pin_on_high_risk_only"], "privacy.pin_on_high_risk_only"),
        )

        val c = requireObject(doc["cascade"], "cascade")
        val w = requireObject(c["weights"], "cascade.weights")
        val weights = CascadeWeights(
            refusalStalenessCue = requireNonNegativeDouble(
                w["refusal_staleness_cue"],
                "cascade.weights.refusal_staleness_cue",
            ),
            repetitionOrLowDiversity = requireNonNegativeDouble(
                w["repetition_or_low_diversity"],
                "cascade.weights.repetition_or_low_diversity",
            ),
            degenerateShortOutput = requireNonNegativeDouble(
                w["degenerate_short_output"],
                "cascade.weights.degenerate_short_output",
            ),
            lowMeanLogprob = requireNonNegativeDouble(
                w["low_mean_logprob"],
                "cascade.weights.low_mean_logprob",
            ),
        )

        val rawPatterns = requireArray(c["refusal_staleness_patterns"], "cascade.refusal_staleness_patterns")
        val patterns = ArrayList<String>(rawPatterns.elements.size)
        for (i in rawPatterns.elements.indices) {
            val pat = requireString(rawPatterns.elements[i], "cascade.refusal_staleness_patterns[$i]")
            try {
                Pattern.compile(pat, Pattern.CASE_INSENSITIVE)
            } catch (exc: PatternSyntaxException) {
                throw ArtifactValidationError("Invalid cascade refusal_staleness_pattern '$pat': ${exc.message}", exc)
            }
            patterns.add(pat)
        }

        val prefixesArr = requireArray(c["classification_prompt_prefixes"], "cascade.classification_prompt_prefixes")
        val prefixes = prefixesArr.elements.mapIndexed { idx, el ->
            requireString(el, "cascade.classification_prompt_prefixes[$idx]")
        }
        val phrasesArr = c["classification_prompt_phrases"]?.let {
            requireArray(it, "cascade.classification_prompt_phrases")
        }
        val phrases = phrasesArr?.elements?.mapIndexed { idx, el ->
            requireString(el, "cascade.classification_prompt_phrases[$idx]")
        } ?: emptyList()

        val maxCascadeHops = requireInt(c["max_cascade_hops"], "cascade.max_cascade_hops")
        if (maxCascadeHops < 0) {
            throw ArtifactValidationError("cascade.max_cascade_hops must be >= 0, got $maxCascadeHops")
        }
        val escalateThreshold = requireFiniteDouble(c["escalate_threshold"], "cascade.escalate_threshold")
        if (escalateThreshold !in 0.0..1.0) {
            throw ArtifactValidationError("cascade.escalate_threshold must be in [0.0, 1.0], got $escalateThreshold")
        }
        val repetitionNgramSize = requireInt(c["repetition_ngram_size"], "cascade.repetition_ngram_size")
        if (repetitionNgramSize < 1) {
            throw ArtifactValidationError("cascade.repetition_ngram_size must be >= 1, got $repetitionNgramSize")
        }
        val repetitionMinRepeats = requireInt(c["repetition_min_repeats"], "cascade.repetition_min_repeats")
        if (repetitionMinRepeats < 1) {
            throw ArtifactValidationError("cascade.repetition_min_repeats must be >= 1, got $repetitionMinRepeats")
        }
        val lowDiversityMinTokens = requireInt(c["low_diversity_min_tokens"], "cascade.low_diversity_min_tokens")
        if (lowDiversityMinTokens < 1) {
            throw ArtifactValidationError("cascade.low_diversity_min_tokens must be >= 1, got $lowDiversityMinTokens")
        }
        val lowDiversityMaxUniqueRatio = requireFiniteDouble(
            c["low_diversity_max_unique_ratio"],
            "cascade.low_diversity_max_unique_ratio",
        )
        if (lowDiversityMaxUniqueRatio !in 0.0..1.0) {
            throw ArtifactValidationError(
                "cascade.low_diversity_max_unique_ratio must be in [0.0, 1.0], got $lowDiversityMaxUniqueRatio",
            )
        }
        val minNonClassificationChars = requireInt(
            c["min_non_classification_chars"],
            "cascade.min_non_classification_chars",
        )
        if (minNonClassificationChars < 0) {
            throw ArtifactValidationError(
                "cascade.min_non_classification_chars must be >= 0, got $minNonClassificationChars",
            )
        }

        val cascade = CascadeConfig(
            enabledByDefault = requireBoolean(c["enabled_by_default"], "cascade.enabled_by_default"),
            maxCascadeHops = maxCascadeHops,
            escalateThreshold = escalateThreshold,
            weights = weights,
            repetitionNgramSize = repetitionNgramSize,
            repetitionMinRepeats = repetitionMinRepeats,
            lowDiversityMinTokens = lowDiversityMinTokens,
            lowDiversityMaxUniqueRatio = lowDiversityMaxUniqueRatio,
            minNonClassificationChars = minNonClassificationChars,
            minMeanTokenLogprob = requireFiniteDouble(
                c["min_mean_token_logprob"],
                "cascade.min_mean_token_logprob",
            ),
            classificationPromptPrefixes = prefixes,
            refusalStalenessPatterns = patterns,
            classificationPromptPhrases = phrases,
        )

        val utilityPolicy = parseOptionalUtilityPolicy(doc["utility_policy"])
        val streamingCascade = parseOptionalStreamingCascade(doc["streaming_cascade"])

        return PolicyDefaultsArtifact(
            schemaVersion = requireString(doc["schema_version"], "schema_version"),
            policyId = requireString(doc["policy_id"], "policy_id"),
            thresholds = thresholds,
            privacy = privacy,
            cascade = cascade,
            utilityPolicy = utilityPolicy,
            streamingCascade = streamingCascade,
        )
    }

    private fun requireProbVec4(value: StrictJsonValue?, fieldName: String): DoubleArray {
        val arr = requireArray(value, fieldName)
        if (arr.elements.size != 4) {
            throw ArtifactValidationError("$fieldName must be a 4-element numeric list.")
        }
        return DoubleArray(4) { i ->
            val v = requireFiniteDouble(arr.elements[i], "$fieldName[$i]")
            if (v !in 0.0..1.0) {
                throw ArtifactValidationError("$fieldName[$i] must be in [0.0, 1.0], got $v")
            }
            v
        }
    }

    private fun parseOptionalUtilityPolicy(raw: StrictJsonValue?): UtilityPolicyConfig {
        val defaults = UtilityPolicyConfig()
        if (raw == null || raw is StrictJsonNull) return defaults
        val obj = requireObject(raw, "utility_policy")

        val defaultPreset = obj["default_preset"]?.let {
            try {
                UtilityPreset.fromWireValue(requireString(it, "utility_policy.default_preset"))
            } catch (e: IllegalArgumentException) {
                throw ArtifactValidationError(e.message ?: "Invalid utility_policy.default_preset", e)
            }
        } ?: defaults.defaultPreset

        val qAcc = obj["q_local_accepted"]?.let {
            requireProbVec4(it, "utility_policy.q_local_accepted")
        } ?: defaults.qLocalAccepted
        val qRej = obj["q_local_rejected"]?.let {
            requireProbVec4(it, "utility_policy.q_local_rejected")
        } ?: defaults.qLocalRejected
        val rho = obj["cascade_trigger_rate"]?.let {
            requireProbVec4(it, "utility_policy.cascade_trigger_rate")
        } ?: defaults.cascadeTriggerRate
        val qCloud = obj["q_cloud"]?.let {
            requireProbVec4(it, "utility_policy.q_cloud")
        } ?: defaults.qCloud
        val qCloudDirect = obj["q_cloud_direct"]?.let {
            requireProbVec4(it, "utility_policy.q_cloud_direct")
        } ?: defaults.qCloudDirect

        for (i in 0 until 4) {
            if (qRej[i] > qAcc[i]) {
                throw ArtifactValidationError(
                    "utility_policy.q_local_rejected[$i] (${qRej[i]}) must be <= " +
                        "q_local_accepted[$i] (${qAcc[i]}).",
                )
            }
        }

        val earlyAbortAlpha = obj["early_abort_alpha"]?.let {
            requireFiniteDouble(it, "utility_policy.early_abort_alpha")
        } ?: defaults.earlyAbortAlpha
        if (earlyAbortAlpha <= 0.0 || earlyAbortAlpha > 1.0) {
            throw ArtifactValidationError(
                "utility_policy.early_abort_alpha must be in (0.0, 1.0], got $earlyAbortAlpha",
            )
        }

        val refCost = obj["reference_cloud_cost_usd"]?.let {
            requireFiniteDouble(it, "utility_policy.reference_cloud_cost_usd")
        } ?: defaults.referenceCloudCostUsd
        if (refCost <= 0.0) {
            throw ArtifactValidationError(
                "utility_policy.reference_cloud_cost_usd must be > 0, got $refCost",
            )
        }

        val refLat = obj["reference_latency_ms"]?.let {
            requireFiniteDouble(it, "utility_policy.reference_latency_ms")
        } ?: defaults.referenceLatencyMs
        if (refLat <= 0.0) {
            throw ArtifactValidationError(
                "utility_policy.reference_latency_ms must be > 0, got $refLat",
            )
        }

        val cloudBasePenalty = obj["cloud_base_penalty"]?.let {
            requireNonNegativeDouble(it, "utility_policy.cloud_base_penalty")
        } ?: defaults.cloudBasePenalty

        val directCtxTok = obj["direct_llm_context_overhead_tokens"]?.let {
            requireInt(it, "utility_policy.direct_llm_context_overhead_tokens")
        } ?: defaults.directLlmContextOverheadTokens
        val directOutTok = obj["direct_llm_output_tokens"]?.let {
            requireInt(it, "utility_policy.direct_llm_output_tokens")
        } ?: defaults.directLlmOutputTokens
        if (directCtxTok < 0 || directOutTok < 0) {
            throw ArtifactValidationError("utility_policy direct LLM token counts must be >= 0.")
        }

        val presets = LinkedHashMap<UtilityPreset, UtilityPresetWeights>(defaults.presets)
        obj["presets"]?.let { rawPresets ->
            val presetsObj = requireObject(rawPresets, "utility_policy.presets")
            for ((key, value) in presetsObj.entries) {
                val presetEnum = try {
                    UtilityPreset.fromWireValue(key)
                } catch (e: IllegalArgumentException) {
                    throw ArtifactValidationError(e.message ?: "Invalid preset '$key'", e)
                }
                val pObj = requireObject(value, "utility_policy.presets.$key")
                presets[presetEnum] = UtilityPresetWeights(
                    lambdaCost = requireNonNegativeDouble(
                        pObj["lambda_cost"],
                        "utility_policy.presets.$key.lambda_cost",
                    ),
                    lambdaLatency = requireNonNegativeDouble(
                        pObj["lambda_latency"],
                        "utility_policy.presets.$key.lambda_latency",
                    ),
                    lambdaDevice = requireNonNegativeDouble(
                        pObj["lambda_device"],
                        "utility_policy.presets.$key.lambda_device",
                    ),
                    gammaCascade = requireNonNegativeDouble(
                        pObj["gamma_cascade"],
                        "utility_policy.presets.$key.gamma_cascade",
                    ),
                )
            }
        }

        return UtilityPolicyConfig(
            defaultPreset = defaultPreset,
            qLocalAccepted = qAcc,
            qLocalRejected = qRej,
            cascadeTriggerRate = rho,
            qCloud = qCloud,
            qCloudDirect = qCloudDirect,
            earlyAbortAlpha = earlyAbortAlpha,
            referenceCloudCostUsd = refCost,
            referenceLatencyMs = refLat,
            cloudBasePenalty = cloudBasePenalty,
            directLlmContextOverheadTokens = directCtxTok,
            directLlmOutputTokens = directOutTok,
            presets = presets,
        )
    }

    private fun parseOptionalStreamingCascade(raw: StrictJsonValue?): StreamingCascadeConfig {
        val defaults = StreamingCascadeConfig()
        if (raw == null || raw is StrictJsonNull) return defaults
        val obj = requireObject(raw, "streaming_cascade")

        val checkpointInterval = obj["checkpoint_chunk_interval"]?.let {
            requireInt(it, "streaming_cascade.checkpoint_chunk_interval")
        } ?: defaults.checkpointChunkInterval
        if (checkpointInterval < 1) {
            throw ArtifactValidationError(
                "streaming_cascade.checkpoint_chunk_interval must be >= 1, got $checkpointInterval",
            )
        }

        val checkpointCharStride = obj["checkpoint_char_stride"]?.let {
            requireInt(it, "streaming_cascade.checkpoint_char_stride")
        } ?: defaults.checkpointCharStride
        if (checkpointCharStride < 1) {
            throw ArtifactValidationError(
                "streaming_cascade.checkpoint_char_stride must be >= 1, got $checkpointCharStride",
            )
        }

        val sentenceMinChars = obj["sentence_boundary_min_chars"]?.let {
            requireInt(it, "streaming_cascade.sentence_boundary_min_chars")
        } ?: defaults.sentenceBoundaryMinChars
        if (sentenceMinChars < 0) {
            throw ArtifactValidationError(
                "streaming_cascade.sentence_boundary_min_chars must be >= 0, got $sentenceMinChars",
            )
        }

        val prefixThresh = obj["prefix_escalate_threshold"]?.let {
            requireFiniteDouble(it, "streaming_cascade.prefix_escalate_threshold")
        } ?: defaults.prefixEscalateThreshold
        if (prefixThresh !in 0.0..1.0) {
            throw ArtifactValidationError(
                "streaming_cascade.prefix_escalate_threshold must be in [0.0, 1.0], got $prefixThresh",
            )
        }

        val exAnteThresh = obj["ex_ante_p_cloud_threshold"]?.let {
            requireFiniteDouble(it, "streaming_cascade.ex_ante_p_cloud_threshold")
        } ?: defaults.exAntePCloudThreshold
        if (exAnteThresh !in 0.0..1.0) {
            throw ArtifactValidationError(
                "streaming_cascade.ex_ante_p_cloud_threshold must be in [0.0, 1.0], got $exAnteThresh",
            )
        }

        val minLogprobTokens = obj["min_logprob_tokens"]?.let {
            requireInt(it, "streaming_cascade.min_logprob_tokens")
        } ?: defaults.minLogprobTokens
        if (minLogprobTokens < 1) {
            throw ArtifactValidationError(
                "streaming_cascade.min_logprob_tokens must be >= 1, got $minLogprobTokens",
            )
        }

        val degenMinChars = obj["degenerate_non_alnum_min_chars"]?.let {
            requireInt(it, "streaming_cascade.degenerate_non_alnum_min_chars")
        } ?: defaults.degenerateNonAlnumMinChars
        if (degenMinChars < 1) {
            throw ArtifactValidationError(
                "streaming_cascade.degenerate_non_alnum_min_chars must be >= 1, got $degenMinChars",
            )
        }

        val maxPrefill = obj["max_prefill_stall_ms"]?.let {
            requireFiniteDouble(it, "streaming_cascade.max_prefill_stall_ms")
        } ?: defaults.maxPrefillStallMs
        val maxInter = obj["max_inter_token_stall_ms"]?.let {
            requireFiniteDouble(it, "streaming_cascade.max_inter_token_stall_ms")
        } ?: defaults.maxInterTokenStallMs
        if (maxPrefill <= 0.0 || maxInter <= 0.0) {
            throw ArtifactValidationError("streaming_cascade stall thresholds must be > 0.0.")
        }

        return StreamingCascadeConfig(
            enabled = obj["enabled"]?.let { requireBoolean(it, "streaming_cascade.enabled") } ?: defaults.enabled,
            checkpointChunkInterval = checkpointInterval,
            checkpointCharStride = checkpointCharStride,
            sentenceBoundaryMinChars = sentenceMinChars,
            prefixEscalateThreshold = prefixThresh,
            weightRefusalStaleness = obj["weight_refusal_staleness"]?.let {
                requireNonNegativeDouble(it, "streaming_cascade.weight_refusal_staleness")
            } ?: defaults.weightRefusalStaleness,
            weightRepetitionOrLowDiversity = obj["weight_repetition_or_low_diversity"]?.let {
                requireNonNegativeDouble(it, "streaming_cascade.weight_repetition_or_low_diversity")
            } ?: defaults.weightRepetitionOrLowDiversity,
            weightDegenerateNonAlnum = obj["weight_degenerate_non_alnum"]?.let {
                requireNonNegativeDouble(it, "streaming_cascade.weight_degenerate_non_alnum")
            } ?: defaults.weightDegenerateNonAlnum,
            weightGenerationStall = obj["weight_generation_stall"]?.let {
                requireNonNegativeDouble(it, "streaming_cascade.weight_generation_stall")
            } ?: defaults.weightGenerationStall,
            weightLowMeanLogprob = obj["weight_low_mean_logprob"]?.let {
                requireNonNegativeDouble(it, "streaming_cascade.weight_low_mean_logprob")
            } ?: defaults.weightLowMeanLogprob,
            weightMarginalLogprob = obj["weight_marginal_logprob"]?.let {
                requireNonNegativeDouble(it, "streaming_cascade.weight_marginal_logprob")
            } ?: defaults.weightMarginalLogprob,
            exAntePCloudThreshold = exAnteThresh,
            exAnteUncertaintyBoostWeight = obj["ex_ante_uncertainty_boost_weight"]?.let {
                requireNonNegativeDouble(it, "streaming_cascade.ex_ante_uncertainty_boost_weight")
            } ?: defaults.exAnteUncertaintyBoostWeight,
            marginalLogprobThreshold = obj["marginal_logprob_threshold"]?.let {
                requireFiniteDouble(it, "streaming_cascade.marginal_logprob_threshold")
            } ?: defaults.marginalLogprobThreshold,
            minLogprobTokens = minLogprobTokens,
            degenerateNonAlnumMinChars = degenMinChars,
            maxPrefillStallMs = maxPrefill,
            maxInterTokenStallMs = maxInter,
        )
    }

    // -----------------------------------------------------------------------
    // 4. Pricing Loader
    // -----------------------------------------------------------------------

    fun loadPricing(file: File): PricingArtifact {
        val rawText = readUtf8Raw(file, integrityMode = false)
        return loadPricingFromJsonText(rawText)
    }

    fun loadPricingFromJsonText(rawText: String): PricingArtifact {
        val parsed = parseStrict(rawText, integrityMode = false)
        val doc = parsed as? StrictJsonObject
            ?: throw ArtifactValidationError("pricing_v1.json root must be an object.")

        val currency = requireString(doc["currency"], "currency")
        if (currency != "USD") {
            throw ArtifactValidationError("Unsupported pricing currency: '$currency'")
        }

        val assumptionsRaw = requireObject(doc["preflight_assumptions"], "preflight_assumptions")
        val assumedSearchQueries = requireInt(
            assumptionsRaw["assumed_cloud_search_queries"],
            "preflight_assumptions.assumed_cloud_search_queries",
        )
        val assumedOutputTokens = requireInt(
            assumptionsRaw["assumed_cloud_output_tokens"],
            "preflight_assumptions.assumed_cloud_output_tokens",
        )
        val assumedContextOverheadTokens = requireInt(
            assumptionsRaw["assumed_cloud_context_overhead_tokens"],
            "preflight_assumptions.assumed_cloud_context_overhead_tokens",
        )
        if (assumedSearchQueries < 0 || assumedOutputTokens < 0 || assumedContextOverheadTokens < 0) {
            throw ArtifactValidationError(
                "preflight_assumptions fields must be >= 0, got " +
                    "(search_queries=$assumedSearchQueries, output_tokens=$assumedOutputTokens, " +
                    "context_overhead_tokens=$assumedContextOverheadTokens)",
            )
        }
        val assumptions = PreflightAssumptions(
            assumedCloudSearchQueries = assumedSearchQueries,
            assumedCloudOutputTokens = assumedOutputTokens,
            assumedCloudContextOverheadTokens = assumedContextOverheadTokens,
        )

        val fallbackRaw = requireObject(doc["fallback_cloud_rates"], "fallback_cloud_rates")
        val fallbackInRate = requireFiniteDouble(
            fallbackRaw["input_per_1m_usd"],
            "fallback_cloud_rates.input_per_1m_usd",
        )
        val fallbackOutRate = requireFiniteDouble(
            fallbackRaw["output_per_1m_usd"],
            "fallback_cloud_rates.output_per_1m_usd",
        )
        if (fallbackInRate < 0.0 || fallbackOutRate < 0.0) {
            throw ArtifactValidationError(
                "Negative fallback_cloud_rates: input_per_1m_usd=$fallbackInRate, output_per_1m_usd=$fallbackOutRate",
            )
        }
        val fallback = FallbackCloudRates(
            inputPer1mUsd = fallbackInRate,
            outputPer1mUsd = fallbackOutRate,
        )

        val llmModelsRaw = requireObject(doc["llm_models"], "llm_models")
        val llmModels = LinkedHashMap<String, LlmModelPricing>(llmModelsRaw.entries.size)
        for ((modelId, mVal) in llmModelsRaw.entries) {
            val m = requireObject(mVal, "llm_models.$modelId")
            val inRate = requireFiniteDouble(m["input_per_1m_usd"], "$modelId.input_per_1m_usd")
            val outRate = requireFiniteDouble(m["output_per_1m_usd"], "$modelId.output_per_1m_usd")
            if (inRate < 0.0 || outRate < 0.0) {
                throw ArtifactValidationError("Negative pricing rate on model '$modelId'")
            }
            val contextWindowTokens = requireInt(m["context_window_tokens"], "$modelId.context_window_tokens")
            if (contextWindowTokens <= 0) {
                throw ArtifactValidationError(
                    "$modelId.context_window_tokens must be > 0, got $contextWindowTokens",
                )
            }
            llmModels[modelId] = LlmModelPricing(
                modelId = modelId,
                provider = requireString(m["provider"], "$modelId.provider"),
                deployment = requireString(m["deployment"], "$modelId.deployment"),
                inputPer1mUsd = inRate,
                outputPer1mUsd = outRate,
                contextWindowTokens = contextWindowTokens,
                notes = optionalStrictString(m["notes"], "$modelId.notes"),
            )
        }

        val searchRaw = requireObject(doc["search_providers"], "search_providers")
        val searchProviders = LinkedHashMap<String, SearchProviderPricing>(searchRaw.entries.size)
        for ((provId, spVal) in searchRaw.entries) {
            val sp = requireObject(spVal, "search_providers.$provId")
            val rate = requireFiniteDouble(sp["cost_per_query_usd"], "$provId.cost_per_query_usd")
            if (rate < 0.0) {
                throw ArtifactValidationError("Negative search cost on provider '$provId'")
            }
            searchProviders[provId] = SearchProviderPricing(
                providerId = provId,
                costPerQueryUsd = rate,
                requiresApiKey = requireBoolean(sp["requires_api_key"], "$provId.requires_api_key"),
                notes = optionalStrictString(sp["notes"], "$provId.notes"),
            )
        }

        val defaultCloudModel = requireString(doc["default_cloud_model"], "default_cloud_model")
        if (defaultCloudModel !in llmModels) {
            throw ArtifactValidationError("default_cloud_model '$defaultCloudModel' not found in llm_models")
        }
        val defaultSearchProvider = requireString(doc["default_search_provider"], "default_search_provider")
        if (defaultSearchProvider !in searchProviders) {
            throw ArtifactValidationError(
                "default_search_provider '$defaultSearchProvider' not found in search_providers",
            )
        }

        return PricingArtifact(
            schemaVersion = requireString(doc["schema_version"], "schema_version"),
            pricingVersion = requireString(doc["pricing_version"], "pricing_version"),
            currency = currency,
            defaultCloudModel = defaultCloudModel,
            defaultSearchProvider = defaultSearchProvider,
            preflightAssumptions = assumptions,
            fallbackCloudRates = fallback,
            llmModels = llmModels,
            searchProviders = searchProviders,
        )
    }
}
