package com.hybridai.router.core

import java.io.File
import java.nio.charset.CharacterCodingException
import kotlin.system.exitProcess

object RouterCliMain {

    internal data class CliResult(
        val exitCode: Int,
        val stdout: String,
        val stderr: String,
    )

    private const val USAGE_TEXT: String =
        "Usage: router-core [--artifacts-dir <dir>] [--help|-h]\n" +
            "Reads routing request(s) from stdin as:\n" +
            "  - Single JSON object: {\"query\": \"...\", ...}\n" +
            "  - Batch wrapper JSON: {\"cases\": [{...}, ...]}\n" +
            "  - JSON array:         [{...}, ...]\n" +
            "  - JSONL (one JSON object per line)\n" +
            "Writes schema-compliant RouteDecision JSON to stdout.\n"

    internal sealed interface ParsedCliArgs {
        data object Help : ParsedCliArgs
        data class Run(val artifactsDir: File?) : ParsedCliArgs
        data class Error(val message: String) : ParsedCliArgs
    }

    internal fun parseArgs(args: Array<String>): ParsedCliArgs {
        var artifactsDir: File? = null
        var helpRequested = false
        var i = 0
        while (i < args.size) {
            val arg = args[i]
            when {
                arg == "--help" || arg == "-h" -> {
                    helpRequested = true
                    i += 1
                }
                arg == "--artifacts-dir" -> {
                    if (i + 1 >= args.size || args[i + 1].isEmpty()) {
                        return ParsedCliArgs.Error("Missing value for --artifacts-dir\n")
                    }
                    artifactsDir = File(args[i + 1])
                    i += 2
                }
                arg.startsWith("--artifacts-dir=") -> {
                    val path = arg.substringAfter("--artifacts-dir=")
                    if (path.isEmpty()) {
                        return ParsedCliArgs.Error("Missing value for --artifacts-dir=\n")
                    }
                    artifactsDir = File(path)
                    i += 1
                }
                else -> {
                    return ParsedCliArgs.Error("Unknown CLI argument: $arg\n")
                }
            }
        }
        return if (helpRequested) ParsedCliArgs.Help else ParsedCliArgs.Run(artifactsDir)
    }

    @JvmStatic
    fun main(args: Array<String>) {
        // Validate CLI flags BEFORE touching System.in so --help and invalid flags exit immediately
        when (val parsed = parseArgs(args)) {
            ParsedCliArgs.Help -> {
                print(USAGE_TEXT)
                exitProcess(0)
            }
            is ParsedCliArgs.Error -> {
                System.err.print(parsed.message)
                exitProcess(1)
            }
            is ParsedCliArgs.Run -> Unit
        }

        val inputBytes = try {
            System.`in`.readBytes()
        } catch (exc: Exception) {
            System.err.println("Error reading stdin: ${exc.message}")
            exitProcess(1)
        }

        val result = execute(args, inputBytes)
        if (result.stdout.isNotEmpty()) {
            print(result.stdout)
        }
        if (result.stderr.isNotEmpty()) {
            System.err.print(result.stderr)
        }
        if (result.exitCode != 0) {
            exitProcess(result.exitCode)
        }
    }

    internal fun execute(args: Array<String>, inputBytes: ByteArray): CliResult {
        val artifactsDir = when (val parsed = parseArgs(args)) {
            ParsedCliArgs.Help -> return CliResult(exitCode = 0, stdout = USAGE_TEXT, stderr = "")
            is ParsedCliArgs.Error -> return CliResult(exitCode = 1, stdout = "", stderr = parsed.message)
            is ParsedCliArgs.Run -> parsed.artifactsDir
        }

        val rawInput = try {
            inputBytes.decodeToString(throwOnInvalidSequence = true)
        } catch (exc: CharacterCodingException) {
            return CliResult(exitCode = 1, stdout = "", stderr = "Invalid UTF-8 stdin input: ${exc.message}\n")
        }

        if (rawInput.trim().isEmpty()) {
            return CliResult(exitCode = 1, stdout = "", stderr = "Empty stdin input; expected JSON or JSONL.\n")
        }

        val engine = try {
            HybridRouterEngine.fromDirectory(artifactsDir)
        } catch (exc: Exception) {
            return CliResult(exitCode = 1, stdout = "", stderr = "Failed to load router artifacts: ${exc.message}\n")
        }

        return try {
            val output = processInput(engine, rawInput)
            CliResult(exitCode = 0, stdout = output, stderr = "")
        } catch (exc: Exception) {
            CliResult(exitCode = 1, stdout = "", stderr = "Routing error: ${exc.message}\n")
        }
    }

    private fun processInput(engine: HybridRouterEngine, rawInput: String): String {
        val fullParseResult = runCatching { StrictJsonParser.parse(rawInput) }
        if (fullParseResult.isSuccess) {
            return when (val parsed = fullParseResult.getOrThrow()) {
                is StrictJsonObject -> {
                    if (parsed.containsKey("cases")) {
                        val casesVal = parsed["cases"] as? StrictJsonArray
                            ?: throw IllegalArgumentException("'cases' field must be a JSON array.")
                        val results = casesVal.elements.mapIndexed { idx, elem ->
                            val obj = elem as? StrictJsonObject
                                ?: throw IllegalArgumentException("cases[$idx] must be a JSON object.")
                            evaluateCaseToJson(engine, obj)
                        }
                        "{\"results\":[${results.joinToString(",")}]}\n"
                    } else {
                        evaluateCaseToJson(engine, parsed) + "\n"
                    }
                }
                is StrictJsonArray -> {
                    val results = parsed.elements.mapIndexed { idx, elem ->
                        val obj = elem as? StrictJsonObject
                            ?: throw IllegalArgumentException("Case at index $idx must be a JSON object.")
                        evaluateCaseToJson(engine, obj)
                    }
                    "[${results.joinToString(",")}]\n"
                }
                else -> throw IllegalArgumentException("Expected JSON object, array, or JSONL input.")
            }
        }

        // Fall back to strict JSONL when input contains multiple non-blank lines
        val lines = rawInput
            .split('\n')
            .map { it.trimEnd('\r') }
            .filter { it.trim().isNotEmpty() }

        if (lines.size < 2) {
            throw fullParseResult.exceptionOrNull()
                ?: IllegalArgumentException("Malformed JSON input.")
        }

        // Parse & evaluate ALL lines before producing stdout so partial failures emit empty stdout
        val results = ArrayList<String>(lines.size)
        for (lineIdx in lines.indices) {
            val lineVal = try {
                StrictJsonParser.parse(lines[lineIdx])
            } catch (exc: StrictJsonException) {
                throw IllegalArgumentException("Malformed JSON on line ${lineIdx + 1}: ${exc.message}", exc)
            }
            val obj = lineVal as? StrictJsonObject
                ?: throw IllegalArgumentException("JSONL line ${lineIdx + 1} must be a JSON object.")
            results.add(evaluateCaseToJson(engine, obj))
        }
        return results.joinToString("\n") + "\n"
    }

    private fun evaluateCaseToJson(engine: HybridRouterEngine, obj: StrictJsonObject): String {
        val useUtilityRouter = optionalBoolean(obj["use_utility_router"], "use_utility_router") ?: false
        if (useUtilityRouter) {
            return evaluateUtilityCase(engine, obj).toJson()
        }
        return evaluateCase(engine, obj).toJson()
    }

    private fun evaluateUtilityCase(engine: HybridRouterEngine, obj: StrictJsonObject): UtilityRouteDecision {
        val queryVal = obj["query"] ?: obj["prompt"]
            ?: throw IllegalArgumentException("Request object must include 'query' or 'prompt' string.")
        val query = (queryVal as? StrictJsonString)?.value
            ?: throw IllegalArgumentException("'query'/'prompt' must be a string.")
        val privacyMode = optionalString(obj["privacy_mode"], "privacy_mode")
            ?.let { PrivacyMode.fromWireValue(it) }
        val deviceContext = optionalObject(obj["device_context"], "device_context")
            ?.let { parseDeviceContext(it) }
        val enableCascade = optionalBoolean(obj["enable_cascade"], "enable_cascade")
        val requestId = optionalString(obj["request_id"], "request_id")
        val topK = optionalInt(obj["top_k"], "top_k") ?: 8
        val preset = optionalString(obj["preset"], "preset")?.let { UtilityPreset.fromWireValue(it) }
        val lambdaCost = optionalDouble(obj["lambda_cost"], "lambda_cost")
        val lambdaLatency = optionalDouble(obj["lambda_latency"], "lambda_latency")
        val lambdaDevice = optionalDouble(obj["lambda_device"], "lambda_device")
        val gammaCascade = optionalDouble(obj["gamma_cascade"], "gamma_cascade")
        val earlyAbortEnabled = optionalBoolean(obj["early_abort_enabled"], "early_abort_enabled") ?: true
        return engine.routeWithUtility(
            query = query,
            privacyMode = privacyMode,
            deviceContext = deviceContext,
            enableCascade = enableCascade,
            requestId = requestId,
            topK = topK,
            preset = preset,
            lambdaCost = lambdaCost,
            lambdaLatency = lambdaLatency,
            lambdaDevice = lambdaDevice,
            gammaCascade = gammaCascade,
            earlyAbortEnabled = earlyAbortEnabled,
        )
    }

    private fun evaluateCase(engine: HybridRouterEngine, obj: StrictJsonObject): RouteDecision {
        val queryVal = obj["query"] ?: obj["prompt"]
            ?: throw IllegalArgumentException("Request object must include 'query' or 'prompt' string.")
        val query = (queryVal as? StrictJsonString)?.value
            ?: throw IllegalArgumentException("'query'/'prompt' must be a string.")

        val privacyMode = optionalString(obj["privacy_mode"], "privacy_mode")
            ?.let { PrivacyMode.fromWireValue(it) }
        val deviceContext = optionalObject(obj["device_context"], "device_context")
            ?.let { parseDeviceContext(it) }
        val enableCascade = optionalBoolean(obj["enable_cascade"], "enable_cascade")
        val requestId = optionalString(obj["request_id"], "request_id")
        val topK = optionalInt(obj["top_k"], "top_k") ?: 8
        val tauLowOverride = optionalDouble(obj["tau_low_override"], "tau_low_override")
        val tauHighOverride = optionalDouble(obj["tau_high_override"], "tau_high_override")
        val binaryTauOverride = optionalDouble(obj["binary_tau_override"], "binary_tau_override")

        val decision = engine.route(
            query = query,
            privacyMode = privacyMode,
            deviceContext = deviceContext,
            enableCascade = enableCascade,
            requestId = requestId,
            topK = topK,
            tauLowOverride = tauLowOverride,
            tauHighOverride = tauHighOverride,
            binaryTauOverride = binaryTauOverride,
        )

        val primaryLocalResponse = optionalString(obj["local_response"], "local_response")
        val fallbackLocalOutput = optionalString(obj["local_output"], "local_output")
        val localResponse = primaryLocalResponse ?: fallbackLocalOutput

        // Validate hop_count and mean_token_logprob unconditionally, even when local_response is omitted
        val hopCount = optionalInt(obj["hop_count"], "hop_count")
        if (hopCount != null && hopCount < 0) {
            throw IllegalArgumentException("'hop_count' must be >= 0, got $hopCount.")
        }
        val meanTokenLogprob = optionalDouble(obj["mean_token_logprob"], "mean_token_logprob")

        if (localResponse != null) {
            val cascade = engine.evaluateCascade(
                prompt = query,
                localResponse = localResponse,
                routeDecision = decision,
                hopCount = hopCount ?: 0,
                meanTokenLogprob = meanTokenLogprob,
            )
            return decision.withCascadeResult(cascade)
        }
        return decision
    }

    internal fun parseDeviceContext(obj: StrictJsonObject): DeviceContext {
        val defaults = DeviceContext.defaultHealthy()
        val platform = optionalString(obj["platform"], "device_context.platform") ?: defaults.platform
        val osApiLevel = if (obj.containsKey("os_api_level")) {
            optionalInt(obj["os_api_level"], "device_context.os_api_level")
        } else {
            defaults.osApiLevel
        }
        val deviceModel = optionalString(obj["device_model"], "device_context.device_model") ?: defaults.deviceModel

        val battery = optionalObject(obj["battery"], "device_context.battery")?.let { b ->
            val bd = defaults.battery
            BatteryContext(
                levelPct = optionalInt(b["level_pct"], "battery.level_pct") ?: bd.levelPct,
                isCharging = optionalBoolean(b["is_charging"], "battery.is_charging") ?: bd.isCharging,
                temperatureC = if (b.containsKey("temperature_c")) {
                    optionalDouble(b["temperature_c"], "battery.temperature_c")
                } else {
                    bd.temperatureC
                },
                powerSaveMode = optionalBoolean(b["power_save_mode"], "battery.power_save_mode") ?: bd.powerSaveMode,
            )
        } ?: defaults.battery

        val thermal = optionalObject(obj["thermal"], "device_context.thermal")?.let { th ->
            val td = defaults.thermal
            ThermalContext(
                status = optionalString(th["status"], "thermal.status")
                    ?.let { ThermalStatus.fromWireValue(it) } ?: td.status,
                headroom = if (th.containsKey("headroom")) {
                    optionalDouble(th["headroom"], "thermal.headroom")
                } else {
                    td.headroom
                },
                effectiveStatus = if (th.containsKey("effective_status")) {
                    optionalString(th["effective_status"], "thermal.effective_status")
                        ?.let { ThermalStatus.fromWireValue(it) }
                } else {
                    td.effectiveStatus
                },
            )
        } ?: defaults.thermal

        val memory = optionalObject(obj["memory"], "device_context.memory")?.let { m ->
            val md = defaults.memory
            MemoryContext(
                availMemMb = optionalInt(m["avail_mem_mb"], "memory.avail_mem_mb") ?: md.availMemMb,
                totalMemMb = optionalInt(m["total_mem_mb"], "memory.total_mem_mb") ?: md.totalMemMb,
                lowMemory = optionalBoolean(m["low_memory"], "memory.low_memory") ?: md.lowMemory,
                processPssMb = if (m.containsKey("process_pss_mb")) {
                    optionalInt(m["process_pss_mb"], "memory.process_pss_mb")
                } else {
                    md.processPssMb
                },
            )
        } ?: defaults.memory

        val network = optionalObject(obj["network"], "device_context.network")?.let { net ->
            val nd = defaults.network
            NetworkContext(
                isConnected = optionalBoolean(net["is_connected"], "network.is_connected") ?: nd.isConnected,
                isValidated = optionalBoolean(net["is_validated"], "network.is_validated") ?: nd.isValidated,
                isMetered = optionalBoolean(net["is_metered"], "network.is_metered") ?: nd.isMetered,
                transport = optionalString(net["transport"], "network.transport")
                    ?.let { NetworkTransport.fromWireValue(it) } ?: nd.transport,
                downstreamKbps = if (net.containsKey("downstream_kbps")) {
                    optionalInt(net["downstream_kbps"], "network.downstream_kbps")
                } else {
                    nd.downstreamKbps
                },
            )
        } ?: defaults.network

        val localEngine = optionalObject(obj["local_engine"], "device_context.local_engine")?.let { le ->
            val ld = defaults.localEngine
            LocalEngineContext(
                runtime = optionalString(le["runtime"], "local_engine.runtime") ?: ld.runtime,
                modelId = if (le.containsKey("model_id")) {
                    optionalString(le["model_id"], "local_engine.model_id")
                } else {
                    ld.modelId
                },
                backend = optionalString(le["backend"], "local_engine.backend") ?: ld.backend,
                isLoaded = optionalBoolean(le["is_loaded"], "local_engine.is_loaded") ?: ld.isLoaded,
            )
        } ?: defaults.localEngine

        return DeviceContext(
            platform = platform,
            osApiLevel = osApiLevel,
            deviceModel = deviceModel,
            battery = battery,
            thermal = thermal,
            memory = memory,
            network = network,
            localEngine = localEngine,
        )
    }

    private fun optionalString(value: StrictJsonValue?, name: String): String? = when (value) {
        null, StrictJsonNull -> null
        is StrictJsonString -> value.value
        else -> throw IllegalArgumentException("Expected string or null for '$name'.")
    }

    private fun optionalBoolean(value: StrictJsonValue?, name: String): Boolean? = when (value) {
        null, StrictJsonNull -> null
        is StrictJsonBoolean -> value.value
        else -> throw IllegalArgumentException("Expected boolean or null for '$name'.")
    }

    private fun optionalInt(value: StrictJsonValue?, name: String): Int? = when (value) {
        null, StrictJsonNull -> null
        is StrictJsonNumber -> value.toExactIntOrNull()
            ?: throw IllegalArgumentException("Expected integer for '$name', got '${value.raw}'.")
        else -> throw IllegalArgumentException("Expected integer or null for '$name'.")
    }

    private fun optionalDouble(value: StrictJsonValue?, name: String): Double? = when (value) {
        null, StrictJsonNull -> null
        is StrictJsonNumber -> {
            val d = value.doubleValue
            if (!d.isFinite()) {
                throw IllegalArgumentException("Expected finite number for '$name', got '${value.raw}'.")
            }
            d
        }
        else -> throw IllegalArgumentException("Expected number or null for '$name'.")
    }

    private fun optionalObject(value: StrictJsonValue?, name: String): StrictJsonObject? = when (value) {
        null, StrictJsonNull -> null
        is StrictJsonObject -> value
        else -> throw IllegalArgumentException("Expected object or null for '$name'.")
    }
}
