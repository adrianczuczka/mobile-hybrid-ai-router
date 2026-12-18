package com.hybridai.router.ondevice

import android.app.ActivityManager
import android.content.Context
import android.os.StatFs
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.MapSerializer
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.Json
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

class InsufficientStorageException(message: String) : IOException(message)

class InsufficientMemoryException(message: String) : IllegalStateException(message)

class ModelChecksumMismatchException(message: String) : IOException(message)

class InvalidModelFileException(message: String) : IllegalArgumentException(message)

data class DownloadProgress(
    val modelId: String,
    val bytesDownloaded: Long,
    val totalBytes: Long,
    val resumedFromBytes: Long,
) {
    val progressFraction: Float
        get() = if (totalBytes > 0L) {
            (bytesDownloaded.toDouble() / totalBytes.toDouble()).toFloat().coerceIn(0f, 1f)
        } else {
            0f
        }
}

data class ModelPreflightResult(
    val hasEnoughDisk: Boolean,
    val hasEnoughRam: Boolean,
    val availableDiskBytes: Long,
    val requiredDiskBytes: Long,
    val availableRamMb: Int,
    val requiredRamMb: Int,
) {
    val canDownload: Boolean get() = hasEnoughDisk
    val canLoad: Boolean get() = hasEnoughRam
}

@Serializable
data class InstalledModel(
    val modelId: String,
    val filePath: String,
    val sizeBytes: Long,
    val isSideloaded: Boolean,
    val sha256: String? = null,
)

/**
 * Manages external `.litertlm` model weights inside `context.filesDir/models/` (never APK `assets/`)
 * and warm LiteRT-LM compilation cache inside `context.cacheDir/litert_cache`.
 *
 * Enforces disk & RAM preflight, HTTP `Range: bytes=` resumable downloads with strict RFC 9110
 * `Content-Range` validation, streaming 64 KiB SHA-256 verification, atomic `renameTo` promotion,
 * per-model concurrency locking, synchronized sideload registration, and path-traversal protection.
 */
class ModelManager(
    val modelsDir: File,
    val warmCacheDir: File,
    private val httpClient: OkHttpClient = defaultHttpClient(),
    private val availableDiskBytesProvider: (File) -> Long = { dir -> queryAvailableDiskBytes(dir) },
    private val availableRamMbProvider: () -> Int = { Int.MAX_VALUE },
    private val diskSafetyBufferBytes: Long = DEFAULT_DISK_SAFETY_BUFFER_BYTES,
    private val catalog: List<ModelSpec> = ModelCatalog.ALL,
) {

    constructor(
        context: Context,
        httpClient: OkHttpClient = defaultHttpClient(),
        diskSafetyBufferBytes: Long = DEFAULT_DISK_SAFETY_BUFFER_BYTES,
        catalog: List<ModelSpec> = ModelCatalog.ALL,
    ) : this(
        modelsDir = File(context.filesDir, "models"),
        warmCacheDir = File(context.cacheDir, "litert_cache"),
        httpClient = httpClient,
        availableDiskBytesProvider = { dir -> queryAvailableDiskBytes(dir) },
        availableRamMbProvider = { queryAvailableRamMb(context) },
        diskSafetyBufferBytes = diskSafetyBufferBytes,
        catalog = catalog,
    )

    private val json = Json {
        encodeDefaults = true
        ignoreUnknownKeys = true
    }

    private val registrySerializer = MapSerializer(String.serializer(), InstalledModel.serializer())
    private val registryLock = ReentrantLock()
    private val modelLocks = ConcurrentHashMap<String, Mutex>()

    init {
        if (!modelsDir.exists()) modelsDir.mkdirs()
        if (!warmCacheDir.exists()) warmCacheDir.mkdirs()
    }

    private class OversizedDownloadException(message: String) : IOException(message)

    private fun modelMutex(lockKey: String): Mutex =
        modelLocks.computeIfAbsent(lockKey) { Mutex() }

    private fun computeRequiredDiskBytes(expectedSizeBytes: Long, existingBytes: Long): Long {
        val safeExpected = expectedSizeBytes.coerceAtLeast(0L)
        val safeExisting = existingBytes.coerceAtLeast(0L)
        val remaining = (safeExpected - safeExisting).coerceAtLeast(0L)
        return saturatingAdd(remaining, diskSafetyBufferBytes)
    }

    fun resolveSafeModelFile(fileName: String): File {
        if (fileName.isBlank() ||
            fileName.contains('/') ||
            fileName.contains('\\') ||
            fileName.contains("..") ||
            fileName.contains('\u0000') ||
            fileName == "."
        ) {
            throw InvalidModelFileException("Invalid model filename (path traversal rejected): '$fileName'")
        }
        if (!modelsDir.exists()) modelsDir.mkdirs()
        val resolved = File(modelsDir, fileName)
        if (resolved.canonicalFile.parentFile != modelsDir.canonicalFile) {
            throw InvalidModelFileException("Resolved model file escaped modelsDir: '${resolved.path}'")
        }
        return resolved
    }

    fun checkPreflight(spec: ModelSpec): ModelPreflightResult {
        if (!modelsDir.exists()) modelsDir.mkdirs()
        val targetFile = resolveSafeModelFile(spec.fileName)
        val partFile = resolveSafeModelFile("${spec.fileName}.part")
        val existingBytes = when {
            targetFile.isFile -> targetFile.length()
            partFile.isFile -> partFile.length()
            else -> 0L
        }
        val requiredDisk = computeRequiredDiskBytes(spec.expectedSizeBytes, existingBytes)
        val availDisk = availableDiskBytesProvider(modelsDir).coerceAtLeast(0L)
        val availRam = availableRamMbProvider().coerceAtLeast(0)
        return ModelPreflightResult(
            hasEnoughDisk = availDisk >= requiredDisk,
            hasEnoughRam = availRam >= spec.minFreeRamMb,
            availableDiskBytes = availDisk,
            requiredDiskBytes = requiredDisk,
            availableRamMb = availRam,
            requiredRamMb = spec.minFreeRamMb,
        )
    }

    suspend fun downloadModel(
        spec: ModelSpec,
        authToken: String? = null,
        expectedSha256Override: String? = null,
        onProgress: ((DownloadProgress) -> Unit)? = null,
    ): Result<InstalledModel> = withContext(Dispatchers.IO) {
        val targetFile: File
        val partFile: File
        try {
            targetFile = resolveSafeModelFile(spec.fileName)
            partFile = resolveSafeModelFile("${spec.fileName}.part")
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            return@withContext Result.failure(t)
        }

        val expectedSha = (expectedSha256Override ?: spec.sha256)?.lowercase(Locale.ROOT)
        modelMutex(targetFile.name).withLock {
            try {
                // Fast-path inside per-model lock: already installed, non-empty, right size, and verified
                if (targetFile.isFile && targetFile.length() > 0L) {
                    val sizeMatches = spec.expectedSizeBytes <= 0L || targetFile.length() == spec.expectedSizeBytes
                    if (sizeMatches) {
                        val actualSha = computeSha256Streaming(targetFile)
                        if (expectedSha == null || actualSha == expectedSha) {
                            return@withLock Result.success(
                                InstalledModel(
                                    modelId = spec.id,
                                    filePath = targetFile.absolutePath,
                                    sizeBytes = targetFile.length(),
                                    isSideloaded = false,
                                    sha256 = actualSha,
                                ),
                            )
                        }
                    }
                    targetFile.delete()
                }

                // Disk space preflight BEFORE any network call
                val existingPartBytes = if (partFile.isFile) partFile.length() else 0L
                val requiredDiskBytes = computeRequiredDiskBytes(spec.expectedSizeBytes, existingPartBytes)
                val availDiskBytes = availableDiskBytesProvider(modelsDir).coerceAtLeast(0L)
                if (availDiskBytes < requiredDiskBytes) {
                    throw InsufficientStorageException(
                        "Insufficient disk space for ${spec.id}: available=$availDiskBytes bytes, " +
                            "required=$requiredDiskBytes bytes.",
                    )
                }

                downloadIntoPartFile(
                    spec = spec,
                    partFile = partFile,
                    authToken = authToken,
                    onProgress = onProgress,
                )

                currentCoroutineContext().ensureActive()

                // Reject empty or incomplete/oversized files BEFORE SHA-256 verification and promotion
                val downloadedLen = if (partFile.isFile) partFile.length() else 0L
                if (downloadedLen <= 0L) {
                    partFile.delete()
                    throw IOException("Downloaded model file for ${spec.id} is empty (0 bytes).")
                }
                if (spec.expectedSizeBytes > 0L && downloadedLen != spec.expectedSizeBytes) {
                    if (downloadedLen > spec.expectedSizeBytes) {
                        partFile.delete()
                    }
                    throw IOException(
                        "Downloaded size mismatch for ${spec.id}: expected=${spec.expectedSizeBytes} bytes, " +
                            "actual=$downloadedLen bytes.",
                    )
                }

                // Streaming SHA-256 verification (constant ~64 KiB RAM)
                val actualSha = computeSha256Streaming(partFile)
                if (expectedSha != null && actualSha != expectedSha) {
                    partFile.delete()
                    throw ModelChecksumMismatchException(
                        "SHA-256 mismatch for ${spec.id}: expected=$expectedSha actual=$actualSha",
                    )
                }

                currentCoroutineContext().ensureActive()

                // Atomic rename promotion
                atomicPromote(partFile, targetFile)

                Result.success(
                    InstalledModel(
                        modelId = spec.id,
                        filePath = targetFile.absolutePath,
                        sizeBytes = targetFile.length(),
                        isSideloaded = false,
                        sha256 = actualSha,
                    ),
                )
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                Result.failure(t)
            }
        }
    }

    private suspend fun downloadIntoPartFile(
        spec: ModelSpec,
        partFile: File,
        authToken: String?,
        onProgress: ((DownloadProgress) -> Unit)?,
    ) {
        var allow416Retry = true
        while (true) {
            currentCoroutineContext().ensureActive()
            val existingBytes = if (partFile.isFile) partFile.length() else 0L
            val reqBuilder = Request.Builder().url(spec.downloadUrl)
            if (existingBytes > 0L) {
                reqBuilder.header("Range", "bytes=$existingBytes-")
            }
            if (!authToken.isNullOrBlank()) {
                reqBuilder.header("Authorization", "Bearer $authToken")
            }

            val call = httpClient.newCall(reqBuilder.build())
            val shouldRetry416 = coroutineScope {
                val callFinished = AtomicBoolean(false)
                val cancelWatcher = launch(start = CoroutineStart.UNDISPATCHED) {
                    try {
                        awaitCancellation()
                    } finally {
                        if (!callFinished.get()) {
                            call.cancel()
                        }
                    }
                }
                try {
                    call.execute().use { response ->
                        handleDownloadResponse(
                            response = response,
                            spec = spec,
                            partFile = partFile,
                            existingBytes = existingBytes,
                            allow416Retry = allow416Retry,
                            onProgress = onProgress,
                        )
                    }
                } catch (ioe: IOException) {
                    // If OkHttp aborted due to coroutine cancellation, rethrow CancellationException
                    // cleanly while preserving .part for subsequent 206 resume.
                    currentCoroutineContext().ensureActive()
                    throw ioe
                } finally {
                    callFinished.set(true)
                    cancelWatcher.cancel()
                }
            }
            if (!shouldRetry416) {
                return
            }
            allow416Retry = false
        }
    }

    private suspend fun handleDownloadResponse(
        response: Response,
        spec: ModelSpec,
        partFile: File,
        existingBytes: Long,
        allow416Retry: Boolean,
        onProgress: ((DownloadProgress) -> Unit)?,
    ): Boolean {
        return when (val code = response.code) {
            206 -> {
                val contentRangeHeader = response.header("Content-Range")
                val parsedRange = parseContentRange(contentRangeHeader)
                    ?: throw IOException(
                        "HTTP 206 missing or malformed Content-Range header: '$contentRangeHeader'",
                    )
                // Reject wildcard '*' total BEFORE streaming so partial slices can never be promoted
                // and existing valid .part progress is never corrupted.
                val rangeTotal = parsedRange.total
                    ?: throw IOException(
                        "HTTP 206 Content-Range with unknown total ('*') is not supported: '$contentRangeHeader'",
                    )
                if (parsedRange.start != existingBytes) {
                    throw IOException(
                        "Unexpected Content-Range '$contentRangeHeader' for resume offset $existingBytes",
                    )
                }
                if (spec.expectedSizeBytes > 0L) {
                    if (rangeTotal != spec.expectedSizeBytes) {
                        throw IOException(
                            "Content-Range total $rangeTotal disagrees with expected size " +
                                "${spec.expectedSizeBytes} for ${spec.id}",
                        )
                    }
                    if (parsedRange.end >= spec.expectedSizeBytes) {
                        throw IOException(
                            "Content-Range end ${parsedRange.end} exceeds expected size " +
                                "${spec.expectedSizeBytes} for ${spec.id}",
                        )
                    }
                }
                val body = response.body ?: throw IOException("Empty HTTP 206 body for ${spec.id}")
                // parseContentRange enforces 0 <= start <= end < rangeTotal <= Long.MAX_VALUE,
                // so neither (end - start) + 1L nor end + 1L can overflow.
                val expectedSliceBytes = (parsedRange.end - parsedRange.start) + 1L
                val bodyContentLength = body.contentLength()
                if (bodyContentLength >= 0L && bodyContentLength != expectedSliceBytes) {
                    throw IOException(
                        "HTTP 206 Content-Length $bodyContentLength disagrees with Content-Range " +
                            "slice length $expectedSliceBytes for ${spec.id}",
                    )
                }
                if (spec.expectedSizeBytes <= 0L) {
                    val requiredDisk = computeRequiredDiskBytes(rangeTotal, existingBytes)
                    val availDisk = availableDiskBytesProvider(modelsDir).coerceAtLeast(0L)
                    if (availDisk < requiredDisk) {
                        throw InsufficientStorageException(
                            "Insufficient disk space for ${spec.id}: available=$availDisk bytes, " +
                                "required=$requiredDisk bytes.",
                        )
                    }
                }
                streamToFile(
                    body = body.byteStream(),
                    partFile = partFile,
                    append = existingBytes > 0L,
                    startOffset = existingBytes,
                    totalBytes = rangeTotal,
                    maxBytesToWrite = expectedSliceBytes,
                    modelId = spec.id,
                    onProgress = onProgress,
                )
                val expectedAfterSlice = parsedRange.end + 1L
                val actualLen = if (partFile.isFile) partFile.length() else 0L
                if (actualLen != expectedAfterSlice) {
                    throw IOException(
                        "HTTP 206 stream length mismatch for ${spec.id}: expected $expectedAfterSlice bytes, " +
                            "got $actualLen",
                    )
                }
                if (actualLen != rangeTotal) {
                    // Keep .part intact so caller can resume the remaining bytes
                    throw IOException(
                        "Incomplete HTTP 206 slice for ${spec.id}: have $actualLen of $rangeTotal bytes",
                    )
                }
                false
            }
            200 -> {
                val body = response.body ?: throw IOException("Empty HTTP 200 body for ${spec.id}")
                val bodyContentLength = body.contentLength()
                if (bodyContentLength == 0L) {
                    throw IOException("Empty HTTP 200 body (Content-Length: 0) for ${spec.id}")
                }
                if (spec.expectedSizeBytes > 0L && bodyContentLength > 0L && bodyContentLength != spec.expectedSizeBytes) {
                    throw IOException(
                        "HTTP 200 Content-Length $bodyContentLength disagrees with expected size " +
                            "${spec.expectedSizeBytes} for ${spec.id}",
                    )
                }
                if (spec.expectedSizeBytes <= 0L && bodyContentLength > 0L) {
                    val requiredDisk = computeRequiredDiskBytes(bodyContentLength, existingBytes = 0L)
                    val availDisk = availableDiskBytesProvider(modelsDir).coerceAtLeast(0L)
                    if (availDisk < requiredDisk) {
                        throw InsufficientStorageException(
                            "Insufficient disk space for ${spec.id}: available=$availDisk bytes, " +
                                "required=$requiredDisk bytes.",
                        )
                    }
                }
                val totalBytes = bodyContentLength.takeIf { it > 0L } ?: spec.expectedSizeBytes
                val maxBytesToWrite = when {
                    spec.expectedSizeBytes > 0L -> spec.expectedSizeBytes
                    bodyContentLength > 0L -> bodyContentLength
                    else -> null
                }
                try {
                    streamToFile(
                        body = body.byteStream(),
                        partFile = partFile,
                        append = false,
                        startOffset = 0L,
                        totalBytes = totalBytes,
                        maxBytesToWrite = maxBytesToWrite,
                        modelId = spec.id,
                        onProgress = onProgress,
                    )
                } catch (ove: OversizedDownloadException) {
                    partFile.delete()
                    throw ove
                }
                false
            }
            416 -> {
                if (spec.expectedSizeBytes > 0L && existingBytes == spec.expectedSizeBytes) {
                    // Already have exact expected size; proceed directly to SHA-256 verification
                    false
                } else {
                    partFile.delete()
                    if (allow416Retry && existingBytes > 0L) {
                        true
                    } else {
                        throw IOException("HTTP 416 persisted after deleting stale .part file for ${spec.id}")
                    }
                }
            }
            404, 410 -> {
                partFile.delete()
                throw IOException("Model not found (HTTP $code) at ${spec.downloadUrl}")
            }
            else -> {
                // Preserve .part on transient 5xx / 429 / network errors for future resume
                throw IOException("Model download failed with HTTP $code for ${spec.id}")
            }
        }
    }

    private suspend fun streamToFile(
        body: java.io.InputStream,
        partFile: File,
        append: Boolean,
        startOffset: Long,
        totalBytes: Long,
        maxBytesToWrite: Long? = null,
        modelId: String,
        onProgress: ((DownloadProgress) -> Unit)?,
    ) {
        var bytesWritten = 0L
        val buffer = ByteArray(STREAM_BUFFER_BYTES)
        FileOutputStream(partFile, append).use { fos ->
            body.use { input ->
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val read = input.read(buffer)
                    if (read == -1) break
                    val readLong = read.toLong()
                    if (maxBytesToWrite != null && readLong > maxBytesToWrite - bytesWritten) {
                        if (append) {
                            runCatching { fos.channel.truncate(startOffset) }
                        }
                        throw OversizedDownloadException(
                            "Download stream for $modelId exceeded expected limit of $maxBytesToWrite bytes",
                        )
                    }
                    fos.write(buffer, 0, read)
                    bytesWritten = saturatingAdd(bytesWritten, readLong)
                    val downloaded = saturatingAdd(startOffset, bytesWritten)
                    onProgress?.invoke(
                        DownloadProgress(
                            modelId = modelId,
                            bytesDownloaded = downloaded,
                            totalBytes = totalBytes,
                            resumedFromBytes = startOffset,
                        ),
                    )
                }
            }
            fos.flush()
            runCatching { fos.fd.sync() }
        }
    }

    fun registerSideloadedModel(
        modelId: String,
        file: File,
        expectedSha256: String? = null,
    ): Result<InstalledModel> = runCatching {
        if (modelId.isBlank()) {
            throw InvalidModelFileException("modelId must be non-blank.")
        }
        if (!file.isFile || !file.canRead()) {
            throw InvalidModelFileException("Sideloaded model file does not exist or is unreadable: ${file.path}")
        }
        val supportedExt = file.name.endsWith(".litertlm", ignoreCase = true) ||
            file.name.endsWith(".gguf", ignoreCase = true)
        if (!supportedExt) {
            throw InvalidModelFileException("Sideloaded model must have .litertlm or .gguf extension: ${file.name}")
        }
        if (file.length() <= 0L) {
            throw InvalidModelFileException("Sideloaded model file is empty: ${file.path}")
        }
        val actualSha = computeSha256Streaming(file)
        val cleanExpected = expectedSha256?.lowercase(Locale.ROOT)
        if (cleanExpected != null && actualSha != cleanExpected) {
            throw ModelChecksumMismatchException(
                "Sideloaded SHA-256 mismatch for $modelId: expected=$cleanExpected actual=$actualSha",
            )
        }
        val installed = InstalledModel(
            modelId = modelId,
            filePath = file.canonicalPath,
            sizeBytes = file.length(),
            isSideloaded = true,
            sha256 = actualSha,
        )
        registryLock.withLock {
            val registry = loadSideloadRegistry().toMutableMap()
            registry[modelId] = installed
            saveSideloadRegistry(registry)
        }
        installed
    }

    fun listInstalledModels(): List<InstalledModel> {
        val result = LinkedHashMap<String, InstalledModel>()
        for (spec in catalog) {
            val file = runCatching { resolveSafeModelFile(spec.fileName) }.getOrNull()
            if (file != null && file.isFile && file.length() > 0L) {
                result[spec.id] = InstalledModel(
                    modelId = spec.id,
                    filePath = file.absolutePath,
                    sizeBytes = file.length(),
                    isSideloaded = false,
                    sha256 = spec.sha256,
                )
            }
        }
        val sideloadEntries = registryLock.withLock { loadSideloadRegistry() }
        for ((id, entry) in sideloadEntries) {
            val f = File(entry.filePath)
            if (f.isFile && f.length() > 0L) {
                result[id] = entry.copy(sizeBytes = f.length())
            }
        }
        return result.values.toList()
    }

    fun findInstalledModel(modelId: String): InstalledModel? =
        listInstalledModels().firstOrNull { it.modelId == modelId }

    fun buildModelConfig(
        modelId: String,
        preferredBackend: LlmBackend = LlmBackend.GPU,
        maxNumTokens: Int? = null,
        fallbackToCpu: Boolean = true,
    ): Result<LocalModelConfig> = runCatching {
        val installed = findInstalledModel(modelId)
            ?: throw InvalidModelFileException("Model '$modelId' is not installed or sideloaded.")
        val spec = catalog.firstOrNull { it.id == modelId }
        val minRamMb = spec?.minFreeRamMb ?: DEFAULT_MIN_RAM_MB
        val availRamMb = availableRamMbProvider().coerceAtLeast(0)
        if (availRamMb < minRamMb) {
            throw InsufficientMemoryException(
                "Insufficient RAM to load '$modelId': available=${availRamMb}MB, required=${minRamMb}MB.",
            )
        }
        if (!warmCacheDir.exists()) warmCacheDir.mkdirs()
        LocalModelConfig(
            modelId = modelId,
            modelPath = installed.filePath,
            preferredBackend = preferredBackend,
            fallbackToCpu = fallbackToCpu,
            cacheDir = warmCacheDir.absolutePath,
            maxNumTokens = maxNumTokens ?: spec?.recommendedMaxTokens ?: 2048,
        )
    }

    fun deleteModel(modelId: String): Boolean {
        var deleted = false
        val spec = catalog.firstOrNull { it.id == modelId }
        if (spec != null) {
            val file = runCatching { resolveSafeModelFile(spec.fileName) }.getOrNull()
            val part = runCatching { resolveSafeModelFile("${spec.fileName}.part") }.getOrNull()
            if (file != null) {
                val mutex = modelMutex(file.name)
                val doDelete = {
                    if (file.exists()) deleted = file.delete() || deleted
                    if (part != null && part.exists()) deleted = part.delete() || deleted
                }
                if (mutex.tryLock()) {
                    try {
                        doDelete()
                    } finally {
                        mutex.unlock()
                    }
                } else {
                    runBlocking {
                        mutex.withLock { doDelete() }
                    }
                }
            }
        }
        registryLock.withLock {
            val registry = loadSideloadRegistry().toMutableMap()
            if (registry.remove(modelId) != null) {
                saveSideloadRegistry(registry)
                deleted = true
            }
        }
        return deleted
    }

    fun clearWarmCache(): Boolean {
        if (!warmCacheDir.exists()) return true
        val ok = warmCacheDir.deleteRecursively()
        warmCacheDir.mkdirs()
        return ok
    }

    private fun sideloadRegistryFile(): File = File(modelsDir, SIDELOAD_REGISTRY_FILENAME)

    private fun loadSideloadRegistry(): Map<String, InstalledModel> {
        val file = sideloadRegistryFile()
        if (!file.isFile) return emptyMap()
        return runCatching {
            json.decodeFromString(registrySerializer, file.readText(Charsets.UTF_8))
        }.getOrDefault(emptyMap())
    }

    private fun saveSideloadRegistry(registry: Map<String, InstalledModel>) {
        if (!modelsDir.exists()) modelsDir.mkdirs()
        val target = sideloadRegistryFile()
        val tmp = File(modelsDir, ".$SIDELOAD_REGISTRY_FILENAME.${System.nanoTime()}.tmp")
        try {
            val encoded = json.encodeToString(registrySerializer, registry)
            FileOutputStream(tmp, false).use { fos ->
                fos.write(encoded.toByteArray(Charsets.UTF_8))
                fos.flush()
                runCatching { fos.fd.sync() }
            }
            atomicPromote(tmp, target)
        } catch (t: Throwable) {
            tmp.delete()
            throw t
        }
    }

    private fun atomicPromote(tmpFile: File, targetFile: File) {
        if (!tmpFile.renameTo(targetFile)) {
            if (targetFile.exists() && !targetFile.delete()) {
                throw IOException("Failed to remove existing file before promotion: ${targetFile.path}")
            }
            if (!tmpFile.renameTo(targetFile)) {
                throw IOException("Failed to rename ${tmpFile.path} -> ${targetFile.path}")
            }
        }
    }

    internal data class ParsedContentRange(
        val start: Long,
        val end: Long,
        val total: Long?,
    )

    companion object {
        const val DEFAULT_DISK_SAFETY_BUFFER_BYTES: Long = 64L * 1024L * 1024L
        const val DEFAULT_MIN_RAM_MB: Int = 1536
        private const val STREAM_BUFFER_BYTES: Int = 64 * 1024
        private const val SIDELOAD_REGISTRY_FILENAME: String = "sideload_registry.json"
        private val CONTENT_RANGE_REGEX: Regex = Regex("^bytes (\\d+)-(\\d+)/(\\d+|\\*)$")

        fun defaultHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(30, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
            .build()

        fun queryAvailableDiskBytes(dir: File): Long {
            if (!dir.exists()) dir.mkdirs()
            return runCatching {
                StatFs(dir.absolutePath).availableBytes
            }.getOrElse {
                dir.usableSpace
            }
        }

        fun queryAvailableRamMb(context: Context): Int {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return 0
            val info = ActivityManager.MemoryInfo()
            return runCatching {
                am.getMemoryInfo(info)
                (info.availMem / 1_048_576L).coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
            }.getOrDefault(0)
        }

        fun computeSha256Streaming(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            val buffer = ByteArray(STREAM_BUFFER_BYTES)
            FileInputStream(file).use { fis ->
                while (true) {
                    val read = fis.read(buffer)
                    if (read == -1) break
                    digest.update(buffer, 0, read)
                }
            }
            val bytes = digest.digest()
            val digits = "0123456789abcdef"
            val chars = CharArray(bytes.size * 2)
            for (i in bytes.indices) {
                val b = bytes[i].toInt() and 0xFF
                chars[i * 2] = digits[b ushr 4]
                chars[i * 2 + 1] = digits[b and 0x0F]
            }
            return String(chars)
        }

        internal fun saturatingAdd(a: Long, b: Long): Long {
            val safeA = a.coerceAtLeast(0L)
            val safeB = b.coerceAtLeast(0L)
            return if (safeA > Long.MAX_VALUE - safeB) Long.MAX_VALUE else safeA + safeB
        }

        internal fun parseContentRange(header: String?): ParsedContentRange? {
            if (header == null) return null
            val match = CONTENT_RANGE_REGEX.matchEntire(header.trim()) ?: return null
            val start = match.groupValues[1].toLongOrNull() ?: return null
            val end = match.groupValues[2].toLongOrNull() ?: return null
            val totalStr = match.groupValues[3]
            val total = if (totalStr == "*") null else (totalStr.toLongOrNull() ?: return null)
            if (start < 0L || end < start || end == Long.MAX_VALUE) return null
            if (total != null && end >= total) return null
            return ParsedContentRange(start = start, end = end, total = total)
        }

        internal fun parseTotalFromContentRange(header: String?): Long? =
            parseContentRange(header)?.total
    }
}
