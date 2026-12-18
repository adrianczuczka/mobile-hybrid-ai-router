package com.hybridai.router.ondevice

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.SocketPolicy
import okio.Buffer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.ServerSocket
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class ModelManagerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private lateinit var server: MockWebServer

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
    }

    @After
    fun tearDown() {
        server.shutdown()
    }

    private fun sha256(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        return digest.joinToString("") { "%02x".format(it) }
    }

    private fun makeSpec(
        id: String = "test-model",
        fileName: String = "test-model.litertlm",
        payload: ByteArray,
        shaOverride: String? = sha256(payload),
        minRamMb: Int = 1536,
        requiresAuth: Boolean = false,
    ): ModelSpec = ModelSpec(
        id = id,
        displayName = "Test Model",
        fileName = fileName,
        downloadUrl = server.url("/models/$fileName").toString(),
        expectedSizeBytes = payload.size.toLong(),
        sha256 = shaOverride,
        minFreeRamMb = minRamMb,
        recommendedMaxTokens = 2048,
        requiresAuth = requiresAuth,
        huggingFaceRepo = "test/repo",
        quantization = "INT4",
    )

    @Test
    fun freshHttp200DownloadVerifiesSha256AndAtomicallyRenames() = runBlocking {
        val payload = ByteArray(128 * 1024) { (it * 31 % 251).toByte() }
        val spec = makeSpec(payload = payload)
        server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(payload)))

        val modelsDir = tempFolder.newFolder("models_200")
        val cacheDir = tempFolder.newFolder("cache_200")
        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 1024L,
            catalog = listOf(spec),
        )

        val progressEvents = ArrayList<DownloadProgress>()
        val result = manager.downloadModel(spec, authToken = "hf_test_token") { progressEvents.add(it) }
        assertTrue("Expected success, got ${result.exceptionOrNull()}", result.isSuccess)

        val installed = result.getOrThrow()
        assertEquals(payload.size.toLong(), installed.sizeBytes)
        assertEquals(sha256(payload), installed.sha256)
        assertTrue(File(modelsDir, spec.fileName).isFile)
        assertFalse(File(modelsDir, "${spec.fileName}.part").exists())
        assertTrue(progressEvents.isNotEmpty())
        assertEquals(payload.size.toLong(), progressEvents.last().bytesDownloaded)

        val req = server.takeRequest()
        assertNull(req.getHeader("Range"))
        assertEquals("Bearer hf_test_token", req.getHeader("Authorization"))

        // Warm cache directory wired cleanly into buildModelConfig
        val cfg = manager.buildModelConfig(spec.id).getOrThrow()
        assertEquals(cacheDir.absolutePath, cfg.cacheDir)
        File(cacheDir, "compiled_shader.bin").writeText("cached")
        assertTrue(manager.clearWarmCache())
        assertEquals(0, cacheDir.listFiles()?.size ?: 0)
    }

    @Test
    fun resumesPartialDownloadViaHttpRange206AndHandlesServer200Fallback() = runBlocking {
        val payload = ByteArray(80 * 1024) { (it * 17 % 256).toByte() }
        val split = 30 * 1024
        val firstPart = payload.copyOfRange(0, split)
        val secondPart = payload.copyOfRange(split, payload.size)
        val spec = makeSpec(id = "resume-model", fileName = "resume.litertlm", payload = payload)

        val modelsDir = tempFolder.newFolder("models_206")
        val cacheDir = tempFolder.newFolder("cache_206")
        // Pre-seed .part file
        File(modelsDir, "${spec.fileName}.part").writeBytes(firstPart)

        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes $split-${payload.size - 1}/${payload.size}")
                .setBody(Buffer().write(secondPart)),
        )

        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 1024L,
            catalog = listOf(spec),
        )

        val res = manager.downloadModel(spec)
        assertTrue("Expected 206 resume success: ${res.exceptionOrNull()}", res.isSuccess)
        assertEquals(sha256(payload), res.getOrThrow().sha256)
        assertFalse(File(modelsDir, "${spec.fileName}.part").exists())

        val req = server.takeRequest()
        assertEquals("bytes=$split-", req.getHeader("Range"))

        // Also test server ignoring Range and returning 200 OK (must truncate .part and write from 0)
        assertTrue(manager.deleteModel(spec.id))
        File(modelsDir, "${spec.fileName}.part").writeBytes(ByteArray(1234) { 0x55 })
        server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(payload)))
        val res200 = manager.downloadModel(spec)
        assertTrue(res200.isSuccess)
        assertEquals(payload.size.toLong(), File(modelsDir, spec.fileName).length())
    }

    @Test
    fun handlesHttp416CompletePartAndCorruptStalePartRetry() = runBlocking {
        val payload = "complete-model-bytes-416-test".toByteArray()
        val spec = makeSpec(id = "m416", fileName = "m416.litertlm", payload = payload)
        val modelsDir = tempFolder.newFolder("models_416")
        val cacheDir = tempFolder.newFolder("cache_416")
        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 1024L,
            catalog = listOf(spec),
        )

        // Case 1: .part is already exact full size -> 416 verifies SHA-256 and promotes atomically
        File(modelsDir, "${spec.fileName}.part").writeBytes(payload)
        server.enqueue(MockResponse().setResponseCode(416))
        val okRes = manager.downloadModel(spec)
        assertTrue(okRes.isSuccess)
        assertTrue(File(modelsDir, spec.fileName).isFile)

        // Case 2: oversized stale .part -> 416 deletes .part and retries cleanly from byte 0
        assertTrue(manager.deleteModel(spec.id))
        File(modelsDir, "${spec.fileName}.part").writeBytes(ByteArray(payload.size + 50) { 1 })
        server.enqueue(MockResponse().setResponseCode(416))
        server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(payload)))
        val retryRes = manager.downloadModel(spec)
        assertTrue(retryRes.isSuccess)
        assertEquals(sha256(payload), retryRes.getOrThrow().sha256)
    }

    @Test
    fun rejectsChecksumMismatchInsufficientDiskAndInsufficientRam() = runBlocking {
        val payload = "model-content-bytes".toByteArray()
        val badShaSpec = makeSpec(
            id = "bad-sha",
            fileName = "bad-sha.litertlm",
            payload = payload,
            shaOverride = "0".repeat(64),
        )
        val modelsDir = tempFolder.newFolder("models_err")
        val cacheDir = tempFolder.newFolder("cache_err")

        // 1. Insufficient disk fails BEFORE any HTTP call
        val lowDiskManager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 10L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 1024L,
            catalog = listOf(badShaSpec),
        )
        val diskFail = lowDiskManager.downloadModel(badShaSpec)
        assertTrue(diskFail.exceptionOrNull() is InsufficientStorageException)
        assertEquals(0, server.requestCount)

        // 2. SHA-256 mismatch deletes .part and never creates target file
        server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(payload)))
        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 512 }, // low RAM for load preflight
            diskSafetyBufferBytes = 1024L,
            catalog = listOf(badShaSpec),
        )
        val shaFail = manager.downloadModel(badShaSpec)
        assertTrue(shaFail.exceptionOrNull() is ModelChecksumMismatchException)
        assertFalse(File(modelsDir, "${badShaSpec.fileName}.part").exists())
        assertFalse(File(modelsDir, badShaSpec.fileName).exists())

        // 3. Insufficient RAM blocks preflight.canLoad and buildModelConfig
        val goodSpec = makeSpec(id = "low-ram-model", fileName = "low-ram.litertlm", payload = payload, minRamMb = 1536)
        val preflight = manager.checkPreflight(goodSpec)
        assertTrue(preflight.canDownload)
        assertFalse(preflight.canLoad)

        val sideloadFile = File(tempFolder.root, "low-ram.litertlm").apply { writeBytes(payload) }
        val regManager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 512 },
            catalog = listOf(goodSpec),
        )
        assertTrue(regManager.registerSideloadedModel(goodSpec.id, sideloadFile, sha256(payload)).isSuccess)
        val cfgFail = regManager.buildModelConfig(goodSpec.id)
        assertTrue(cfgFail.exceptionOrNull() is InsufficientMemoryException)
    }

    @Test
    fun sideloadRegistrationPersistsAndRejectsInvalidFilesAndPathTraversal() {
        val modelsDir = tempFolder.newFolder("models_sideload")
        val cacheDir = tempFolder.newFolder("cache_sideload")
        val payload = "sideloaded-litertlm-weights".toByteArray()
        val validFile = File(tempFolder.root, "custom_gemma.litertlm").apply { writeBytes(payload) }
        val validGgufFile = File(tempFolder.root, "offline_first.gguf").apply { writeBytes(payload) }
        val wrongExtFile = File(tempFolder.root, "wrong.bin").apply { writeBytes(payload) }

        val manager = ModelManager(modelsDir = modelsDir, warmCacheDir = cacheDir, availableRamMbProvider = { 4096 })

        // Path traversal rejected
        val traversalErr = runCatching { manager.resolveSafeModelFile("../escape.litertlm") }.exceptionOrNull()
        assertTrue(traversalErr is InvalidModelFileException)

        // Wrong extension rejected; .gguf accepted for llama.cpp JNI
        assertTrue(manager.registerSideloadedModel("wrong", wrongExtFile).exceptionOrNull() is InvalidModelFileException)
        assertTrue(manager.registerSideloadedModel("offline-first-gguf", validGgufFile, sha256(payload)).isSuccess)

        // Wrong SHA rejected
        assertTrue(
            manager.registerSideloadedModel("bad-sha", validFile, "f".repeat(64)).exceptionOrNull()
                is ModelChecksumMismatchException,
        )

        // Valid sideload persists across new ModelManager instance
        val reg = manager.registerSideloadedModel("custom-gemma", validFile, sha256(payload))
        assertTrue(reg.isSuccess)

        val reloaded = ModelManager(modelsDir = modelsDir, warmCacheDir = cacheDir, availableRamMbProvider = { 4096 })
        val found = reloaded.findInstalledModel("custom-gemma")
        assertNotNull(found)
        assertTrue(found!!.isSideloaded)
        assertEquals(sha256(payload), found.sha256)
    }

    @Test
    fun cancellingDownloadMidStreamPropagatesCancellationExceptionAndPreservesPartFor206Resume() = runBlocking {
        val payload = ByteArray(128 * 1024) { (it * 29 % 251).toByte() }
        val spec = makeSpec(id = "cancel-resume", fileName = "cancel-resume.litertlm", payload = payload)
        val modelsDir = tempFolder.newFolder("models_cancel_resume")
        val cacheDir = tempFolder.newFolder("cache_cancel_resume")
        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 1024L,
            catalog = listOf(spec),
        )

        // Throttle first response so we can deterministically cancel mid-stream after partial progress
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setBody(Buffer().write(payload))
                .throttleBody(16L * 1024L, 150L, java.util.concurrent.TimeUnit.MILLISECONDS),
        )

        val gotProgress = java.util.concurrent.CountDownLatch(1)
        var caughtCancellation = false
        var returnedNormally = false
        val job = async(Dispatchers.Default) {
            try {
                manager.downloadModel(spec) { progress ->
                    if (progress.bytesDownloaded > 0L) {
                        gotProgress.countDown()
                    }
                }
                returnedNormally = true
            } catch (ce: CancellationException) {
                caughtCancellation = true
                throw ce
            }
        }

        assertTrue("Did not observe initial download progress", gotProgress.await(5, java.util.concurrent.TimeUnit.SECONDS))
        job.cancel()
        withTimeout(5_000L) { job.join() }

        assertTrue("downloadModel must propagate CancellationException", caughtCancellation)
        assertFalse("downloadModel must not swallow CancellationException into Result", returnedNormally)

        val partFile = File(modelsDir, "${spec.fileName}.part")
        val targetFile = File(modelsDir, spec.fileName)
        assertFalse("Target file must not exist after mid-download cancellation", targetFile.exists())
        assertTrue("Partial .part file must be preserved after cancellation", partFile.isFile)
        val partialLen = partFile.length().toInt()
        assertTrue("Expected partialLen in 1..${payload.size - 1}, got $partialLen", partialLen in 1 until payload.size)

        // Consume first request from MockWebServer queue
        server.takeRequest(5, java.util.concurrent.TimeUnit.SECONDS)

        // Resume via HTTP 206 from exact preserved .part offset
        val remainder = payload.copyOfRange(partialLen, payload.size)
        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes $partialLen-${payload.size - 1}/${payload.size}")
                .setBody(Buffer().write(remainder)),
        )

        val resumed = manager.downloadModel(spec)
        assertTrue("Expected 206 resume to succeed, got ${resumed.exceptionOrNull()}", resumed.isSuccess)
        assertEquals(sha256(payload), resumed.getOrThrow().sha256)
        assertTrue(targetFile.isFile)
        assertFalse(partFile.exists())
        val resumeReq = server.takeRequest(5, java.util.concurrent.TimeUnit.SECONDS)
        assertEquals("bytes=$partialLen-", resumeReq?.getHeader("Range"))
    }

    @Test
    fun rejectsHostileHttp206MissingContentRangeTruncatedSliceAndEmpty200WhenSha256Null() = runBlocking {
        val fullPayload = ByteArray(100) { it.toByte() }
        val modelsDir = tempFolder.newFolder("models_hostile")
        val cacheDir = tempFolder.newFolder("cache_hostile")

        // (a) HTTP 206 WITHOUT Content-Range header must be rejected; .part untouched, target absent
        val missingCrSpec = makeSpec(
            id = "missing-cr",
            fileName = "missing-cr.litertlm",
            payload = fullPayload,
            shaOverride = null,
        )
        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 1024L,
            catalog = listOf(missingCrSpec),
        )
        val missingCrPart = File(modelsDir, "${missingCrSpec.fileName}.part").apply {
            writeBytes(fullPayload.copyOfRange(0, 50))
        }
        server.enqueue(MockResponse().setResponseCode(206).setBody(Buffer().write(fullPayload)))
        val missingCrRes = manager.downloadModel(missingCrSpec)
        assertTrue("HTTP 206 without Content-Range must fail", missingCrRes.isFailure)
        assertFalse("Target file must not be promoted on missing Content-Range", File(modelsDir, missingCrSpec.fileName).exists())
        assertEquals("Original .part must remain untouched", 50L, missingCrPart.length())

        // (b) HTTP 206 truncated slice bytes 50-59/100 with sha256 = null must be rejected; .part kept for resume
        val truncSpec = makeSpec(
            id = "trunc-206",
            fileName = "trunc-206.litertlm",
            payload = fullPayload,
            shaOverride = null,
        )
        val truncPart = File(modelsDir, "${truncSpec.fileName}.part").apply {
            writeBytes(fullPayload.copyOfRange(0, 50))
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes 50-59/100")
                .setBody(Buffer().write(fullPayload.copyOfRange(50, 60))),
        )
        val truncRes = manager.downloadModel(truncSpec)
        assertTrue("Truncated 206 slice must not be promoted as complete", truncRes.isFailure)
        assertFalse("Target file must not exist on truncated 206 slice", File(modelsDir, truncSpec.fileName).exists())
        assertEquals("Incomplete .part should remain intact at 60 bytes for resume", 60L, truncPart.length())

        // (c) Empty HTTP 200 body (0 bytes) with sha256 = null must fail without creating target or leaving empty .part
        val emptySpec = makeSpec(
            id = "empty-200",
            fileName = "empty-200.litertlm",
            payload = fullPayload,
            shaOverride = null,
        )
        server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer()))
        val emptyRes = manager.downloadModel(emptySpec)
        assertTrue("Empty HTTP 200 body must fail", emptyRes.isFailure)
        assertFalse("Target file must not be created for 0-byte download", File(modelsDir, emptySpec.fileName).exists())
        assertFalse("Empty .part file should be cleaned up", File(modelsDir, "${emptySpec.fileName}.part").exists())
    }

    @Test
    fun concurrentDownloadModelCallsForSameModelAllSucceedWithoutRace() = runBlocking {
        val payload = ByteArray(64 * 1024) { (it * 13 % 251).toByte() }
        val spec = makeSpec(id = "race-dl", fileName = "race-dl.litertlm", payload = payload)
        val modelsDir = tempFolder.newFolder("models_conc_dl")
        val cacheDir = tempFolder.newFolder("cache_conc_dl")
        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 1024L,
            catalog = listOf(spec),
        )

        // Enqueue a single response: per-model Mutex guarantees 1 download + 3 fast-path hits!
        server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(payload)))

        val gate = CompletableDeferred<Unit>()
        val jobs = (1..4).map {
            async(Dispatchers.Default) {
                gate.await()
                manager.downloadModel(spec)
            }
        }
        gate.complete(Unit)
        val results = jobs.map { it.await() }

        val failures = results.mapNotNull { it.exceptionOrNull() }
        assertTrue("All 4 concurrent downloads must succeed, got failures=$failures", failures.isEmpty())
        assertEquals(1, server.requestCount)
        assertEquals(sha256(payload), results.first().getOrThrow().sha256)
    }

    @Test
    fun concurrentSideloadRegistrationsPreserveAll12EntriesAndRamQueryClampsOverflow() {
        val modelsDir = tempFolder.newFolder("models_conc_side")
        val cacheDir = tempFolder.newFolder("cache_conc_side")
        val manager = ModelManager(modelsDir = modelsDir, warmCacheDir = cacheDir, availableRamMbProvider = { 4096 })

        val files = (0 until 12).map { idx ->
            File(tempFolder.root, "side_$idx.litertlm").apply {
                writeBytes("sideload-payload-$idx".toByteArray())
            }
        }

        val executor = java.util.concurrent.Executors.newFixedThreadPool(12)
        val startGate = java.util.concurrent.CountDownLatch(1)
        val doneLatch = java.util.concurrent.CountDownLatch(12)
        val errors = java.util.Collections.synchronizedList(ArrayList<Throwable>())
        for (idx in 0 until 12) {
            executor.submit {
                try {
                    startGate.await(5, java.util.concurrent.TimeUnit.SECONDS)
                    val res = manager.registerSideloadedModel("side-$idx", files[idx])
                    if (res.isFailure) {
                        errors.add(res.exceptionOrNull()!!)
                    }
                } finally {
                    doneLatch.countDown()
                }
            }
        }
        startGate.countDown()
        assertTrue(doneLatch.await(15, java.util.concurrent.TimeUnit.SECONDS))
        executor.shutdownNow()
        assertTrue("Expected zero registration errors, got $errors", errors.isEmpty())

        val reloaded = ModelManager(modelsDir = modelsDir, warmCacheDir = cacheDir, availableRamMbProvider = { 4096 })
        val installedIds = reloaded.listInstalledModels().map { it.modelId }.toSet()
        assertEquals("All 12 concurrent sideload entries must be preserved", 12, installedIds.size)
        for (idx in 0 until 12) {
            assertTrue("Missing side-$idx in $installedIds", installedIds.contains("side-$idx"))
        }

        // queryAvailableRamMb must clamp Long.MAX_VALUE to Int.MAX_VALUE (never overflow to -1)
        val context = androidx.test.core.app.ApplicationProvider.getApplicationContext<android.content.Context>()
        val am = context.getSystemService(android.content.Context.ACTIVITY_SERVICE) as android.app.ActivityManager
        org.robolectric.Shadows.shadowOf(am).setMemoryInfo(
            android.app.ActivityManager.MemoryInfo().apply {
                availMem = Long.MAX_VALUE
                totalMem = Long.MAX_VALUE
            },
        )
        assertEquals(Int.MAX_VALUE, ModelManager.queryAvailableRamMb(context))
    }

    @Test
    fun cancellingStalledHeadersAbortsImmediatelyWithoutWaitingForReadTimeout() = runBlocking {
        val payload = ByteArray(1024) { it.toByte() }
        val spec = makeSpec(id = "stall-hdr", fileName = "stall-hdr.litertlm", payload = payload)
        val modelsDir = tempFolder.newFolder("models_stall_hdr")
        val cacheDir = tempFolder.newFolder("cache_stall_hdr")
        val client = OkHttpClient.Builder()
            .connectTimeout(8, TimeUnit.SECONDS)
            .readTimeout(8, TimeUnit.SECONDS)
            .build()
        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            httpClient = client,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 1024L,
            catalog = listOf(spec),
        )

        server.enqueue(MockResponse().setSocketPolicy(SocketPolicy.NO_RESPONSE))

        var caughtCancellation = false
        var returnedNormally = false
        val job = async(Dispatchers.Default) {
            try {
                manager.downloadModel(spec)
                returnedNormally = true
            } catch (ce: CancellationException) {
                caughtCancellation = true
                throw ce
            }
        }

        // Proves the HTTP request reached the server and client is now blocked awaiting headers
        assertNotNull("Expected HTTP request to reach MockWebServer", server.takeRequest(5, TimeUnit.SECONDS))
        delay(50)

        val cancelStartNs = System.nanoTime()
        job.cancel()
        withTimeout(2_000L) { job.join() }
        val abortMs = (System.nanoTime() - cancelStartNs) / 1_000_000L

        assertTrue("Stalled headers cancel took ${abortMs}ms (expected < 1000ms, readTimeout=8000ms)", abortMs < 1_000L)
        assertTrue("downloadModel must propagate CancellationException", caughtCancellation)
        assertFalse("downloadModel must not return normally when cancelled", returnedNormally)
        assertFalse(File(modelsDir, spec.fileName).exists())
        assertFalse(File(modelsDir, "${spec.fileName}.part").exists())
    }

    @Test
    fun cancellingStalledMidBodyAbortsImmediatelyPreservesPartAndResumesVia206(): Unit = runBlocking {
        val payload = ByteArray(64 * 1024) { (it * 37 % 251).toByte() }
        val firstChunkSize = 16 * 1024
        val releaseStallLatch = CountDownLatch(1)
        val observedRangeHeader = AtomicReference<String?>(null)
        val rawServer = ServerSocket(0, 4, InetAddress.getByName("127.0.0.1"))
        val serverPool = Executors.newSingleThreadExecutor { r ->
            Thread(r, "stalled-body-test-server").apply { isDaemon = true }
        }

        val serverTask = serverPool.submit {
            // Connection 1: write 200 OK headers + first 16 KiB, then stall > 8s readTimeout on latch
            rawServer.accept().use { sock ->
                val reader = BufferedReader(InputStreamReader(sock.getInputStream(), Charsets.US_ASCII))
                while (true) {
                    val line = reader.readLine() ?: break
                    if (line.isEmpty()) break
                }
                val out = sock.getOutputStream()
                val headers = "HTTP/1.1 200 OK\r\n" +
                    "Content-Length: ${payload.size}\r\n" +
                    "Connection: close\r\n\r\n"
                out.write(headers.toByteArray(Charsets.US_ASCII))
                out.write(payload, 0, firstChunkSize)
                out.flush()
                releaseStallLatch.await(15, TimeUnit.SECONDS)
            }

            // Connection 2: accept 206 resume request and deliver remaining bytes
            rawServer.accept().use { sock ->
                val reader = BufferedReader(InputStreamReader(sock.getInputStream(), Charsets.US_ASCII))
                var rangeHeader: String? = null
                while (true) {
                    val line = reader.readLine() ?: break
                    if (line.isEmpty()) break
                    if (line.startsWith("Range:", ignoreCase = true)) {
                        rangeHeader = line.substringAfter(':').trim()
                    }
                }
                observedRangeHeader.set(rangeHeader)
                val offset = rangeHeader
                    ?.removePrefix("bytes=")
                    ?.substringBefore('-')
                    ?.toIntOrNull()
                    ?: 0
                val remainderLen = payload.size - offset
                val out = sock.getOutputStream()
                val headers = "HTTP/1.1 206 Partial Content\r\n" +
                    "Content-Range: bytes $offset-${payload.size - 1}/${payload.size}\r\n" +
                    "Content-Length: $remainderLen\r\n" +
                    "Connection: close\r\n\r\n"
                out.write(headers.toByteArray(Charsets.US_ASCII))
                out.write(payload, offset, remainderLen)
                out.flush()
            }
        }

        try {
            val spec = ModelSpec(
                id = "stalled-body",
                displayName = "Stalled Body Model",
                fileName = "stalled-body.litertlm",
                downloadUrl = "http://127.0.0.1:${rawServer.localPort}/models/stalled-body.litertlm",
                expectedSizeBytes = payload.size.toLong(),
                sha256 = sha256(payload),
                minFreeRamMb = 1536,
                recommendedMaxTokens = 2048,
                requiresAuth = false,
                huggingFaceRepo = "test/repo",
                quantization = "INT4",
            )
            val modelsDir = tempFolder.newFolder("models_stall_body")
            val cacheDir = tempFolder.newFolder("cache_stall_body")
            val client = OkHttpClient.Builder()
                .connectTimeout(8, TimeUnit.SECONDS)
                .readTimeout(8, TimeUnit.SECONDS)
                .build()
            val manager = ModelManager(
                modelsDir = modelsDir,
                warmCacheDir = cacheDir,
                httpClient = client,
                availableDiskBytesProvider = { 1_000_000_000L },
                availableRamMbProvider = { 4096 },
                diskSafetyBufferBytes = 1024L,
                catalog = listOf(spec),
            )

            val gotProgress = CountDownLatch(1)
            var caughtCancellation = false
            var returnedNormally = false
            val job = async(Dispatchers.Default) {
                try {
                    manager.downloadModel(spec) { progress ->
                        if (progress.bytesDownloaded >= firstChunkSize.toLong()) {
                            gotProgress.countDown()
                        }
                    }
                    returnedNormally = true
                } catch (ce: CancellationException) {
                    caughtCancellation = true
                    throw ce
                }
            }

            assertTrue("Did not receive initial 16 KiB chunk", gotProgress.await(5, TimeUnit.SECONDS))
            // Allow input.read() to block deeply on the stalled socket
            delay(50)

            val cancelStartNs = System.nanoTime()
            job.cancel()
            withTimeout(2_000L) { job.join() }
            val abortMs = (System.nanoTime() - cancelStartNs) / 1_000_000L

            assertTrue("Stalled mid-body cancel took ${abortMs}ms (expected < 1000ms, readTimeout=8000ms)", abortMs < 1_000L)
            assertTrue("downloadModel must propagate CancellationException", caughtCancellation)
            assertFalse("downloadModel must not return normally when cancelled", returnedNormally)

            val partFile = File(modelsDir, "${spec.fileName}.part")
            val targetFile = File(modelsDir, spec.fileName)
            assertFalse("Target file must not exist after mid-body cancellation", targetFile.exists())
            assertEquals("Exact 16 KiB .part must be preserved", firstChunkSize.toLong(), partFile.length())

            // Release connection 1 stall so server accepts connection 2 and completes 206 resume
            releaseStallLatch.countDown()
            val resumed = manager.downloadModel(spec)
            assertTrue("Expected 206 resume to succeed, got ${resumed.exceptionOrNull()}", resumed.isSuccess)
            assertEquals("bytes=$firstChunkSize-", observedRangeHeader.get())
            assertEquals(sha256(payload), resumed.getOrThrow().sha256)
            assertTrue(targetFile.isFile)
            assertFalse(partFile.exists())
            serverTask.get(5, TimeUnit.SECONDS)
        } finally {
            releaseStallLatch.countDown()
            runCatching { rawServer.close() }
            serverPool.shutdownNow()
        }
    }

    @Test
    fun rejectsHttp206WildcardTotalAndHostileContentLengthOrChunkedOverflow() = runBlocking {
        val fullPayload = ByteArray(100) { it.toByte() }
        val modelsDir = tempFolder.newFolder("models_r3_hostile")
        val cacheDir = tempFolder.newFolder("cache_r3_hostile")
        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 1_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = 1024L,
            catalog = emptyList(),
        )

        // (a) BUG-R2-5: HTTP 206 wildcard '*' total with expectedSizeBytes <= 0 and sha256 = null
        val wildUnknownSpec = makeSpec(
            id = "wild-unknown",
            fileName = "wild-unknown.litertlm",
            payload = fullPayload,
            shaOverride = null,
        ).copy(expectedSizeBytes = 0L)
        val wildUnknownPart = File(modelsDir, "${wildUnknownSpec.fileName}.part").apply {
            writeBytes(fullPayload.copyOfRange(0, 50))
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes 50-59/*")
                .setBody(Buffer().write(fullPayload.copyOfRange(50, 60))),
        )
        val wildUnknownRes = manager.downloadModel(wildUnknownSpec)
        assertTrue("206 wildcard '*' total must be rejected", wildUnknownRes.isFailure)
        assertFalse(File(modelsDir, wildUnknownSpec.fileName).exists())
        assertEquals("Valid .part must remain untouched at 50 bytes", 50L, wildUnknownPart.length())

        // (b) BUG-R2-6: HTTP 206 wildcard '*' oversized range (bytes 50-149/*) with expectedSizeBytes = 100
        val wildOverSpec = makeSpec(
            id = "wild-over",
            fileName = "wild-over.litertlm",
            payload = fullPayload,
            shaOverride = null,
        )
        val wildOverPart = File(modelsDir, "${wildOverSpec.fileName}.part").apply {
            writeBytes(fullPayload.copyOfRange(0, 50))
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes 50-149/*")
                .setBody(Buffer().write(ByteArray(100) { 0x42 })),
        )
        val wildOverRes = manager.downloadModel(wildOverSpec)
        assertTrue("Oversized 206 wildcard range must be rejected pre-stream", wildOverRes.isFailure)
        assertFalse(File(modelsDir, wildOverSpec.fileName).exists())
        assertEquals("Valid 50-byte .part must NOT be mutated or deleted", 50L, wildOverPart.length())

        // (c) HTTP 206 mismatched Content-Length (range promises 50 bytes, Content-Length is 10)
        val bad206LenSpec = makeSpec(
            id = "bad-206-len",
            fileName = "bad-206-len.litertlm",
            payload = fullPayload,
            shaOverride = null,
        )
        val bad206LenPart = File(modelsDir, "${bad206LenSpec.fileName}.part").apply {
            writeBytes(fullPayload.copyOfRange(0, 50))
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes 50-99/100")
                .setBody(Buffer().write(ByteArray(10) { 0x11 })),
        )
        val bad206LenRes = manager.downloadModel(bad206LenSpec)
        assertTrue("Mismatched 206 Content-Length must fail pre-stream", bad206LenRes.isFailure)
        assertFalse(File(modelsDir, bad206LenSpec.fileName).exists())
        assertEquals("Valid .part must remain untouched at 50 bytes", 50L, bad206LenPart.length())

        // (d) HTTP 200 mismatched Content-Length preserves existing valid .part file
        val bad200LenSpec = makeSpec(
            id = "bad-200-len",
            fileName = "bad-200-len.litertlm",
            payload = fullPayload,
            shaOverride = null,
        )
        val bad200LenPart = File(modelsDir, "${bad200LenSpec.fileName}.part").apply {
            writeBytes(fullPayload.copyOfRange(0, 50))
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setBody(Buffer().write(ByteArray(30) { 0x22 })),
        )
        val bad200LenRes = manager.downloadModel(bad200LenSpec)
        assertTrue("Mismatched 200 Content-Length must fail pre-stream", bad200LenRes.isFailure)
        assertFalse(File(modelsDir, bad200LenSpec.fileName).exists())
        assertEquals("Existing valid .part must NOT be truncated on bad 200 Content-Length", 50L, bad200LenPart.length())

        // (e) Chunked oversized HTTP 200 aborts in-stream and deletes corrupt .part
        val chunked200Spec = makeSpec(
            id = "chunked-200-over",
            fileName = "chunked-200-over.litertlm",
            payload = fullPayload,
            shaOverride = null,
        )
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setChunkedBody(Buffer().write(ByteArray(200) { 0x33 }), 32),
        )
        val chunked200Res = manager.downloadModel(chunked200Spec)
        assertTrue("Oversized chunked 200 stream must fail", chunked200Res.isFailure)
        assertFalse(File(modelsDir, chunked200Spec.fileName).exists())
        assertFalse("Corrupt oversized 200 .part must be deleted", File(modelsDir, "${chunked200Spec.fileName}.part").exists())

        // (f) Chunked oversized HTTP 206 aborts in-stream and rolls back .part to original 50 bytes
        val chunked206Spec = makeSpec(
            id = "chunked-206-over",
            fileName = "chunked-206-over.litertlm",
            payload = fullPayload,
            shaOverride = null,
        )
        val chunked206Part = File(modelsDir, "${chunked206Spec.fileName}.part").apply {
            writeBytes(fullPayload.copyOfRange(0, 50))
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(206)
                .setHeader("Content-Range", "bytes 50-99/100")
                .setChunkedBody(Buffer().write(ByteArray(90) { 0x44 }), 32),
        )
        val chunked206Res = manager.downloadModel(chunked206Spec)
        assertTrue("Oversized chunked 206 stream must fail", chunked206Res.isFailure)
        assertFalse(File(modelsDir, chunked206Spec.fileName).exists())
        assertEquals(
            "Chunked 206 overflow must truncate .part back to original startOffset",
            50L,
            chunked206Part.length(),
        )
    }

    @Test
    fun saturatesLongOverflowAndUnderflowInDiskPreflightAndContentRangeParsing() = runBlocking {
        val modelsDir = tempFolder.newFolder("models_overflow")
        val cacheDir = tempFolder.newFolder("cache_overflow")
        val safetyBuffer = ModelManager.DEFAULT_DISK_SAFETY_BUFFER_BYTES
        val manager = ModelManager(
            modelsDir = modelsDir,
            warmCacheDir = cacheDir,
            availableDiskBytesProvider = { 10_000_000_000L },
            availableRamMbProvider = { 4096 },
            diskSafetyBufferBytes = safetyBuffer,
            catalog = emptyList(),
        )

        // 1. expectedSizeBytes = Long.MAX_VALUE + 64 MiB must saturate to Long.MAX_VALUE (never wrap negative!)
        val hugeSpec = makeSpec(
            id = "huge-spec",
            fileName = "huge-spec.litertlm",
            payload = ByteArray(16),
        ).copy(expectedSizeBytes = Long.MAX_VALUE)

        val hugePreflight = manager.checkPreflight(hugeSpec)
        assertEquals(Long.MAX_VALUE, hugePreflight.requiredDiskBytes)
        assertFalse("Long.MAX_VALUE model must fail disk preflight", hugePreflight.hasEnoughDisk)

        val hugeRes = manager.downloadModel(hugeSpec)
        assertTrue(
            "Expected InsufficientStorageException, got ${hugeRes.exceptionOrNull()}",
            hugeRes.exceptionOrNull() is InsufficientStorageException,
        )
        assertEquals("Preflight must reject before any HTTP call", 0, server.requestCount)

        // 2. expectedSizeBytes = Long.MIN_VALUE with existing .part must NOT underflow positive
        val negSpec = makeSpec(
            id = "neg-spec",
            fileName = "neg-spec.litertlm",
            payload = ByteArray(16),
        ).copy(expectedSizeBytes = Long.MIN_VALUE)
        File(modelsDir, "${negSpec.fileName}.part").writeBytes(ByteArray(50) { 1 })
        val negPreflight = manager.checkPreflight(negSpec)
        assertEquals(safetyBuffer, negPreflight.requiredDiskBytes)
        assertTrue(negPreflight.hasEnoughDisk)

        // 3. Direct saturatingAdd & parseContentRange Long.MAX_VALUE boundary checks
        assertEquals(Long.MAX_VALUE, ModelManager.saturatingAdd(Long.MAX_VALUE, 1L))
        assertEquals(Long.MAX_VALUE, ModelManager.saturatingAdd(Long.MAX_VALUE - 10L, 10L))
        assertEquals(10L, ModelManager.saturatingAdd(-5L, 10L))
        assertNull(ModelManager.parseContentRange("bytes 0-${Long.MAX_VALUE}/*"))
        assertNull(ModelManager.parseContentRange("bytes 0-${Long.MAX_VALUE}/${Long.MAX_VALUE}"))
        assertNotNull(ModelManager.parseContentRange("bytes 0-${Long.MAX_VALUE - 1L}/${Long.MAX_VALUE}"))
    }
}
