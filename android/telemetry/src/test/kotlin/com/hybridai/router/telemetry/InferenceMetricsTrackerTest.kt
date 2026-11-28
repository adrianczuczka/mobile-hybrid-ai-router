package com.hybridai.router.telemetry

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

class InferenceMetricsTrackerTest {

    @Test
    fun computesExactMonotonicLatencyTtftPostPrefillTpsAndPssDelta() {
        val nowNanos = AtomicLong(100_000_000_000L)
        val pssMb = AtomicInteger(210)
        val tracker = InferenceMetricsTracker(
            clock = MonotonicClock { nowNanos.get() },
            processPssMbReader = { pssMb.get() },
        )

        val turn = tracker.startTurn()
        nowNanos.addAndGet(2_500_000L) // +2.5 ms routing
        val routerMs = turn.markRoutingComplete()
        assertEquals(2.5, routerMs, 1e-6)

        turn.markInferenceStart()
        nowNanos.addAndGet(150_000_000L) // +150 ms prefill to 1st token
        turn.onToken(1)

        nowNanos.addAndGet(500_000_000L) // +500 ms for 10 more tokens -> 10 / 0.5s = 20.0 tok/s
        turn.onToken(10)

        pssMb.set(580)
        val metrics = turn.finish()
        assertEquals(2.5, metrics.routerLatencyMs, 1e-6)
        assertEquals(150.0, metrics.ttftMs!!, 1e-6)
        assertEquals(652.5, metrics.totalLatencyMs, 1e-6)
        assertEquals(11, metrics.tokensGenerated)
        assertEquals(20.0, metrics.decodeTokensPerSec!!, 1e-6)
        assertEquals(210, metrics.memoryPssBeforeMb)
        assertEquals(580, metrics.memoryPssAfterMb)
        assertEquals(370, metrics.memoryPssDeltaMb)
    }

    @Test
    fun handlesZeroTokensSingleTokenAndZeroDeltaTimeSafely() {
        val nowNanos = AtomicLong(50_000_000_000L)
        val tracker = InferenceMetricsTracker(clock = MonotonicClock { nowNanos.get() })

        // Zero tokens
        val zeroTurn = tracker.startTurn()
        zeroTurn.markInferenceStart()
        val zeroMetrics = zeroTurn.finish()
        assertEquals(0, zeroMetrics.tokensGenerated)
        assertNull(zeroMetrics.ttftMs)
        assertNull(zeroMetrics.decodeTokensPerSec)

        // Single token with positive elapsed time
        val oneTurn = tracker.startTurn()
        oneTurn.markInferenceStart()
        nowNanos.addAndGet(200_000_000L) // 0.2s
        oneTurn.onToken(1)
        val oneMetrics = oneTurn.finish()
        assertEquals(1, oneMetrics.tokensGenerated)
        assertEquals(200.0, oneMetrics.ttftMs!!, 1e-6)
        assertEquals(5.0, oneMetrics.decodeTokensPerSec!!, 1e-6)

        // Multiple tokens with zero elapsed time -> null tok/s (no Infinity/NaN)
        val instantTurn = tracker.startTurn()
        instantTurn.markInferenceStart()
        instantTurn.onToken(5)
        val instantMetrics = instantTurn.finish()
        assertNull(instantMetrics.decodeTokensPerSec)
    }

    @Test
    fun turnMetricsHandleIsThreadSafeAcrossConcurrentTokenCalls() {
        val nowNanos = AtomicLong(1_000_000_000L)
        val tracker = InferenceMetricsTracker(clock = MonotonicClock { nowNanos.addAndGet(1_000_000L) })
        val turn = tracker.startTurn()
        turn.markRoutingComplete()
        turn.markInferenceStart()

        val threads = 8
        val tokensPerThread = 50
        val pool = java.util.concurrent.Executors.newFixedThreadPool(threads)
        val done = java.util.concurrent.CountDownLatch(threads)
        repeat(threads) {
            pool.submit {
                try {
                    repeat(tokensPerThread) {
                        turn.onToken(1)
                    }
                } finally {
                    done.countDown()
                }
            }
        }
        assertEquals(true, done.await(5, java.util.concurrent.TimeUnit.SECONDS))
        pool.shutdownNow()

        val metrics = turn.finish()
        assertEquals(threads * tokensPerThread, metrics.tokensGenerated)
        val ttft = metrics.ttftMs
        val tps = metrics.decodeTokensPerSec
        assertEquals(true, ttft != null && ttft >= 0.0)
        assertEquals(true, tps != null && tps.isFinite())
    }

    @Test
    fun saturatesExtremeTokenCountAndPssDeltaWithoutIntOverflow() {
        val nowNanos = AtomicLong(10_000_000_000L)
        val pssMb = AtomicInteger(Int.MIN_VALUE)
        val tracker = InferenceMetricsTracker(
            clock = MonotonicClock { nowNanos.get() },
            processPssMbReader = { pssMb.get() },
        )

        val turn = tracker.startTurn()
        turn.markInferenceStart()
        nowNanos.addAndGet(100_000_000L)
        turn.onToken(Int.MAX_VALUE)
        nowNanos.addAndGet(1_000_000_000L)
        turn.onToken(Int.MAX_VALUE)

        // Positive delta overflow: Int.MAX_VALUE - Int.MIN_VALUE must clamp to Int.MAX_VALUE
        pssMb.set(Int.MAX_VALUE)
        val metrics = turn.finish()
        assertEquals(Int.MAX_VALUE, metrics.tokensGenerated)
        assertEquals(100.0, metrics.ttftMs!!, 1e-6)
        val tps = metrics.decodeTokensPerSec
        assertEquals(true, tps != null && tps.isFinite() && tps > 0.0)
        assertEquals(Int.MAX_VALUE, metrics.memoryPssDeltaMb)

        // Negative delta underflow: Int.MIN_VALUE - Int.MAX_VALUE must clamp to Int.MIN_VALUE
        pssMb.set(Int.MAX_VALUE)
        val negTurn = tracker.startTurn()
        pssMb.set(Int.MIN_VALUE)
        val negMetrics = negTurn.finish()
        assertEquals(Int.MIN_VALUE, negMetrics.memoryPssDeltaMb)
    }
}
