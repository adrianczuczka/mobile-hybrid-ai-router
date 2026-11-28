package com.hybridai.router.app.testutil

import com.hybridai.router.telemetry.MonotonicClock
import java.util.concurrent.atomic.AtomicLong

class FakeMonotonicClock(
    initialNanos: Long = 1_000_000_000L,
) : MonotonicClock {
    private val nanos = AtomicLong(initialNanos)

    override fun elapsedRealtimeNanos(): Long = nanos.get()

    fun advanceMs(ms: Long) {
        nanos.addAndGet(ms * 1_000_000L)
    }

    fun advanceNanos(deltaNanos: Long) {
        nanos.addAndGet(deltaNanos)
    }
}
