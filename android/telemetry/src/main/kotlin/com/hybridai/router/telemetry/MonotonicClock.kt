package com.hybridai.router.telemetry

import android.os.SystemClock

/**
 * Monotonic nanosecond clock backed by [SystemClock.elapsedRealtimeNanos] in production.
 * Injectable in unit tests so timing, throttling, and throughput calculations are 100% deterministic.
 */
fun interface MonotonicClock {
    fun elapsedRealtimeNanos(): Long

    fun elapsedRealtimeMs(): Long = elapsedRealtimeNanos() / 1_000_000L
}

object SystemMonotonicClock : MonotonicClock {
    override fun elapsedRealtimeNanos(): Long = SystemClock.elapsedRealtimeNanos()
}
