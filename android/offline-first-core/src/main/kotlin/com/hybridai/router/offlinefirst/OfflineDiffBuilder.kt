package com.hybridai.router.offlinefirst

enum class DiffLineKind {
    UNCHANGED,
    REMOVED,
    ADDED,
}

data class DiffLine(
    val kind: DiffLineKind,
    val text: String,
)

/**
 * Pure-Kotlin Myers/LCS line diff builder for rendering before/after reconciliation changes in Compose.
 */
object OfflineDiffBuilder {

    fun buildLineDiff(before: String, after: String): List<DiffLine> {
        val a = before.lines()
        val b = after.lines()
        val n = a.size
        val m = b.size
        val dp = Array(n + 1) { IntArray(m + 1) }

        for (i in n - 1 downTo 0) {
            for (j in m - 1 downTo 0) {
                dp[i][j] = if (a[i] == b[j]) {
                    dp[i + 1][j + 1] + 1
                } else {
                    maxOf(dp[i + 1][j], dp[i][j + 1])
                }
            }
        }

        val out = mutableListOf<DiffLine>()
        var i = 0
        var j = 0
        while (i < n && j < m) {
            when {
                a[i] == b[j] -> {
                    out.add(DiffLine(DiffLineKind.UNCHANGED, a[i]))
                    i++
                    j++
                }
                dp[i + 1][j] >= dp[i][j + 1] -> {
                    out.add(DiffLine(DiffLineKind.REMOVED, a[i]))
                    i++
                }
                else -> {
                    out.add(DiffLine(DiffLineKind.ADDED, b[j]))
                    j++
                }
            }
        }
        while (i < n) {
            out.add(DiffLine(DiffLineKind.REMOVED, a[i]))
            i++
        }
        while (j < m) {
            out.add(DiffLine(DiffLineKind.ADDED, b[j]))
            j++
        }
        return out
    }
}
