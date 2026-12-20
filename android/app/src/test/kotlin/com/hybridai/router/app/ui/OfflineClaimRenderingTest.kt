package com.hybridai.router.app.ui

import androidx.compose.ui.graphics.Color
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OfflineClaimRenderingTest {

    private val palette = InlineClaimPalette(
        pendingBg = Color(0xFFFFF0C2),
        pendingFg = Color(0xFF6B4700),
        verifiedBg = Color(0xFFD5F7E8),
        verifiedFg = Color(0xFF065F46),
        blockedBg = Color(0xFFFFDAD6),
        blockedFg = Color(0xFF410002),
        codeBg = Color(0xFFDEE3EE),
        codeFg = Color(0xFF151921),
    )

    @Test
    fun formatInlineMarkdownStripsRawPlaceholdersAndRendersThreeClaimStates() {
        val checksById = mapOf(
            "c1" to OfflineCheckUi(
                id = "c1",
                query = "ECB deposit facility rate",
                checkType = "live_fact",
                invalidationScope = "slot_fill",
                allowedByPrivacyGate = true,
                status = "pending",
            ),
            "c2" to OfflineCheckUi(
                id = "c2",
                query = "EU capital city",
                checkType = "static_verification",
                invalidationScope = "slot_fill",
                allowedByPrivacyGate = true,
                status = "synced",
            ),
            "c3" to OfflineCheckUi(
                id = "c3",
                query = "Sarah Chen IBAN DE89",
                checkType = "live_fact",
                invalidationScope = "slot_fill",
                allowedByPrivacyGate = false,
                blockReasons = listOf("structured_pii: iban"),
                status = "blocked_privacy",
            ),
        )

        val rendered = formatInlineMarkdown(
            text = "Rate: {{check:c1}}, fact: {{check:c2}}, private: {{check:c3}}.",
            checksById = checksById,
            palette = palette,
        ).text

        assertFalse("Raw {{check:...}} placeholder must never appear in UI text", rendered.contains("{{check:"))
        assertTrue("Expected pending chip label, got: $rendered", rendered.contains("[Pending check · c1]"))
        assertTrue("Expected verified chip label, got: $rendered", rendered.contains("[Verified · c2]"))
        assertTrue("Expected blocked privacy chip label, got: $rendered", rendered.contains("[Blocked by privacy · c3]"))
        assertEquals(ClaimChipState.PENDING, resolveCheckChipState("c1", checksById).state)
        assertEquals(ClaimChipState.VERIFIED, resolveCheckChipState("c2", checksById).state)
        assertEquals(ClaimChipState.BLOCKED_PRIVACY, resolveCheckChipState("c3", checksById).state)
    }

    @Test
    fun staleTtlFlagsUnreconciledTimeSensitiveDraftsOlderThan24HoursOnly() {
        val nowMs = 1_800_000_000_000L
        val olderThan24h = nowMs - OfflineFirstTurnUi.TTL_24H_MS - 60_000L
        val freshMs = nowMs - 60_000L

        val liveCheck = OfflineCheckUi(
            id = "c1",
            query = "ECB deposit rate",
            checkType = "live_fact",
            invalidationScope = "slot_fill",
            allowedByPrivacyGate = true,
        )
        val staticCheck = OfflineCheckUi(
            id = "c2",
            query = "capital of Australia",
            checkType = "static_verification",
            invalidationScope = "slot_fill",
            allowedByPrivacyGate = true,
        )

        val staleTurn = OfflineFirstTurnUi(
            answerGrounding = "deferred_to_checks",
            calibratedProbability = 0.9,
            calibratorAction = "defer_to_checks",
            calibratorLatencyMs = 0.2,
            checks = listOf(liveCheck),
            isReconciled = false,
            createdAtMs = olderThan24h,
        )
        assertTrue(staleTurn.isStaleTtl(nowMs))
        assertFalse(staleTurn.copy(createdAtMs = freshMs).isStaleTtl(nowMs))
        assertFalse(staleTurn.copy(isReconciled = true).isStaleTtl(nowMs))
        assertFalse(staleTurn.copy(checks = listOf(staticCheck)).isStaleTtl(nowMs))
    }
}
