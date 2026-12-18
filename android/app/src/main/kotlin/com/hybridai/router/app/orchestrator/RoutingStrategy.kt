package com.hybridai.router.app.orchestrator

/**
 * Live routing strategy selector allowing side-by-side comparison of v1, v2, v3,
 * and canonical hybrid baselines inside the Android client while preserving L1-L3 safety guards.
 *
 * Wire values mirror the benchmark strategy arena identifiers.
 */
enum class RoutingStrategy(
    val wireValue: String,
    val displayLabel: String,
    val description: String,
) {
    V1_STATIC_ML(
        wireValue = "v1_static_ml",
        displayLabel = "v1 Static ML",
        description = "Calibrated TF-IDF + 18d policy & tri-zone cascade",
    ),
    V2_EXPECTED_UTILITY(
        wireValue = "v2_utility_3tier_early_abort",
        displayLabel = "v2 Utility",
        description = "Bayes cost-quality-device utility + 3-tier Cloud Direct + early abort",
    ),
    V3_FULL_STACK(
        wireValue = "v3_full_stack_session_aware",
        displayLabel = "v3 Full Stack",
        description = "Payload-aware balanced brain + utility + early abort + KV-cache session",
    ),
    LOCAL_FIRST_CASCADE(
        wireValue = "local_first_early_abort_cascade",
        displayLabel = "Local-First Cascade",
        description = "Always try local first and abort/escalate mid-stream on struggle",
    ),
    AVAILABILITY_HYBRID(
        wireValue = "availability_hybrid",
        displayLabel = "Firebase-Style",
        description = "Local whenever loaded & healthy; cloud fallback only when unavailable",
    ),
    ALWAYS_LOCAL(
        wireValue = "always_local",
        displayLabel = "Always Local",
        description = "Strictly on-device only (\$0 cloud, blocks if local unavailable)",
    ),
    ALWAYS_CLOUD_WEB(
        wireValue = "always_cloud_web",
        displayLabel = "Always Cloud",
        description = "Cloud web research on all eligible queries (honors PII & offline locks)",
    ),
    CO_GEN_SPLIT(
        wireValue = "cogen_privacy_split",
        displayLabel = "Co-Gen Split",
        description = "Private+Freshness split: minimal public fact in cloud, private synthesis on-device",
    ),
    OFFLINE_FIRST_RECONCILE(
        wireValue = "offline_first_reconcile",
        displayLabel = "Offline-First",
        description = "Instant local draft with {{check}} slots, privacy firewall, and online diff reconcile",
    ),
    ;

    companion object {
        val DEFAULT: RoutingStrategy = V1_STATIC_ML

        fun fromWireValue(value: String): RoutingStrategy? =
            entries.firstOrNull { it.wireValue == value }
    }
}
