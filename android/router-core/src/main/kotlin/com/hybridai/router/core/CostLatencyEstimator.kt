package com.hybridai.router.core

class CostLatencyEstimator(val pricing: PricingArtifact) {

    fun computeLlmCostUsd(
        modelId: String?,
        promptTokens: Int,
        completionTokens: Int,
    ): Double = computeLlmCostUsd(
        modelId = modelId,
        promptTokens = promptTokens.toLong(),
        completionTokens = completionTokens.toLong(),
    )

    fun computeLlmCostUsd(
        modelId: String?,
        promptTokens: Long,
        completionTokens: Long,
    ): Double {
        val inTok = maxOf(0L, promptTokens)
        val outTok = maxOf(0L, completionTokens)
        val resolvedId = modelId?.takeIf { it.isNotEmpty() } ?: pricing.defaultCloudModel
        val spec = pricing.llmModels[resolvedId]
        val inRate: Double
        val outRate: Double
        if (spec != null) {
            if (spec.deployment == "local") {
                return 0.0
            }
            inRate = spec.inputPer1mUsd
            outRate = spec.outputPer1mUsd
        } else {
            inRate = pricing.fallbackCloudRates.inputPer1mUsd
            outRate = pricing.fallbackCloudRates.outputPer1mUsd
        }
        return (inTok.toDouble() * inRate + outTok.toDouble() * outRate) / 1_000_000.0
    }

    fun computeSearchCostUsd(providerId: String?, numQueries: Int): Double {
        val queries = maxOf(0, numQueries)
        if (queries == 0) return 0.0
        val resolvedProvider = providerId?.takeIf { it.isNotEmpty() } ?: pricing.defaultSearchProvider
        val spec = pricing.searchProviders[resolvedProvider] ?: return 0.0
        return queries.toDouble() * spec.costPerQueryUsd
    }

    fun estimateForDecision(
        target: RoutingTarget,
        estimatedInputTokens: Int,
        pCloud: Double,
        cloudModelId: String? = null,
        searchProviderId: String? = null,
    ): CostEstimate {
        var resolvedModel = cloudModelId?.takeIf { it.isNotEmpty() } ?: pricing.defaultCloudModel
        if (resolvedModel !in pricing.llmModels) {
            resolvedModel = pricing.defaultCloudModel
        }

        val assumptions = pricing.preflightAssumptions
        val cloudInTokens = maxOf(0L, estimatedInputTokens.toLong()) +
            maxOf(0L, assumptions.assumedCloudContextOverheadTokens.toLong())
        val cloudLlmCost = computeLlmCostUsd(
            modelId = resolvedModel,
            promptTokens = cloudInTokens,
            completionTokens = assumptions.assumedCloudOutputTokens.toLong(),
        )
        val cloudSearchCost = computeSearchCostUsd(
            providerId = searchProviderId?.takeIf { it.isNotEmpty() } ?: pricing.defaultSearchProvider,
            numQueries = assumptions.assumedCloudSearchQueries,
        )
        val cloudTotal = cloudLlmCost + cloudSearchCost

        val expected = when (target) {
            RoutingTarget.CLOUD -> cloudTotal
            RoutingTarget.LOCAL_THEN_CASCADE -> pCloud.coerceIn(0.0, 1.0) * cloudTotal
            else -> 0.0
        }

        return CostEstimate(
            localEstimatedCostUsd = 0.0,
            cloudEstimatedCostUsd = cloudTotal,
            expectedCostUsd = expected,
            pricingModelId = resolvedModel,
        )
    }
}
