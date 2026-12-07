package com.hybridai.router.core

import java.io.File

class HybridRouterEngine(
    val model: RouterModelArtifact,
    val piiRules: PiiRulesArtifact,
    val policyDefaults: PolicyDefaultsArtifact,
    val pricing: PricingArtifact,
) {
    val classifier: MlRouterClassifier = MlRouterClassifier(model)
    val piiDetector: PiiDetector = PiiDetector(piiRules)
    val costEstimator: CostLatencyEstimator = CostLatencyEstimator(pricing)
    val policyEngine: RoutingPolicyEngine = RoutingPolicyEngine(
        classifier = classifier,
        piiDetector = piiDetector,
        policy = policyDefaults,
        costEstimator = costEstimator,
    )
    val cascadeEvaluator: CascadeEvaluator = CascadeEvaluator(policyDefaults)
    val utilityRouter: ExpectedUtilityRouter = ExpectedUtilityRouter(
        classifier = classifier,
        piiDetector = piiDetector,
        policy = policyDefaults,
        costEstimator = costEstimator,
        modelThresholds = model.thresholds,
    )

    fun scanPii(query: String): PiiScanResult = piiDetector.scan(query)

    fun classify(query: String, topK: Int = 8): MlPrediction = classifier.predict(query, topK = topK)

    fun route(
        query: String,
        privacyMode: PrivacyMode? = null,
        deviceContext: DeviceContext? = null,
        enableCascade: Boolean? = null,
        requestId: String? = null,
        topK: Int = 8,
        tauLowOverride: Double? = null,
        tauHighOverride: Double? = null,
        binaryTauOverride: Double? = null,
    ): RouteDecision = policyEngine.route(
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

    /** Additive v2 opt-in entry point for F23 Expected-Utility Bayes routing. */
    fun routeWithUtility(
        query: String,
        privacyMode: PrivacyMode? = null,
        deviceContext: DeviceContext? = null,
        enableCascade: Boolean? = null,
        requestId: String? = null,
        topK: Int = 8,
        preset: UtilityPreset? = null,
        lambdaCost: Double? = null,
        lambdaLatency: Double? = null,
        lambdaDevice: Double? = null,
        gammaCascade: Double? = null,
        earlyAbortEnabled: Boolean = true,
        cloudModelId: String? = null,
        searchProviderId: String? = null,
        utilityConfig: UtilityPolicyConfig? = null,
    ): UtilityRouteDecision = utilityRouter.route(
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
        cloudModelId = cloudModelId,
        searchProviderId = searchProviderId,
        utilityConfig = utilityConfig,
    )

    /** Additive v2 entry point for F24 3-tier cloud execution recommendation. */
    fun recommendCloudExecutionMode(
        decision: RouteDecision,
        isCascadeEscalation: Boolean = false,
        isUserDeepen: Boolean = false,
    ): CloudExecutionMode = com.hybridai.router.core.recommendCloudExecutionMode(
        decision = decision,
        isCascadeEscalation = isCascadeEscalation,
        isUserDeepen = isUserDeepen,
    )

    /** Additive v2 factory creating a stateful F25 [StreamingCascadeMonitor]. */
    fun createStreamingCascadeMonitor(
        prompt: String,
        routeDecision: RouteDecision,
        hopCount: Int = 0,
        streamingConfig: StreamingCascadeConfig? = null,
    ): StreamingCascadeMonitor = StreamingCascadeMonitor(
        policy = policyDefaults,
        prompt = prompt,
        exAntePCloud = routeDecision.mlPrediction?.pCloud ?: 0.0,
        cloudAllowed = routeDecision.cloudAllowed,
        hopCount = hopCount,
        streamingConfig = streamingConfig,
        cascadeEvaluator = cascadeEvaluator,
    )

    fun evaluateCascade(
        prompt: String,
        localResponse: String,
        routeDecision: RouteDecision,
        hopCount: Int = 0,
        meanTokenLogprob: Double? = null,
    ): CascadeDecision = cascadeEvaluator.evaluate(
        prompt = prompt,
        localResponse = localResponse,
        routeDecision = routeDecision,
        hopCount = hopCount,
        meanTokenLogprob = meanTokenLogprob,
    )

    companion object {
        fun fromDirectory(
            artifactsDir: File? = null,
            verifySha256: Boolean = true,
        ): HybridRouterEngine {
            val base = ModelLoader.resolveArtifactsDir(artifactsDir)
            val model = ModelLoader.loadRouterModel(File(base, ModelLoader.MODEL_FILENAME), verifySha256 = verifySha256)
            val piiRules = ModelLoader.loadPiiRules(File(base, ModelLoader.PII_RULES_FILENAME))
            val policyDefaults = ModelLoader.loadPolicyDefaults(File(base, ModelLoader.POLICY_DEFAULTS_FILENAME))
            val pricing = ModelLoader.loadPricing(File(base, ModelLoader.PRICING_FILENAME))
            return HybridRouterEngine(
                model = model,
                piiRules = piiRules,
                policyDefaults = policyDefaults,
                pricing = pricing,
            )
        }

        fun fromJsonTexts(
            modelJson: String,
            piiRulesJson: String,
            policyDefaultsJson: String,
            pricingJson: String,
            verifySha256: Boolean = true,
        ): HybridRouterEngine = HybridRouterEngine(
            model = ModelLoader.loadRouterModelFromJsonText(modelJson, verifySha256 = verifySha256),
            piiRules = ModelLoader.loadPiiRulesFromJsonText(piiRulesJson),
            policyDefaults = ModelLoader.loadPolicyDefaultsFromJsonText(policyDefaultsJson),
            pricing = ModelLoader.loadPricingFromJsonText(pricingJson),
        )

        fun default(): HybridRouterEngine = fromDirectory(null)
    }
}
