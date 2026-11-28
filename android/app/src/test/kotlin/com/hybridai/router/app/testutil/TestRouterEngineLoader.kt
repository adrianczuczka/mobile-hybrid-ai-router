package com.hybridai.router.app.testutil

import com.hybridai.router.core.HybridRouterEngine
import java.io.File

/**
 * Loads the real trained [HybridRouterEngine] from `shared/router_model/` with SHA-256 verification
 * once per JVM test process so `:app` unit tests exercise the authentic ML router, PII detector,
 * 7-level policy engine, and cascade evaluator.
 */
object TestRouterEngineLoader {

    val engine: HybridRouterEngine by lazy {
        val dir = locateSharedRouterModelDir()
        HybridRouterEngine.fromDirectory(artifactsDir = dir, verifySha256 = true)
    }

    private fun locateSharedRouterModelDir(): File {
        val candidates = listOf(
            File("../shared/router_model"),
            File("../../shared/router_model"),
            File("shared/router_model"),
        )
        return candidates.firstOrNull { File(it, "router_model_v1.json").isFile }
            ?: error("Could not locate shared/router_model/ from cwd=${File(".").absolutePath}")
    }
}
