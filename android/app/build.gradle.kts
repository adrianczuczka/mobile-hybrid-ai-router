import org.gradle.api.DefaultTask
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.FileSystemOperations
import org.gradle.api.tasks.InputFiles
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import javax.inject.Inject

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.serialization)
    alias(libs.plugins.kotlin.compose)
}

abstract class SyncRouterModelAssetsTask : DefaultTask() {
    @get:Inject
    abstract val fs: FileSystemOperations

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.NAME_ONLY)
    abstract val artifactFiles: ConfigurableFileCollection

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun syncArtifacts() {
        val expectedNames = setOf(
            "router_model_v1.json",
            "pii_rules_v1.json",
            "policy_defaults_v1.json",
            "pricing_v1.json",
        )
        val resolved = artifactFiles.files
        val missing = expectedNames - resolved.filter { it.isFile }.map { it.name }.toSet()
        require(missing.isEmpty()) {
            "Missing required shared/router_model JSON artifact(s): $missing"
        }
        val extra = resolved.map { it.name }.toSet() - expectedNames
        require(extra.isEmpty()) {
            "Unexpected artifact(s) passed to SyncRouterModelAssetsTask: $extra"
        }
        val dstRoot = outputDir.get().asFile
        fs.sync {
            into(dstRoot)
            into("router_model") {
                from(artifactFiles)
            }
        }
    }
}

abstract class SyncV3BalancedModelAssetsTask : DefaultTask() {
    @get:Inject
    abstract val fs: FileSystemOperations

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.NAME_ONLY)
    abstract val artifactFiles: ConfigurableFileCollection

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun syncArtifacts() {
        val expectedNames = setOf("router_model_v2_balanced.json")
        val resolved = artifactFiles.files
        val missing = expectedNames - resolved.filter { it.isFile }.map { it.name }.toSet()
        require(missing.isEmpty()) {
            "Missing required shared/router_model v3 JSON artifact(s): $missing"
        }
        val extra = resolved.map { it.name }.toSet() - expectedNames
        require(extra.isEmpty()) {
            "Unexpected artifact(s) passed to SyncV3BalancedModelAssetsTask: $extra"
        }
        val dstRoot = outputDir.get().asFile
        fs.sync {
            into(dstRoot)
            into("router_model_v3") {
                from(artifactFiles)
            }
        }
    }
}

abstract class SyncOfflineFirstAssetsTask : DefaultTask() {
    @get:Inject
    abstract val fs: FileSystemOperations

    @get:InputFiles
    @get:PathSensitive(PathSensitivity.NAME_ONLY)
    abstract val artifactFiles: ConfigurableFileCollection

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @TaskAction
    fun syncArtifacts() {
        val expectedNames = setOf("v12_grpo_q4km_calibrator.json")
        val resolved = artifactFiles.files
        val missing = expectedNames - resolved.filter { it.isFile }.map { it.name }.toSet()
        require(missing.isEmpty()) {
            "Missing required shared/offline_first JSON artifact(s): $missing"
        }
        val extra = resolved.map { it.name }.toSet() - expectedNames
        require(extra.isEmpty()) {
            "Unexpected artifact(s) passed to SyncOfflineFirstAssetsTask: $extra"
        }
        val dstRoot = outputDir.get().asFile
        fs.sync {
            into(dstRoot)
            into("offline_first") {
                from(artifactFiles)
            }
        }
    }
}

android {
    namespace = "com.hybridai.router.app"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "com.hybridai.router.app"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"
    }

    buildTypes {
        val debugDiagToken = (
            project.findProperty("DIAGNOSTICS_GIST_TOKEN")?.toString()
                ?: System.getenv("DIAGNOSTICS_GIST_TOKEN")
                ?: ""
            ).trim().replace("\\", "\\\\").replace("\"", "\\\"")
        val debugDiagGistId = (
            project.findProperty("DIAGNOSTICS_GIST_ID")?.toString()
                ?: System.getenv("DIAGNOSTICS_GIST_ID")
                ?: ""
            ).trim().replace("\\", "\\\\").replace("\"", "\\\"")
        debug {
            buildConfigField("String", "DEFAULT_BACKEND_URL", "\"http://10.0.2.2:8000\"")
            buildConfigField("boolean", "ALLOW_LOOPBACK_HTTP", "true")
            buildConfigField("String", "DEFAULT_DIAGNOSTICS_GIST_TOKEN", "\"$debugDiagToken\"")
            buildConfigField("String", "DEFAULT_DIAGNOSTICS_GIST_ID", "\"$debugDiagGistId\"")
        }
        release {
            isMinifyEnabled = false
            buildConfigField("String", "DEFAULT_BACKEND_URL", "\"https://api.example.invalid\"")
            buildConfigField("boolean", "ALLOW_LOOPBACK_HTTP", "false")
            buildConfigField("String", "DEFAULT_DIAGNOSTICS_GIST_TOKEN", "\"\"")
            buildConfigField("String", "DEFAULT_DIAGNOSTICS_GIST_ID", "\"\"")
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }

    testOptions {
        unitTests {
            isIncludeAndroidResources = true
            all {
                it.systemProperty(
                    "robolectric.dependency.repo.url",
                    "https://maven-central.storage-download.googleapis.com/maven2",
                )
                it.systemProperty("robolectric.dependency.repo.id", "gcsMavenCentral")
            }
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

val sharedRouterModelDir = rootProject.layout.projectDirectory.dir("../shared/router_model")
val sharedOfflineFirstDir = rootProject.layout.projectDirectory.dir("../shared/offline_first")
val routerArtifactFileNames = listOf(
    "router_model_v1.json",
    "pii_rules_v1.json",
    "policy_defaults_v1.json",
    "pricing_v1.json",
)

androidComponents {
    onVariants { variant ->
        val capName = variant.name.replaceFirstChar { it.uppercaseChar() }
        val syncTask = tasks.register<SyncRouterModelAssetsTask>(
            "sync${capName}RouterModelAssets",
        ) {
            group = "build"
            description = "Syncs the 4 shared/router_model JSON artifacts into generated ${variant.name} assets."
            artifactFiles.from(routerArtifactFileNames.map { sharedRouterModelDir.file(it) })
        }
        variant.sources.assets?.addGeneratedSourceDirectory(
            syncTask,
            SyncRouterModelAssetsTask::outputDir,
        )

        val syncV3Task = tasks.register<SyncV3BalancedModelAssetsTask>(
            "sync${capName}V3BalancedModelAssets",
        ) {
            group = "build"
            description = "Syncs shared/router_model/router_model_v2_balanced.json into generated ${variant.name} assets."
            artifactFiles.from(sharedRouterModelDir.file("router_model_v2_balanced.json"))
        }
        variant.sources.assets?.addGeneratedSourceDirectory(
            syncV3Task,
            SyncV3BalancedModelAssetsTask::outputDir,
        )

        val syncOfflineFirstTask = tasks.register<SyncOfflineFirstAssetsTask>(
            "sync${capName}OfflineFirstAssets",
        ) {
            group = "build"
            description = "Syncs shared/offline_first/v12_grpo_q4km_calibrator.json into generated ${variant.name} assets."
            artifactFiles.from(sharedOfflineFirstDir.file("v12_grpo_q4km_calibrator.json"))
        }
        variant.sources.assets?.addGeneratedSourceDirectory(
            syncOfflineFirstTask,
            SyncOfflineFirstAssetsTask::outputDir,
        )
    }
}

dependencies {
    implementation(project(":router-core"))
    implementation(project(":offline-first-core"))
    implementation(project(":telemetry"))
    implementation(project(":ondevice-llm"))

    implementation(libs.androidx.core.ktx)
    implementation(libs.kotlinx.coroutines.core)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.okhttp)
    implementation(libs.okhttp.sse)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.work.runtime.ktx)

    debugImplementation(libs.androidx.compose.ui.tooling)

    testImplementation(libs.junit4)
    testImplementation(libs.robolectric)
    testImplementation(libs.androidx.test.core.ktx)
    testImplementation(libs.kotlinx.coroutines.test)
    testImplementation(libs.okhttp.mockwebserver)
    testImplementation(libs.androidx.work.testing)
}
