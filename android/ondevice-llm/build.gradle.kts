import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.library)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.serialization)
}

val requestedTasks = gradle.startParameter.taskNames
val pureJvmOnlyInvocation = requestedTasks.isNotEmpty() && requestedTasks.all { task ->
    task.startsWith(":offline-first-core:") || task.startsWith(":router-core:")
}
val enableLlamaJni = (project.findProperty("enableLlamaJni")?.toString()?.toBooleanStrictOrNull() ?: true) &&
    !pureJvmOnlyInvocation

val resolvedLlamaCppDir: File? = if (enableLlamaJni) {
    val explicitPath = project.findProperty("LLAMA_CPP_DIR")?.toString()
        ?: System.getenv("LLAMA_CPP_DIR")
    val targetDir = if (!explicitPath.isNullOrBlank()) {
        file(explicitPath)
    } else {
        rootProject.file("third_party/llama.cpp")
    }
    if (!File(targetDir, "CMakeLists.txt").isFile) {
        val setupScript = rootProject.file("../scripts/setup_llama_cpp.sh")
        if (setupScript.isFile) {
            logger.lifecycle("Auto-syncing pinned llama.cpp into ${targetDir.absolutePath}...")
            val proc = ProcessBuilder("bash", setupScript.absolutePath, targetDir.absolutePath)
                .directory(rootProject.projectDir.parentFile)
                .inheritIO()
                .start()
            val exitCode = proc.waitFor()
            if (exitCode != 0) {
                throw GradleException(
                    "Failed to auto-sync pinned llama.cpp (exit $exitCode). " +
                        "Run ./scripts/setup_llama_cpp.sh or build with -PenableLlamaJni=false.",
                )
            }
        }
    }
    targetDir.takeIf { File(it, "CMakeLists.txt").isFile }
} else {
    null
}

android {
    namespace = "com.hybridai.router.ondevice"
    compileSdk = 35
    buildToolsVersion = "35.0.0"

    defaultConfig {
        minSdk = 24
        if (resolvedLlamaCppDir != null) {
            ndk {
                abiFilters += listOf("arm64-v8a", "x86_64")
            }
            externalNativeBuild {
                cmake {
                    cFlags += listOf("-O3", "-DNDEBUG")
                    cppFlags += listOf("-std=c++17", "-O3", "-DNDEBUG")
                    arguments += listOf(
                        "-DCMAKE_BUILD_TYPE=Release",
                        "-DLLAMA_CPP_DIR=${resolvedLlamaCppDir.absolutePath}",
                    )
                    val enableVulkan = project.findProperty("enableLlamaVulkan")?.toString()?.toBooleanStrictOrNull() ?: true
                    if (enableVulkan) {
                        val vulkanIncludeDir = rootProject.file("third_party/vulkan-headers/include")
                        if (File(vulkanIncludeDir, "vulkan/vulkan.hpp").isFile) {
                            arguments += "-DENABLE_LLAMA_VULKAN=ON"
                            arguments += "-DVULKAN_HEADERS_INCLUDE_DIR=${vulkanIncludeDir.absolutePath}"
                        } else {
                            logger.lifecycle("Vulkan-Hpp headers not found at ${vulkanIncludeDir.absolutePath}; building CPU-only JNI.")
                        }
                    }
                }
            }
        }
    }

    if (resolvedLlamaCppDir != null) {
        externalNativeBuild {
            cmake {
                path = file("src/main/cpp/CMakeLists.txt")
                version = "3.22.1"
            }
        }
    }

    lint {
        targetSdk = 35
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    testOptions {
        targetSdk = 35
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

dependencies {
    api(project(":router-core"))
    implementation(libs.litertlm.android)
    implementation(libs.okhttp)
    implementation(libs.kotlinx.coroutines.core)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)

    testImplementation(libs.junit4)
    testImplementation(libs.robolectric)
    testImplementation(libs.androidx.test.core.ktx)
    testImplementation(libs.kotlinx.coroutines.test)
    testImplementation(libs.okhttp.mockwebserver)
}
