pluginManagement {
    repositories {
        google()
        maven("https://maven-central.storage-download.googleapis.com/maven2/")
        gradlePluginPortal()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        maven("https://maven-central.storage-download.googleapis.com/maven2/")
        mavenCentral()
    }
}

rootProject.name = "mobile-hybrid-ai-router"
include(":router-core")
include(":offline-first-core")
include(":telemetry")
include(":ondevice-llm")
if (file("app/build.gradle.kts").exists()) {
    include(":app")
}
