plugins {
    id("com.android.application") version "8.9.1"
    id("org.jetbrains.kotlin.android") version "2.0.21"
}

val weights = listOf(
    "sam3.onnx", "yolo/world.onnx",
    "vision_encoder_q4.onnx_data", "prompt_encoder_mask_decoder.onnx",
    "prompt_encoder_mask_decoder.onnx_data",
)
val cache = file(providers.gradleProperty("modelDir").getOrElse(
    System.getProperty("user.home") + "/.cache/pocket-scanner/neural-frames"
))
val stageModels by tasks.registering(Sync::class) {
    from(cache) { include(weights) }
    from("labels.txt")
    from("export_world.py") { into("source") }
    into(layout.buildDirectory.dir("models"))
    doFirst {
        weights.forEach { check(cache.resolve(it).isFile) { "Run tools.neural_frames.prepare first: $it" } }
    }
}
android {
    namespace = "com.pocketscanner.lab"
    compileSdk = 35
    defaultConfig {
        applicationId = "com.pocketscanner.lab"
        minSdk = 28
        targetSdk = 35
        versionCode = 1
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    sourceSets["main"].assets.srcDir(layout.buildDirectory.dir("models"))
    tasks.named("preBuild") { dependsOn(stageModels) }
    androidResources { noCompress += listOf("onnx", "onnx_data") }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}
dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2")
    androidTestImplementation("androidx.test:runner:1.7.0")
    androidTestImplementation("androidx.test.ext:junit:1.3.0")
}
