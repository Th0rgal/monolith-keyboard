plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "md.th0rgal.monolithkeyboard"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "md.th0rgal.monolithkeyboard"
        minSdk = 31
        targetSdk = 35
        versionCode = 20
        versionName = "0.2.18"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_STL=c++_shared",
                    "-DMONOLITH_BUILD_TESTS=OFF",
                    "-DCMAKE_BUILD_TYPE=Release"
                )
                cppFlags += listOf("-std=c++17", "-O3", "-march=armv8.2-a+dotprod")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("../../engine/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Uses debug keystore by default unless a release keystore is supplied via env vars
            signingConfig = signingConfigs.getByName("debug")
        }
        create("canary") {
            initWith(getByName("debug"))
            applicationIdSuffix = ".canary"
            versionNameSuffix = "-canary"
            matchingFallbacks += listOf("debug")
        }
    }

    val bundleModelDir = providers.gradleProperty("monolith.bundleModelDir").orNull
    if (!bundleModelDir.isNullOrBlank()) {
        sourceSets.getByName("main").assets.srcDir(file(bundleModelDir))
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    androidResources {
        // Keep .linfer v2 weight packs and binary lexicon uncompressed in APK
        noCompress += listOf("linfer", "bin")
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.autofill:autofill:1.1.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    testImplementation("junit:junit:4.13.2")
}
