plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "pt.roundwatch.app"
    compileSdk = 36

    defaultConfig {
        applicationId = "pt.roundwatch.app"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
    }
    buildFeatures {
        viewBinding = true
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.appcompat)
    implementation(libs.material)
    testImplementation(libs.junit)
    testImplementation(libs.org.json) // android.jar only has org.json stubs in unit tests
}
