# Android App Playbook (Baymax)

## Local Toolchain
- **JDK:** `~/.local/jdks/jdk-17/bin/java` (JDK 21 at `~/.local/jdks/jdk-21`).
- **SDK:** `~/Android/Sdk` (`android-34..36`, `build-tools 34..36`, `adb`).
- **Gradle:** `~/.local/bin/gradle` (8.7). Never use `sudo dnf install gradle` or download a zip into `gradle-wrapper.jar`; run `gradle wrapper --gradle-version 8.7`.

## Minimal Gradle 8.7 + Kotlin 2.0.21 + Compose Stack (copy verbatim)

### `settings.gradle.kts`
```kotlin
pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories { google(); mavenCentral() }
}
rootProject.name = "AppName"
include(":app")
```

### `build.gradle.kts` (root)
```kotlin
plugins {
    id("com.android.application") version "8.5.2" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.0.21" apply false
    id("com.google.devtools.ksp") version "2.0.21-1.0.28" apply false
}
```

### `gradle.properties` (`#` comments only, no `android.enableR8`)
```properties
org.gradle.jvmargs=-Xmx2048m -XX:MaxMetaspaceSize=512m
android.useAndroidX=true
kotlin.code.style=official
```

### `local.properties` (no `ndk.dir`)
```properties
sdk.dir=$HOME/Android/Sdk
```

### `app/build.gradle.kts` (Kotlin DSL)
```kotlin
plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.google.devtools.ksp")
}
android {
    namespace = "com.baymax.app"
    compileSdk = 35
    defaultConfig { applicationId = "com.baymax.app"; minSdk = 26; targetSdk = 35; versionCode = 1; versionName = "1.0" }
    buildTypes { release { isMinifyEnabled = false } }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17" }
    buildFeatures { compose = true }
}
dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.09.00"))
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-compose:1.9.2")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.6")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.room:room-runtime:2.6.1")
    implementation("androidx.room:room-ktx:2.6.1")
    ksp("androidx.room:room-compiler:2.6.1")
}
```

## Anti-Bug Rules
- **Manifest:** No `package="..."`; use `android:theme="@android:style/Theme.Material.Light.NoActionBar"`; no `@mipmap/ic_launcher` unless created; `android:exported="true"` on launcher.
- **Deps:** No Groovy `minifyEnabled`, `$kotlin_version`, or fake coords (`material:5.2.0`, `compose-runtime`, `material3-window-size`, `compose-test`).
- **Room:** `@Dao` returns `Unit` (not `: Void`), `Long`, `Int`, or `Flow<T>`. Use `@Database(entities=[...], version=1, exportSchema=false) abstract class AppDb : RoomDatabase()`.
- **Theme:** Use `Build.VERSION_CODES.S`, `dynamicDarkColorScheme`/`dynamicLightColorScheme`, `MaterialTheme(colorScheme=..., content=...)`. Never `VANILLA`, `DarkColorScheme`, `DynamicColor`, `WindowState`, `LocalWindowContext`, `color=`, or `onSuccess=`.
- **Compose:** `Row(horizontalArrangement=...)`, `Column(verticalArrangement=...)`, `OutlinedTextField(label={ Text("...") })`, pass `modifier: Modifier=Modifier` instead of `Modifier.weight(1f)` outside `RowScope`/`ColumnScope`; prefix comments with `//`.

## Build & Verify
```bash
export JAVA_HOME="$HOME/.local/jdks/jdk-17" ANDROID_HOME="$HOME/Android/Sdk"
gradle wrapper --gradle-version 8.7 && ./gradlew assembleDebug --no-daemon --console=plain
```
