package md.th0rgal.monolithkeyboard.telemetry

import android.os.PowerManager
import android.text.InputType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class LocalPersonalizationPrivacyTest {

    private fun resolveAppRoot(): File {
        val cwd = File(System.getProperty("user.dir") ?: ".").canonicalFile
        return when {
            File(cwd, "src/main/AndroidManifest.xml").isFile -> cwd
            File(cwd, "app/src/main/AndroidManifest.xml").isFile -> File(cwd, "app")
            File(cwd, "c0/android/app/src/main/AndroidManifest.xml").isFile -> File(cwd, "c0/android/app")
            else -> error("Cannot locate android/app root from $cwd")
        }
    }

    @Test
    fun enforcesZeroNetworkPermissionsAndZeroNetworkApisInRuntimeSources() {
        val appRoot = resolveAppRoot()
        val manifest = File(appRoot, "src/main/AndroidManifest.xml").readText()

        // Both INTERNET and ACCESS_NETWORK_STATE must be stripped via tools:node="remove"
        assertTrue(
            "INTERNET must be explicitly stripped",
            Regex("""<uses-permission[^>]*android\.permission\.INTERNET[^>]*tools:node="remove"""").containsMatchIn(manifest)
        )
        assertTrue(
            "ACCESS_NETWORK_STATE must be explicitly stripped",
            Regex("""<uses-permission[^>]*android\.permission\.ACCESS_NETWORK_STATE[^>]*tools:node="remove"""").containsMatchIn(manifest)
        )
        assertTrue(
            "Offline JobService must be bound to BIND_JOB_SERVICE",
            manifest.contains("LocalPersonalizationJobService") &&
                manifest.contains("android.permission.BIND_JOB_SERVICE")
        )

        val forbiddenPatterns = listOf(
            "HttpURLConnection",
            "HttpsURLConnection",
            "java.net.Socket",
            "java.net.URL(",
            "okhttp3",
            "retrofit2",
            "memory.thomas.md",
            "SparkSyncWorker",
            "sys/socket.h",
            "netdb.h",
            ".gguf"
        )

        val ktSources = File(appRoot, "src/main/java").walkTopDown()
            .filter { it.isFile && it.extension == "kt" }
            .toList()
        assertTrue("Expected Kotlin sources", ktSources.isNotEmpty())
        for (f in ktSources) {
            val content = f.readText()
            for (pat in forbiddenPatterns) {
                assertFalse("Forbidden network/legacy token '$pat' found in ${f.name}", content.contains(pat))
            }
        }

        val engineSrcDir = File(appRoot, "../../engine/src").canonicalFile
        val cppSources = engineSrcDir.walkTopDown()
            .filter { it.isFile && (it.extension == "cpp" || it.extension == "h") }
            .toList()
        assertTrue("Expected C++ engine sources", cppSources.isNotEmpty())
        for (f in cppSources) {
            val content = f.readText()
            for (pat in forbiddenPatterns) {
                assertFalse("Forbidden network/legacy token '$pat' found in ${f.name}", content.contains(pat))
            }
        }
    }

    @Test
    fun blocksAuthenticatorVaultAndOtpPackages() {
        assertFalse(PrivacyGuard.isSafeEditorFields("com.google.android.apps.authenticator2", InputType.TYPE_CLASS_TEXT, 0))
        assertFalse(PrivacyGuard.isSafeEditorFields("com.beemdevelopment.aegis", InputType.TYPE_CLASS_TEXT, 0))
        assertFalse(PrivacyGuard.isSafeEditorFields("com.authy.authy", InputType.TYPE_CLASS_TEXT, 0))
        assertFalse(PrivacyGuard.isSafeEditorFields("io.myvault.secrets", InputType.TYPE_CLASS_TEXT, 0))
        assertFalse(PrivacyGuard.isSafeEditorFields("app.totp.client", InputType.TYPE_CLASS_TEXT, 0))
    }

    @Test
    fun filtersSensitiveWordsAndSanitizesContext() {
        assertFalse(PrivacyGuard.isSafeWordForLearning("482910"))
        assertFalse(PrivacyGuard.isSafeWordForLearning("pin42"))
        assertFalse(PrivacyGuard.isSafeWordForLearning("thomas@thomas.md"))
        assertFalse(PrivacyGuard.isSafeWordForLearning("https://thomas.md"))
        assertFalse(PrivacyGuard.isSafeWordForLearning("sk_live_token"))
        assertFalse(PrivacyGuard.isSafeWordForLearning("RECOVERYKEY"))
        assertFalse(PrivacyGuard.isSafeWordForLearning("mySecretKey"))

        assertTrue(PrivacyGuard.isSafeWordForLearning("omarch"))
        assertTrue(PrivacyGuard.isSafeWordForLearning("d'omarchnix"))
        assertTrue(PrivacyGuard.isSafeWordForLearning("français"))
        assertTrue(PrivacyGuard.isSafeWordForLearning("SideSystem"))

        val dirtyContext = "mon code 482910 pour thomas@thomas.md sur https://orb.sh est prêt "
        val scrubbed = PrivacyGuard.sanitizeContextForLocalStore(dirtyContext)
        assertFalse(scrubbed.contains("482910"))
        assertFalse(scrubbed.contains("thomas@thomas.md"))
        assertFalse(scrubbed.contains("https://"))
        assertTrue(scrubbed.contains("mon code pour sur est prêt "))
    }

    @Test
    fun abortsImmediatelyOnOptOutUnplugUserActivityOrHeat() {
        // Ready when opted-in, charging, idle, cool, and IME inactive
        assertEquals(
            PersonalizationAbortCode.NONE,
            PersonalizationSafetyPolicy.evaluate(
                optInEnabled = true,
                isCharging = true,
                isScreenInteractive = false,
                isImeInputActive = false,
                thermalStatus = PowerManager.THERMAL_STATUS_NONE,
                batteryTempTenthsC = 310,
                requireScreenIdle = true
            )
        )
        // Opt-in disabled -> abort
        assertEquals(
            PersonalizationAbortCode.OPT_IN_DISABLED,
            PersonalizationSafetyPolicy.evaluate(
                optInEnabled = false,
                isCharging = true,
                isScreenInteractive = false,
                isImeInputActive = false,
                thermalStatus = PowerManager.THERMAL_STATUS_NONE,
                batteryTempTenthsC = 310,
                requireScreenIdle = true
            )
        )
        // Unplugged -> abort
        assertEquals(
            PersonalizationAbortCode.UNPLUGGED,
            PersonalizationSafetyPolicy.evaluate(
                optInEnabled = true,
                isCharging = false,
                isScreenInteractive = false,
                isImeInputActive = false,
                thermalStatus = PowerManager.THERMAL_STATUS_NONE,
                batteryTempTenthsC = 310,
                requireScreenIdle = true
            )
        )
        // Screen interactive during idle background job -> abort
        assertEquals(
            PersonalizationAbortCode.USER_ACTIVE,
            PersonalizationSafetyPolicy.evaluate(
                optInEnabled = true,
                isCharging = true,
                isScreenInteractive = true,
                isImeInputActive = false,
                thermalStatus = PowerManager.THERMAL_STATUS_NONE,
                batteryTempTenthsC = 310,
                requireScreenIdle = true
            )
        )
        // User actively typing in IME (even during manual trigger) -> abort
        assertEquals(
            PersonalizationAbortCode.USER_ACTIVE,
            PersonalizationSafetyPolicy.evaluate(
                optInEnabled = true,
                isCharging = true,
                isScreenInteractive = true,
                isImeInputActive = true,
                thermalStatus = PowerManager.THERMAL_STATUS_NONE,
                batteryTempTenthsC = 310,
                requireScreenIdle = false
            )
        )
        // Thermal throttling >= MODERATE -> abort
        assertEquals(
            PersonalizationAbortCode.THERMAL_HIGH,
            PersonalizationSafetyPolicy.evaluate(
                optInEnabled = true,
                isCharging = true,
                isScreenInteractive = false,
                isImeInputActive = false,
                thermalStatus = PowerManager.THERMAL_STATUS_MODERATE,
                batteryTempTenthsC = 310,
                requireScreenIdle = true
            )
        )
        // Battery >= 37.5 C -> abort
        assertEquals(
            PersonalizationAbortCode.THERMAL_HIGH,
            PersonalizationSafetyPolicy.evaluate(
                optInEnabled = true,
                isCharging = true,
                isScreenInteractive = false,
                isImeInputActive = false,
                thermalStatus = PowerManager.THERMAL_STATUS_LIGHT,
                batteryTempTenthsC = 375,
                requireScreenIdle = true
            )
        )
    }
}
