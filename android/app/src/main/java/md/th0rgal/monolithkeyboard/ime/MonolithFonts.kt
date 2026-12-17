package md.th0rgal.monolithkeyboard.ime

import android.content.Context
import android.content.res.Resources
import android.graphics.Typeface
import android.graphics.fonts.Font
import android.graphics.fonts.FontFamily
import android.graphics.fonts.FontStyle
import android.graphics.fonts.SystemFonts
import androidx.annotation.FontRes
import md.th0rgal.monolithkeyboard.R
import java.io.File

/**
 * Crash-proof bundled typeface loader for Monolith Keyboard (IME, overlays, and settings UI).
 *
 * Root cause guarded against:
 * On Android 15 (including Motorola Razr 60 Ultra with custom `/product/fonts/` theme overlays),
 * Zygote preloads lazy file-backed `minikin::Font` descriptors, and `Typeface.updateThemeFont`
 * redirects `"sans-serif"` / `Typeface.DEFAULT` (as well as the default `"sans-serif"` fallback
 * chain attached by `ResourcesCompat.getFont`) to `/product/fonts/<ThemeFont>.ttf`. If that path
 * is unmounted or hidden in an isolated app UID namespace, the first `Paint` metrics or layout
 * call dereferences null inside `minikin::Font::prepareFont()` (`SIGSEGV` at `0x0`).
 *
 * `MonolithFonts` builds all app typefaces directly from APK-bundled font resources (`res/font/`),
 * appends a verified-readable stock `/system/fonts/Roboto-Regular.ttf` proportional fallback when
 * available, and anchors the tail system fallback to `"monospace"` (which only references stock
 * `/system/fonts/` and `/data/fonts/files/` symbol/emoji/script fallbacks, never OEM `"sans-serif"`
 * theme overrides).
 */
object MonolithFonts {

    /**
     * System fallback family that is never mutated by `Typeface.updateThemeFont` (which only
     * rewrites `"sans-serif"` and its weight aliases) while still carrying full AOSP symbol,
     * emoji, and international script fallback chains.
     */
    const val SAFE_SYSTEM_FALLBACK_FAMILY: String = "monospace"

    private val STOCK_PROPORTIONAL_FALLBACK_CANDIDATES = listOf(
        "/system/fonts/Roboto-Regular.ttf",
        "/system/fonts/RobotoStatic-Regular.ttf"
    )

    private data class CachedSet(
        val sansRegular: Typeface,
        val sansMedium: Typeface,
        val serifRegular: Typeface,
        val monoRegular: Typeface
    )

    @Volatile
    private var cached: CachedSet? = null

    fun sansRegular(context: Context): Typeface = ensureLoaded(context).sansRegular

    fun sansMedium(context: Context): Typeface = ensureLoaded(context).sansMedium

    fun serifRegular(context: Context): Typeface = ensureLoaded(context).serifRegular

    fun monoRegular(context: Context): Typeface = ensureLoaded(context).monoRegular

    /**
     * Pure helper (covered by JVM unit tests): returns paths of any font files that do not exist
     * or are unreadable in the current UID / mount namespace.
     */
    internal fun findUnreadableFontPaths(files: Iterable<File>): List<String> {
        val bad = ArrayList<String>()
        for (f in files) {
            val ok = try {
                f.isFile && f.canRead()
            } catch (_: Throwable) {
                false
            }
            if (!ok) {
                bad.add(f.path)
            }
        }
        return bad
    }

    /**
     * Pure helper: picks the first readable proportional fallback font file from candidate paths.
     */
    internal fun pickReadableFallbackFile(candidates: Iterable<File>): File? {
        for (f in candidates) {
            val ok = try {
                f.isFile && f.canRead() && f.length() > 0L
            } catch (_: Throwable) {
                false
            }
            if (ok) return f
        }
        return null
    }

    /**
     * True if `SystemFonts.getAvailableFonts()` exposes at least one unreadable font file in this
     * process namespace.
     */
    fun hasUnreadableSystemFont(): Boolean = try {
        val files = SystemFonts.getAvailableFonts().mapNotNull { it.file }
        findUnreadableFontPaths(files).isNotEmpty()
    } catch (_: Throwable) {
        true
    }

    private fun ensureLoaded(context: Context): CachedSet {
        cached?.let { return it }
        synchronized(this) {
            cached?.let { return it }
            val appRes = context.applicationContext?.resources ?: context.resources
            val proportionalFallback = buildStockProportionalFallback()

            val sansFamily = buildSansFamily(appRes)
            val sansReg = buildSafeTypeface(
                primary = sansFamily,
                proportionalFallback = proportionalFallback,
                weight = FontStyle.FONT_WEIGHT_NORMAL
            )
            val sansMed = buildSafeTypeface(
                primary = sansFamily,
                proportionalFallback = proportionalFallback,
                weight = FontStyle.FONT_WEIGHT_MEDIUM
            )
            val serifReg = buildSafeTypeface(
                primary = buildSingleFontFamily(appRes, R.font.michelangelus_regular, FontStyle.FONT_WEIGHT_NORMAL),
                proportionalFallback = proportionalFallback,
                weight = FontStyle.FONT_WEIGHT_NORMAL
            )
            val monoReg = buildSafeTypeface(
                primary = buildSingleFontFamily(appRes, R.font.lilex_regular, FontStyle.FONT_WEIGHT_NORMAL),
                proportionalFallback = proportionalFallback,
                weight = FontStyle.FONT_WEIGHT_NORMAL
            )

            val built = CachedSet(
                sansRegular = sansReg,
                sansMedium = sansMed,
                serifRegular = serifReg,
                monoRegular = monoReg
            )
            cached = built
            return built
        }
    }

    private fun buildSansFamily(res: Resources): FontFamily? = try {
        val reg = Font.Builder(res, R.font.ibm_plex_sans_regular)
            .setWeight(FontStyle.FONT_WEIGHT_NORMAL)
            .setSlant(FontStyle.FONT_SLANT_UPRIGHT)
            .build()
        val med = Font.Builder(res, R.font.ibm_plex_sans_medium)
            .setWeight(FontStyle.FONT_WEIGHT_MEDIUM)
            .setSlant(FontStyle.FONT_SLANT_UPRIGHT)
            .build()
        FontFamily.Builder(reg).addFont(med).build()
    } catch (_: Throwable) {
        null
    }

    private fun buildSingleFontFamily(
        res: Resources,
        @FontRes resId: Int,
        weight: Int
    ): FontFamily? = try {
        val font = Font.Builder(res, resId)
            .setWeight(weight)
            .setSlant(FontStyle.FONT_SLANT_UPRIGHT)
            .build()
        FontFamily.Builder(font).build()
    } catch (_: Throwable) {
        null
    }

    private fun buildStockProportionalFallback(): FontFamily? = try {
        val file = pickReadableFallbackFile(STOCK_PROPORTIONAL_FALLBACK_CANDIDATES.map(::File))
            ?: return null
        val font = Font.Builder(file)
            .setWeight(FontStyle.FONT_WEIGHT_NORMAL)
            .setSlant(FontStyle.FONT_SLANT_UPRIGHT)
            .build()
        FontFamily.Builder(font).build()
    } catch (_: Throwable) {
        null
    }

    private fun buildSafeTypeface(
        primary: FontFamily?,
        proportionalFallback: FontFamily?,
        weight: Int
    ): Typeface {
        try {
            val head = primary ?: proportionalFallback
            if (head != null) {
                val builder = Typeface.CustomFallbackBuilder(head)
                if (primary != null && proportionalFallback != null) {
                    builder.addCustomFallback(proportionalFallback)
                }
                return builder
                    .setStyle(FontStyle(weight, FontStyle.FONT_SLANT_UPRIGHT))
                    .setSystemFallback(SAFE_SYSTEM_FALLBACK_FAMILY)
                    .build()
            }
        } catch (_: Throwable) {
            // Fall through to Typeface.MONOSPACE, never Typeface.DEFAULT / SANS_SERIF.
        }
        return Typeface.MONOSPACE
    }
}
