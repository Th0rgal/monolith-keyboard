package md.th0rgal.monolithkeyboard.ime

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager

/**
 * Crisp Taptic-Engine-style haptics using Android API 30+ VibrationEffect.Composition
 * PRIMITIVE_CLICK / PRIMITIVE_LOW_TICK on the Razr 60 Ultra linear X-axis motor.
 */
class HapticFeedback(context: Context) {
    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        (context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager)?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }

    private val supportsPrimitiveClick: Boolean = vibrator?.areAllPrimitivesSupported(
        VibrationEffect.Composition.PRIMITIVE_CLICK
    ) == true

    private val supportsLowTick: Boolean = vibrator?.areAllPrimitivesSupported(
        VibrationEffect.Composition.PRIMITIVE_LOW_TICK
    ) == true

    @Volatile var enabled: Boolean = true
    @Volatile var strength: Float = 0.45f  // 0.0f .. 1.0f

    enum class Kind {
        LETTER,
        SPACE_OR_ENTER,
        BACKSPACE,
        ACCENT_POPUP,
        TRACKPAD_TICK
    }

    fun trigger(kind: Kind) {
        if (!enabled || strength <= 0.01f) return
        val vib = vibrator ?: return
        if (!vib.hasVibrator()) return

        val effect = when {
            kind == Kind.TRACKPAD_TICK && supportsLowTick -> {
                VibrationEffect.startComposition()
                    .addPrimitive(VibrationEffect.Composition.PRIMITIVE_LOW_TICK, (strength * 0.65f).coerceIn(0.1f, 1f))
                    .compose()
            }
            supportsPrimitiveClick -> {
                val mult = when (kind) {
                    Kind.LETTER -> 0.85f
                    Kind.SPACE_OR_ENTER -> 1.05f
                    Kind.BACKSPACE -> 0.72f
                    Kind.ACCENT_POPUP -> 1.15f
                    Kind.TRACKPAD_TICK -> 0.55f
                }
                VibrationEffect.startComposition()
                    .addPrimitive(VibrationEffect.Composition.PRIMITIVE_CLICK, (strength * mult).coerceIn(0.12f, 1f))
                    .compose()
            }
            else -> {
                val predefined = if (kind == Kind.ACCENT_POPUP) {
                    VibrationEffect.EFFECT_CLICK
                } else {
                    VibrationEffect.EFFECT_TICK
                }
                VibrationEffect.createPredefined(predefined)
            }
        }
        try {
            vib.vibrate(effect)
        } catch (_: Exception) {
        }
    }
}
