package md.th0rgal.monolithkeyboard.ime

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import kotlin.math.roundToInt

/**
 * Crisp haptic feedback tuned for the Motorola Razr 60 Ultra linear X-axis motor:
 * - Uses amplitude-controlled ultra-short impulses (6..22 ms, amplitude 35..255) when
 *   supported so the strength slider produces a clear, unmistakable tactile gradient,
 *   while preserving a sharp Taptic-like snap (no muddy Android buzz).
 */
class HapticFeedback(context: Context) {
    private val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
        (context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager)?.defaultVibrator
    } else {
        @Suppress("DEPRECATION")
        context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }

    private val hasAmplitudeControl: Boolean = vibrator?.hasAmplitudeControl() == true
    private val supportsPrimitiveClick: Boolean = vibrator?.areAllPrimitivesSupported(
        VibrationEffect.Composition.PRIMITIVE_CLICK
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

        val s = strength.coerceIn(0.02f, 1.0f)
        val kindMult = when (kind) {
            Kind.LETTER -> 1.0f
            Kind.SPACE_OR_ENTER -> 1.15f
            Kind.BACKSPACE -> 0.85f
            Kind.ACCENT_POPUP -> 1.25f
            Kind.TRACKPAD_TICK -> 0.65f
        }

        val effect = when {
            // Very low / light setting with PRIMITIVE_CLICK available -> whisper-crisp tick
            kind == Kind.TRACKPAD_TICK && supportsPrimitiveClick -> {
                VibrationEffect.startComposition()
                    .addPrimitive(VibrationEffect.Composition.PRIMITIVE_CLICK, (s * 0.55f).coerceIn(0.15f, 1f))
                    .compose()
            }
            // Amplitude-controlled short impulse gives exact, linear, perceptible scaling from 5% to 100%
            hasAmplitudeControl -> {
                val durMs = (6f + 16f * s * kindMult).roundToInt().coerceIn(5, 28).toLong()
                val amp = (32f + 223f * s * kindMult).roundToInt().coerceIn(25, 255)
                VibrationEffect.createOneShot(durMs, amp)
            }
            supportsPrimitiveClick -> {
                VibrationEffect.startComposition()
                    .addPrimitive(VibrationEffect.Composition.PRIMITIVE_CLICK, (s * kindMult).coerceIn(0.15f, 1f))
                    .compose()
            }
            else -> {
                val durMs = (6f + 18f * s * kindMult).roundToInt().coerceIn(5, 28).toLong()
                VibrationEffect.createOneShot(durMs, VibrationEffect.DEFAULT_AMPLITUDE)
            }
        }
        try {
            vib.vibrate(effect)
        } catch (_: Exception) {
        }
    }
}
