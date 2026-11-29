package md.th0rgal.monolithkeyboard.ime

import android.content.Context
import android.content.res.Configuration
import android.view.Display

/**
 * Hardware-specific geometry profiles tailored for the Motorola Razr 60 Ultra:
 *  - Display #0 (Inner tall OLED): 1224x2992 px, iOS-matched proportions with clean gesture inset.
 *  - Display #1 (Outer cover screen): 1080x1272 px (480dp x 565dp), compact height avoiding the
 *    bottom-right twin-camera exclusion zone (220dp x 155dp).
 */
data class DisplayProfile(
    val displayId: Int,
    val isCoverScreen: Boolean,
    val suggestionBarHeightDp: Float,
    val keyHeightDp: Float,
    val rowGapDp: Float,
    val keyGapDp: Float,
    val horizontalPaddingDp: Float,
    val topPaddingDp: Float,
    val bottomPaddingDp: Float,
    val cornerRadiusDp: Float,
    val keyTextSizeSp: Float,
    val funcTextSizeSp: Float,
    val suggestionTextSizeSp: Float
) {
    companion object {
        fun forContext(context: Context, display: Display?): DisplayProfile {
            val dm = context.resources.displayMetrics
            val widthDp = dm.widthPixels / dm.density
            val heightDp = dm.heightPixels / dm.density
            val id = display?.displayId ?: 0
            val isCover = id != 0 || (heightDp < 620f && widthDp < 640f)
            val isLandscape = context.resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE && !isCover

            return when {
                isCover -> DisplayProfile(
                    displayId = 1,
                    isCoverScreen = true,
                    suggestionBarHeightDp = 28f,
                    keyHeightDp = 36f,
                    rowGapDp = 5.5f,
                    keyGapDp = 4.0f,
                    horizontalPaddingDp = 4f,
                    topPaddingDp = 4f,
                    bottomPaddingDp = 8f,
                    cornerRadiusDp = 5.5f,
                    keyTextSizeSp = 19f,
                    funcTextSizeSp = 13f,
                    suggestionTextSizeSp = 13.5f
                )
                isLandscape -> DisplayProfile(
                    displayId = 0,
                    isCoverScreen = false,
                    suggestionBarHeightDp = 30f,
                    keyHeightDp = 38f,
                    rowGapDp = 6f,
                    keyGapDp = 5f,
                    horizontalPaddingDp = 28f,
                    topPaddingDp = 5f,
                    bottomPaddingDp = 8f,
                    cornerRadiusDp = 6f,
                    keyTextSizeSp = 19f,
                    funcTextSizeSp = 14f,
                    suggestionTextSizeSp = 14f
                )
                else -> DisplayProfile(
                    // Razr 60 Ultra inner screen (Display #0): Gboard Material You rounded proportions
                    displayId = 0,
                    isCoverScreen = false,
                    suggestionBarHeightDp = 38f,
                    keyHeightDp = 46.5f,
                    rowGapDp = 8.5f,
                    keyGapDp = 5.0f,
                    horizontalPaddingDp = 4.0f,
                    topPaddingDp = 6f,
                    bottomPaddingDp = 14f,
                    cornerRadiusDp = 8.0f,
                    keyTextSizeSp = 22.0f,
                    funcTextSizeSp = 15.0f,
                    suggestionTextSizeSp = 15.0f
                )
            }
        }
    }
}
