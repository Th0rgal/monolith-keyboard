package md.th0rgal.monolithkeyboard.ime

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TopBarDismissGestureTest {

    @Test
    fun `deliberate downward swipe triggers dismiss`() {
        assertTrue(QwertyKeyboardView.isTopBarDismissSwipe(dx = 4f, dy = 96f, minDownPx = 96f))
        assertTrue(QwertyKeyboardView.isTopBarDismissSwipe(dx = -30f, dy = 120f, minDownPx = 96f))
    }

    @Test
    fun `taps and horizontal drags do not trigger dismiss`() {
        assertFalse(QwertyKeyboardView.isTopBarDismissSwipe(dx = 0f, dy = 12f, minDownPx = 96f))
        assertFalse(QwertyKeyboardView.isTopBarDismissSwipe(dx = 90f, dy = 100f, minDownPx = 96f))
        assertFalse(QwertyKeyboardView.isTopBarDismissSwipe(dx = 0f, dy = -120f, minDownPx = 96f))
    }
}
