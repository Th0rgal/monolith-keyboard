package md.th0rgal.monolith.c0probe;
import android.app.Activity;
import android.os.*;
import android.view.*;
import android.view.inputmethod.*;
import android.widget.*;
import android.text.InputType;
import java.io.*;
public class Probe extends Activity {
 static final int N=6;
 final long[] times=new long[N];
 final int[] bottoms=new int[N];
 int completed, display;
 boolean failed;
 EditText e;
 public void onCreate(Bundle b){
  super.onCreate(b);
  getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE | WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
  LinearLayout box=new LinearLayout(this);
  box.setOrientation(LinearLayout.VERTICAL); box.setPadding(35,150,35,0);
  TextView h=new TextView(this);
  h.setText("Monolith C0  ·  Offline test\n\nNo typing needed. This window closes automatically.");
  h.setTextSize(18);box.addView(h);
  e=new EditText(this);
  e.setHint("Synthetic field");
  e.setSaveEnabled(false);
  e.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
  e.setImportantForContentCapture(View.IMPORTANT_FOR_CONTENT_CAPTURE_NO);
  e.setInputType(InputType.TYPE_CLASS_TEXT);
  e.setImeOptions(EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING | EditorInfo.IME_FLAG_NO_EXTRACT_UI);
  box.addView(e);setContentView(box);
  display=getDisplay().getDisplayId();
  e.setText("907");
  e.setSelection(3);
  e.requestFocus();
  e.post(()->getWindow().getInsetsController().show(WindowInsets.Type.ime()));
  e.postDelayed(()->waitFor(true,0,0),1200);
  e.postDelayed(()->finishAndRemoveTask(),60000);
 }
 boolean intact(){
  return e.hasWindowFocus() && e.hasFocus() && display==getDisplay().getDisplayId()
      && "907".contentEquals(e.getText()) && e.getSelectionStart()==3 && e.getSelectionEnd()==3;
 }
 boolean visible(){
  WindowInsets insets=e.getRootWindowInsets();
  return insets!=null && insets.isVisible(WindowInsets.Type.ime());
 }
 void waitFor(boolean show,long start,int frame){
  if(!intact() || frame>180 || e.getRootWindowInsets()==null){ failed=true; return; }
  if(show ? !visible() : e.getRootWindowInsets().isVisible(WindowInsets.Type.ime())
          || e.getRootWindowInsets().getInsets(WindowInsets.Type.ime()).bottom!=0){
   e.postOnAnimation(()->waitFor(show,start,frame+1));
   return;
  }
  if(show && start>0){
   times[completed]=SystemClock.elapsedRealtimeNanos()-start;
   bottoms[completed++]=e.getRootWindowInsets().getInsets(WindowInsets.Type.ime()).bottom;
  }
  if(completed==N) return;
  e.postDelayed(()->{
   if(!intact() || visible()!=show){ failed=true; return; }
   WindowInsetsController c=getWindow().getInsetsController();
   long t=SystemClock.elapsedRealtimeNanos();
   if(show) c.hide(WindowInsets.Type.ime());
   else c.show(WindowInsets.Type.ime());
   e.postOnAnimation(()->waitFor(!show,t,0));
  },600);
 }
 public void dump(String prefix,FileDescriptor fd,PrintWriter w,String[] args){
  w.println("C0_FLAG DISPLAY="+display+" INTACT="+intact()+" VISIBLE="+visible()
    +" FAILED="+failed+" COUNT="+completed+" NS="+java.util.Arrays.toString(times)
    +" BOTTOM="+java.util.Arrays.toString(bottoms));
 }
}
