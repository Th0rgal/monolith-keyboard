package md.th0rgal.monolith.c0probe;
import android.app.Activity;
import android.os.*;
import android.view.*;
import android.view.inputmethod.*;
import android.widget.*;
import android.text.InputType;
import java.io.*;
public class Probe extends Activity {
 long start,ready; int height; EditText e;
 public void onCreate(Bundle b){
  super.onCreate(b);
  getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE | WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
  LinearLayout box=new LinearLayout(this);
  box.setOrientation(LinearLayout.VERTICAL); box.setPadding(35,150,35,0);
  TextView h=new TextView(this);
  h.setText("Monolith C0  ·  Offline test\n\nNo typing needed. This window closes automatically.");
  h.setTextSize(18);box.addView(h);
  e=new EditText(this);
  e.setHint("Blank test field");
  e.setSaveEnabled(false);
  e.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
  e.setImportantForContentCapture(View.IMPORTANT_FOR_CONTENT_CAPTURE_NO);
  e.setInputType(InputType.TYPE_CLASS_TEXT);
  e.setImeOptions(EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING | EditorInfo.IME_FLAG_NO_EXTRACT_UI);
  box.addView(e);setContentView(box);
  e.setOnApplyWindowInsetsListener((v,i)->{
   if(start>0 && ready==0 && i.isVisible(WindowInsets.Type.ime())){
    height=i.getInsets(WindowInsets.Type.ime()).bottom;
    if(height>0) ready=SystemClock.elapsedRealtimeNanos()-start;
   }
   return v.onApplyWindowInsets(i);
  });
  start=SystemClock.elapsedRealtimeNanos(); e.requestFocus();
  e.post(()->getWindow().getInsetsController().show(WindowInsets.Type.ime()));
  e.postDelayed(()->finishAndRemoveTask(),90000);
 }
 public void dump(String prefix,FileDescriptor fd,PrintWriter w,String[] args){
  w.println("C0_READY_NS="+ready+" HEIGHT="+height+" DISPLAY="+getDisplay().getDisplayId()+" FOCUSED="+e.hasWindowFocus()+" EMPTY="+(e.length()==0));
 }
}
