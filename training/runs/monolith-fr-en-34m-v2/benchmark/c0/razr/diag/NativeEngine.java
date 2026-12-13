package md.th0rgal.monolithkeyboard.engine;
import java.io.*;
import java.util.*;
public class NativeEngine {
 native long nativeCreate();
 native void nativeDestroy(long p);
 native boolean nativeLoadLexicon(long p,String f);
 native boolean nativeLoadModel(long p,String f,int threads);
 native void nativeSetSubtlety(long p,int x);
 native String[] nativeDecideOnCommit(long p,int d,String s,float[] a,float[] b,byte[] k,String c);
 native String[] nativePredictNextWords(long p,String c,int n);
 public static void main(String[] args)throws Exception{
  String dir=args[0]+"/";int d=Integer.parseInt(args[1]);
  long t=System.nanoTime();
  System.load(dir+"libc++_shared.so"); System.load(dir+"libmonolith_ime.so");
  NativeEngine e=new NativeEngine();long p=e.nativeCreate();
  if(!e.nativeLoadLexicon(p,dir+"monolith_lexicon.bin"))throw new Error();
  e.nativeSetSubtlety(p,1);
  System.out.println("load_ns "+(System.nanoTime()-t));
  ArrayList<String[]> rows=new ArrayList<>();
  try(BufferedReader br=new BufferedReader(new FileReader(dir+"cases"))){
   String l;while((l=br.readLine())!=null)rows.add(l.split("\\|",-1));
  }
  float[] x={};byte[] k={};
  if(rows.size()!=360)throw new Error();
  List<String> ref=new ArrayList<>();
  for(String mode:new String[]{"commit","next","missing","corrupt"}){
   boolean fallback=mode.equals("missing")||mode.equals("corrupt");
   if(fallback && e.nativeLoadModel(p,dir+mode+".gguf",4)) throw new Error();
   int i=0;
   for(String[] r:rows){
    if(fallback && i==60)break;
    String ctx=r[1]+" ";boolean next=mode.equals("next");
    t=System.nanoTime();
    String[] a=next?e.nativePredictNextWords(p,ctx,3):e.nativeDecideOnCommit(p,d,r[2],x,x,k,ctx);
    long elapsed=System.nanoTime()-t;
    if(fallback){if(!ref.get(i).equals(Arrays.toString(a)))throw new Error("fallback changed");}
    else if(!next)ref.add(Arrays.toString(a));
    boolean hit=next?Arrays.asList(a).contains(r[3]):a[0].equals(r[3]);
    System.out.println(mode+" "+i+" "+elapsed+" "+r[2].equals(r[3])+" "+hit);
    i++;
   }
  }
  e.nativeDestroy(p);
  try(BufferedReader br=new BufferedReader(new FileReader("/proc/self/status"))){
   String l;while((l=br.readLine())!=null)if(l.startsWith("VmHWM:"))System.out.println(l);
  }
 }
}
