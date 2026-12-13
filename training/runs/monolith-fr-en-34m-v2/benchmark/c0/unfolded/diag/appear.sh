set -eu
pkg=md.th0rgal.monolith.c0probe
ime=md.th0rgal.monolithkeyboard
f=$(pm path "$pkg")
test "$(sha256sum "${f#package:}" | cut -d' ' -f1)" = db30a7df7f9305050a0c60a272e27e52629e371f09ffea78b739d7774c1abd13
p=$(pidof "$ime")
check(){
 test -n "$p" && test "$p" = "$(pidof "$ime")" || exit 1
 dumpsys device_state | grep mCommittedState | grep -q OPENED
 dumpsys thermalservice | grep -q 'Thermal Status: 0$'
 dumpsys power | grep -q 'mWakefulness=Awake'
 dumpsys window policy | grep -q ' showing=false'
 flags=$(dumpsys input_method | grep -Eo 'mInputShown=(true|false)|mCurTokenDisplayId=[0-9]+|mCurId=md.th0rgal.monolithkeyboard/.ime.MonolithImeService|mWindowVisible=(true|false)')
 for s in mCurId=md.th0rgal.monolithkeyboard/.ime.MonolithImeService mCurTokenDisplayId=0 mInputShown=$1 mWindowVisible=$1; do echo "$flags" | grep -Fxq "$s"; done
}
for i in 1 2 3 4 5 6; do
 check false
 am start -W -n "$pkg/.Probe" >/dev/null
 sleep 1
 check true
 line=$(dumpsys activity "$pkg/.Probe" | grep -E '^C0_READY_NS=[1-9][0-9]* HEIGHT=[1-9][0-9]* DISPLAY=0 FOCUSED=true EMPTY=true$')
 echo "$line"
 am force-stop --user 0 "$pkg"
 sleep 1
done
check false
