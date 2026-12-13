set -eu
pkg=md.th0rgal.monolithkeyboard
p=$(pidof "$pkg")
case "$p" in ''|*[!0-9]*) exit 1;; esac
user=$(am get-current-user)
cd "/data/user/$user/$pkg/files"
lex=$(sha256sum monolith_lexicon.bin)
test "${lex%% *}" = 8e2d41942c93a19f58bc2d1613bef543fbf31c1349f8104a5f7ddda7f33dc1b3
echo lexicon_match=true
models=$(find . -iname '*.gguf' -print)
if [ -n "$models" ]; then echo gguf_present=true; exit 2; fi
echo gguf_present=false
count_matches() {
 n=$(grep -ic '\.gguf' "$1") || { rc=$?; test "$rc" = 1 || exit "$rc"; }
 test "$n" = 0
}
count_matches "/proc/$p/maps"
echo gguf_maps=0
fds=$(ls -l "/proc/$p/fd")
test -n "$fds"
count_matches /dev/stdin <<END
$fds
END
echo gguf_fds=0
test "$(pidof "$pkg")" = "$p"
test "$(am get-current-user)" = "$user"
echo stable=true
