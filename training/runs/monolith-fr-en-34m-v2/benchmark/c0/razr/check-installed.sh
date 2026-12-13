set -eu
pkg=md.th0rgal.monolithkeyboard
p=$(pidof "$pkg")
dir=/data/user/$(am get-current-user)/$pkg/files
test -d "$dir"
cd "$dir"
echo "lexicon:"
sha256sum monolith_lexicon.bin
echo "gguf count:"
find . -iname '*.gguf' | wc -l
echo "standard file:"
if test -f monolith-bilingual-fr-en.gguf; then sha256sum monolith-bilingual-fr-en.gguf; else echo absent; fi
test -r /proc/$p/maps
echo "engine mappings:"
grep -c 'libmonolith_ime.so' /proc/$p/maps || true
echo "gguf mappings:"
grep -ic '\.gguf' /proc/$p/maps || true
echo 'gguf fds:'
ls -l /proc/$p/fd | grep -ic '\.gguf' || true
test "$p" = "$(pidof "$pkg")"
