set -eu
source "$(dirname "$0")/env.sh"
g++ "${flags[@]}" bench.cpp core.a -lllama -licuuc -o bench
py/bin/python measure.py "$lex" > summary.txt
cat summary.txt
