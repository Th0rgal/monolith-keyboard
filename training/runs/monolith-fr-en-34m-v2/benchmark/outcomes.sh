set -euo pipefail
source "$(dirname "$0")/env.sh"
bash tests.sh >&2
g++ "${flags[@]}" outcomes.cpp core.a -lllama -licuuc -o outcomes
py/bin/python outcomes.py "$lex"
