# C1 host — French elision and spatial alignment

Spark ARM64, synthetic only. Parent `232fe6d`. The IME sends apostrophes as direct text, clearing earlier taps. For an ASCII stem, the remaining samples cover just the stem. Both native paths previously required the **whole word's byte length** and recognized only ASCII apostrophes. The shared parser retains the raw prefix, accepts a complete folded stem or that stem after one sample per prefix character including the apostrophe, and requires matching stem key labels. Missing or misaligned samples use the existing no-touch path. The parser does not reconstruct missing taps from long-press input.

## Reproduce

Use the isolated `host-c1` setup from the parent records. Extract `git archive 232fe6d engine/src` into scratch `elision/`. Compile the candidate `engine/tests/engine_test.cpp` separately with each source directory (parent and current) using `g++ -std=c++17 -O3 -I"$src" "$engine/tests/engine_test.cpp" "$src"/{spatial_model,lexicon,llama_reranker,autocorrect_engine}.cpp -licuuc -o "$binary"`. Run `taskset -c 10 "$binary" "$lex"` without llama.cpp. `previous.txt` and `current.txt` retain failures, latency line and totals, not input logs. Ten of the thirteen added assertions failed on the parent. Final: 75/75. An earlier exploratory eight-assertion version failed seven before expansion. The synthetic displacement is −0.045 grid widths on the last tap. These checks test equivalence to the bare stem, not whether a suggested word is linguistically correct. The isolated stem tests use an unloaded engine even in model suites; the curly accent restoration also runs on each loaded engine.

Run `BENCH_CPUS=5-8 bash outcomes.sh` as in `../outcomes`, then `bash jni_smoke.sh` and `bash lifecycle.sh` with the same dependencies as `../clipped`. `binaries.sha256` is relative to scratch. Verify the record here with `sha256sum -c SHA256SUMS`.

## Limits

Frozen replay uses seed 907, no touches and repeated examples. All six 22 ms configurations kept 145/150. Across 1,680 eligible calls, 19 deadlines and one lost correction versus full scoring (v2 Q4). v2 Q8 four threads: 6/280 deadlines, p95/p99 6.924/34.131 ms; two threads: 0/280, 10.588/12.082 ms. Both fixed 135/150. Shared host; the no-llama builds on CPU 10 overlapped part of the replay. No speedup, device behavior, model promotion or no-new-failures claim. No Android defaults, C0 artifacts or deployments changed. Revert this draft change to restore the prior engine.
