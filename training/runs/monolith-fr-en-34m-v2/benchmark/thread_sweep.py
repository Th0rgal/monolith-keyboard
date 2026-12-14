import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np


cases = Path('cases.txt').read_text().splitlines()
randomizer = random.Random(907)
inputs = [case for repeat in range(6) for case in randomizer.sample(cases, len(cases))]
for block, order in enumerate(((1, 2, 4), (2, 4, 1), (4, 1, 2))):
    for threads in order:
        result = subprocess.run(
            ['./bench', 'commit', 'monolith-fr-en-34m-v2-q8_0.gguf', sys.argv[1]],
            env=dict(os.environ, MONOLITH_BENCH_THREADS=str(threads)),
            input='\n'.join(inputs) + '\n', text=True, stdout=subprocess.PIPE, check=True)
        rows = []
        for case, line in zip(inputs, result.stdout.splitlines(), strict=True):
            group, context, raw, target = case.split('|')
            elapsed, valid, word, *_ = line.split('|')
            rows.append(dict(ms=float(elapsed), change=raw != target, correct=word == target))
        measured = rows[len(cases):]
        times = np.array([row['ms'] for row in measured])
        print(json.dumps(dict(block=block, threads=threads, count=len(measured),
                              p50_p95_p99_ms=np.percentile(times, [50, 95, 99]).round(3).tolist(),
                              over22=int((times > 22).sum()),
                              fixed=sum(row['change'] and row['correct'] for row in measured),
                              kept=sum(not row['change'] and row['correct'] for row in measured))), flush=True)
