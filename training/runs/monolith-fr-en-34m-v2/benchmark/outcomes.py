from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import numpy as np


fixture = Path('cases.txt').read_bytes()
if hashlib.sha256(fixture).hexdigest() != 'fa3a9c9da452da63e37ac85e93abe395b3ab9386180bec640da5231b01defbfb':
    raise ValueError('Expected frozen C0 synthetic fixtures')
cases = fixture.decode().splitlines()
generator = random.Random(907)
inputs = ''.join(case + '\n' for repeat in range(6) for case in generator.sample(cases, len(cases)))
models = sorted(Path('../baseline-v1').glob('*.gguf')) + sorted(Path('.').glob('monolith-fr-en-34m-v2-*.gguf'))
if len(models) != 5:
    raise ValueError('Expected five exports')
for model in models:
    for threads in ([4, 2] if model.name.endswith('v2-q8_0.gguf') else [4]):
        result = subprocess.run(['./outcomes', sys.argv[1], model, str(threads)], input=inputs,
                                stdout=subprocess.PIPE, text=True, check=True)
        rows = [line.split() for line in result.stdout.splitlines()]
        for budget in (2000, 0, 1, 22):
            counts = Counter()
            times = []
            outcomes = Counter()
            for limit, status, elapsed, change, actual, full, fallback in rows:
                if int(limit) != budget:
                    continue
                outcomes[status] += 1
                times.append(float(elapsed))
                counts['fixed' if int(change) else 'kept'] += int(actual)
                counts['lost_vs_full'] += actual < full
                counts['gained_vs_full'] += actual > full
                counts['lost_vs_unloaded'] += actual < fallback
                counts['gained_vs_unloaded'] += actual > fallback
            if len(times) != 300:
                raise ValueError('Incomplete replay')
            print(json.dumps(dict(model=model.name, threads=threads, budget_ms=budget, outcomes=outcomes,
                                  p50_p95_p99_ms=np.percentile(times, [50, 95, 99]).round(3).tolist(),
                                  **counts)), flush=True)
