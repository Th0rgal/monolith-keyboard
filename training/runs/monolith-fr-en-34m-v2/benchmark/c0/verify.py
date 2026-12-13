#!/usr/bin/env python3
"""Verify the frozen Spark receipt offline. This is not a new inference run."""
import hashlib
import json
import math
from pathlib import Path
import random
import tarfile

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
ROOT = RUN.parents[2]
ARCHIVE = '015cfcc666930ec015143e2de6e69ee25995caea571d5c44a802412f4789f2a8'
SUMMARY = '6b630375781967c85c03dbb402a084347cde45247a48ee45b86d221ff26a2d52'
RED = {
    'v1-q4_k_m': "Etait -> C'était",
    'v1-q8_0': "n'hesite -> n'hésité",
    'v2-q4_k_m': "Etait -> C'était",
    'v2-q8_0': 'ui -> ui',
    'v2-f16': 'ui -> ui',
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources():
    pointers = []
    sizes = {
        'model.safetensors': 67134344,
        'monolith-fr-en-34m-v2-f16.gguf': 67720352,
        'monolith-fr-en-34m-v2-q4_k_m.gguf': 22594752,
        'monolith-fr-en-34m-v2-q8_0.gguf': 36263104,
    }
    manifests = (HERE.parent / 'engine.sha256', HERE.parent / 'inputs.sha256',
                 RUN / 'gguf' / 'gguf.sha256')
    for manifest, count in zip(manifests, (11, 7, 3)):
        entries = manifest.read_text().splitlines()
        require(len(entries) == len(set(entries)) == count, str(manifest))
        for line in entries:
            sha, name = line.split()
            if manifest.name == 'gguf.sha256':
                require(name in sizes, name)
                path = manifest.parent / name
            elif name.startswith('../run/'):
                path = RUN / name[len('../run/'):]
            else:
                require(name.startswith('../monolith-keyboard/'), name)
                path = ROOT / name[len('../monolith-keyboard/'):]
            require(path.resolve().is_relative_to(ROOT), name)
            if digest(path) != sha:
                require(path.name in sizes and path.stat().st_size < 256
                        and path.read_text().splitlines() == [
                            'version https://git-lfs.github.com/spec/v1',
                            'oid sha256:' + sha, f'size {sizes[path.name]}'], name)
                pointers.append(name)
    if pointers:
        print('LFS identity only for these files (payload absent):', *pointers)


def check_sweep(read, model, order, summary):
    for mode in ('commit', 'next'):
        name = f'{model}.{mode}.jsonl'
        rows = [json.loads(s) for s in read(name).splitlines()]
        require(len(rows) == 360, name)
        for i, (row, case) in enumerate(zip(rows, order)):
            key = '|'.join(row[k] for k in ('group', 'context', 'raw', 'target'))
            require(key == case and row['repeat'] == i // 60, f'{name} order {i}')
            require(math.isfinite(row['ms']) and row['ms'] >= 0, f'{name} timing {i}')
        measured = rows[60:]
        if mode == 'commit':
            for label, change in [('fix', True), ('keep', False)]:
                subset = [r for r in measured if (r['raw'] != r['target']) == change]
                hits = sum(r['words'][0] == r['target'] for r in subset)
                require(len(subset) == 150 and f'{label} {hits} 150 ' in summary, name)
        else:
            hits = sum(r['target'] in r['words'][:3] for r in measured)
            require(f'top3 {hits} 300' in summary.splitlines(), name)


def check_model(read, model):
    version, variant = model.split('-', 1)
    stem = 'monolith-bilingual-fr-en' if version == 'v1' else 'monolith-fr-en-34m-v2'
    filename = f'{stem}-{variant}.gguf'
    log = read(f'suite-{filename}.log')
    path = ('../baseline-v1/' if version == 'v1' else '') + filename
    require('[PASS] Load GGUF bilingual Transformer model: ' + path in log.splitlines(), filename)
    require(log.count('[FAIL]') == 1 and log.rstrip().endswith(RED[model]), model)
    scores = read(model + '.scores.txt').splitlines()
    require(len(scores) == 12, model)
    for line in scores:
        values = list(map(float, line.rsplit('|', 1)[1].split()))
        require(len(values) == 3 and all(map(math.isfinite, values)), model)
    if version == 'v2':
        probes = json.loads(read(model + '.tokens.json'))
        for kind, count, hits in [('ordinary', 528, 528), ('NFD', 4, 0), ('special', 8, 0)]:
            matches = [a == b for k, _, a, b in probes if k == kind]
            require(len(matches) == count and sum(matches) == hits, model + ' ' + kind)


def main():
    check_sources()
    archive = HERE / 'spark-evidence.tar.gz'
    summary = HERE / 'summary.txt'
    require(digest(archive) == ARCHIVE and digest(summary) == SUMMARY, 'receipt SHA-256')
    cases = (HERE.parent / 'cases.txt').read_text().splitlines()
    require(len(cases) == len(set(cases)) == 60, 'fixtures')
    rng = random.Random(907)
    order = [case for _ in range(6) for case in rng.sample(cases, 60)]
    models = ['lex', *RED]
    sections = {}
    for line in summary.read_text().splitlines():
        if line in models:
            current = line
            sections[current] = ''
        else:
            sections[current] += line + '\n'
    with tarfile.open(archive, 'r:gz') as tar:
        def read(name):
            return tar.extractfile(name).read().decode('utf-8')
        require('ALL 53 ENGINE TESTS PASSED!' in read('suite-lex.log'), 'lexicon')
        for model in models:
            check_sweep(read, model, order, sections[model])
            if model != 'lex':
                check_model(read, model)
        for i in range(1, 11):
            require(read(f'repeat-{i}.log').rstrip().endswith('ui -> ui'), f'repeat {i}')
    print('Spark archive verified: 4320 synthetic rows, 53/53 lexicon, five GGUF loads.')
    print('KNOWN RED: five native suites and all V2 NFD/special probes. No release verdict.')


if __name__ == '__main__':
    main()
