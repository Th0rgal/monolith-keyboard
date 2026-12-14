#!/usr/bin/env python3
"""Verify the frozen Spark receipt offline. This is not a new inference run."""
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import tarfile

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]
ROOT = RUN.parents[2]
ARCHIVE = '015cfcc666930ec015143e2de6e69ee25995caea571d5c44a802412f4789f2a8'
SUMMARY = '6b630375781967c85c03dbb402a084347cde45247a48ee45b86d221ff26a2d52'
# Anchor each manifest independently of the files it claims to authenticate.
FROZEN = {
    HERE / 'razr/SHA256SUMS': '012cc7240187322fa3dc07e9430328f9fa4df73a13beb08094902922cbdcb45f',
    HERE / 'weights/receipt.json': '30e455c066119e061064277fb1eda71150abff8fc7f6b842c15c8c6c7cd5ebb7',
    HERE.parent / 'engine.sha256': 'f2733e817b585b1f05bb8c186a3716e7e0542bd879567f1834345a6047bcab85',
    HERE.parent / 'inputs.sha256': 'b07031ffac90b1b8824ca082aca5a2eba8e13f1a787f813e10d00962b1b7598c',
    RUN / 'gguf' / 'gguf.sha256': '6fd568269c3729f82e743b754991cdf04bb52b17dffa2ccf7bdd84ff45e48b4f',
    HERE.parent / 'cases.txt': 'fa3a9c9da452da63e37ac85e93abe395b3ab9386180bec640da5231b01defbfb',
    HERE / 'SHA256SUMS': 'ac4a33ca960a85bb98dbc681bb5a59f8814f03d1dacccaf52390efd2ea37aaa5',
}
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
    for path, sha in FROZEN.items():
        require(digest(path) == sha, f"frozen input {path.name}")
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


def parse_summary(text):
    sections = {}
    for line in text.splitlines():
        if line == 'lex' or line in RED:
            require(line not in sections, f'duplicate model {line}')
            current = sections[line] = {}
        else:
            require(sections and line.strip(), 'unexpected summary line')
            key = line.split()[0]
            require(key not in current, f'duplicate metric {key}')
            current[key] = line
    require(set(sections) == {'lex', *RED}, 'summary models')
    for model, metrics in sections.items():
        expected = {'commit', 'fix', 'keep', 'next', 'top3'}
        if model != 'lex':
            expected.add('rank')
        if model.startswith('v2-'):
            expected.update(('ordinary', 'NFD', 'special'))
        require(set(metrics) == expected, f'{model} summary metrics')
    return sections


def check_timing(name, mode, times, line):
    # measure.py uses NumPy's default linear percentiles and three-decimal rounding.
    percentiles = statistics.quantiles(times, n=100, method='inclusive')
    stats = [statistics.mean(times), *(percentiles[q-1] for q in (50, 95, 99))]
    match = re.fullmatch(rf'{mode} mean/p50/p95/p99 \[([^\]]+)\] >22 (\d+)', line)
    require(match and list(map(float, match[1].split())) == [round(x*1000)/1000 for x in stats]
            and int(match[2]) == sum(t > 22 for t in times), f'{name} timing summary')


def check_sweep(read, model, order, summary):
    validity = {}
    for mode in ('commit', 'next'):
        name = f'{model}.{mode}.jsonl'
        rows = [json.loads(s) for s in read(name).splitlines()]
        require(len(rows) == len(order) == 360, name)
        for i, (row, case) in enumerate(zip(rows, order)):
            key = '|'.join(row[k] for k in ('group', 'context', 'raw', 'target'))
            require(key == case and row['repeat'] == i // 60, f'{name} order {i}')
            ms, valid, words = row['ms'], row['valid'], row['words']
            require(type(ms) in (float, int) and math.isfinite(ms) and ms >= 0, f'{name} timing {i}')
            require(type(valid) is int and valid in (0, 1)
                    and validity.setdefault(row['raw'], valid) == valid, f'{name} validity {i}')
            require(isinstance(words, list) and all(isinstance(w, str) and w for w in words)
                    and (1 <= len(words) <= 4 if mode == 'commit' else len(words) == 3),
                    f'{name} words {i}')
        measured = rows[60:]
        check_timing(name, mode, [r['ms'] for r in measured], summary[mode])
        if mode == 'commit':
            for label, change in [('fix', True), ('keep', False)]:
                subset = [r for r in measured if (r['raw'] != r['target']) == change]
                hits = sum(r['words'][0] == r['target'] for r in subset)
                valid = [r for r in subset if r['valid']]
                errors = sum(r['words'][0] != r['target'] for r in valid)
                expected = f'{label} {hits} 150 valid {len(valid)} valid errors {errors}'
                require(len(subset) == 150 and summary[label] == expected, f'{name} {label}')
        else:
            hits = sum(r['target'] in r['words'][:3] for r in measured)
            require(summary['top3'] == f'top3 {hits} 300', f'{name} top3')


def check_scores(model, scores, line):
    details = json.loads((RUN / 'eval_summary.json').read_bytes())['final_eval']['details']
    require(len(scores) == len(details) == 12, f'{model} score count')
    hits = 0
    errors = []
    for i, (row, item) in enumerate(zip(scores, details)):
        *prompt, values = row.split('|')
        words, reference = zip(*item['scores'])
        require(prompt == [item['ctx'], *words], f'{model} score prompt {i}')
        actual = list(map(float, values.split()))
        require(len(actual) == len(reference) == 3 and all(map(math.isfinite, actual)),
                f'{model} scores {i}')
        hits += actual.index(max(actual)) == reference.index(max(reference))
        errors.extend(abs(x - y) for x, y in zip(actual, reference))
    match = re.fullmatch(r'rank (\d+) MAE/max vs v2 HF (\S+) (\S+)', line)
    # NumPy and statistics.mean can differ in the last bits of the reduction.
    require(match and int(match[1]) == hits
            and math.isclose(float(match[2]), statistics.mean(errors), rel_tol=1e-14)
            and float(match[3]) == max(errors), f'{model} rank or score discrepancy')


def model_file(model):
    version, variant = model.split('-', 1)
    stem = 'monolith-bilingual-fr-en' if version == 'v1' else 'monolith-fr-en-34m-v2'
    return f'{stem}-{variant}.gguf'


def check_native(log, model):
    filename = model_file(model)
    path = ('../baseline-v1/' if model.startswith('v1-') else '') + filename
    require('[PASS] Load GGUF bilingual Transformer model: ' + path in log.splitlines(), filename)
    require(log.count('[FAIL]') == 1 and log.rstrip().endswith(RED[model]), model)


def check_model(read, model, summary):
    check_native(read(f'suite-{model_file(model)}.log'), model)
    check_scores(model, read(model + '.scores.txt').splitlines(), summary['rank'])
    if model.startswith('v2-'):
        probes = json.loads(read(model + '.tokens.json'))
        require(len(probes) == 540, model + ' probe count')
        for kind, count, hits in [('ordinary', 528, 528), ('NFD', 4, 0), ('special', 8, 0)]:
            matches = [a == b for k, _, a, b in probes if k == kind]
            require(len(matches) == count and sum(matches) == hits
                    and summary[kind] == f'{kind} {hits} {count}', model + ' ' + kind)


def main():
    check_sources()
    archive = HERE / 'spark-evidence.tar.gz'
    summary = HERE / 'summary.txt'
    require(digest(archive) == ARCHIVE and digest(summary) == SUMMARY, 'receipt SHA-256')
    cases = (HERE.parent / 'cases.txt').read_text().splitlines()
    require(len(cases) == len(set(cases)) == 60, 'fixtures')
    rng = random.Random(907)
    order = [case for _ in range(6) for case in rng.sample(cases, 60)]
    sections = parse_summary(summary.read_text())
    with tarfile.open(archive, 'r:gz') as tar:
        def read(name):
            return tar.extractfile(name).read().decode('utf-8')
        lex = read('suite-lex.log')
        require(lex.count('[PASS]') == 53 and '[FAIL]' not in lex
                and lex.rstrip().endswith('ALL 53 ENGINE TESTS PASSED!'), 'lexicon')
        for model in sections:
            check_sweep(read, model, order, sections[model])
            if model != 'lex':
                check_model(read, model, sections[model])
        for i in range(1, 11):
            check_native(read(f'repeat-{i}.log'), 'v2-q8_0')
    print('Spark archive verified: 4320 synthetic rows, 53/53 lexicon, five GGUF loads.')
    print('KNOWN RED: five native suites and all V2 NFD/special probes. No release verdict.')


if __name__ == '__main__':
    main()
