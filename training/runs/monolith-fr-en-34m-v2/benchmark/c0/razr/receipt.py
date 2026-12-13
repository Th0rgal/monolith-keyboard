"""Recompute the C0 physical receipt offline from aggregate and synthetic data."""
import hashlib
import json
import random
import re
import statistics
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'evidence'
APK = '4b089b3f910286e800e8dcac6572f00ae652198fb692af54425b463108572787'
ORDER = '14b9dad205438b028b514950eb33acdb400fbb7b1859bcbc9ef7a6ecf956f8d2'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixtures():
    cases = (HERE / '../../cases.txt').read_text(encoding='utf8').splitlines()
    rng = random.Random(907)
    rows = [s for _ in range(6) for s in rng.sample(cases, len(cases))]
    digest = hashlib.sha256(('\n'.join(rows) + '\n').encode()).hexdigest()
    require(digest == ORDER, 'synthetic input order changed')
    return rows


def memory():
    def read(name):
        return json.loads((DATA / (name + '.json')).read_text())

    series = read('visible-1')
    require(len(series) == 6, 'visible series length')
    rows = [read('OPENED'), read('CLOSED_HALL'), read('cover-visible'), *series]
    for i, row in enumerate(rows):
        display = int(i > 0)
        require(row['apk_sha256'] == [APK] and row['default_monolith'] is True
                and row['posture'] == ('CLOSED_HALL' if display else 'OPENED')
                and row['ime'] == [f'mCurTokenDisplayId={display}',
                                   'mInputShown=' + str(i >= 2).lower()], 'inventory mismatch')
    return {k: statistics.median(row[k] for row in series) for k in ('RSS_KiB', 'PSS_KiB')}


def latency(rows):
    times = sorted(ns / 1e6 for ns, hit in rows)
    result = {'calls': len(times), 'max_ms': times[-1], 'over_22_ms': sum(t > 22 for t in times)}
    for p in (50, 95, 99):
        pos = (len(times) - 1) * (p / 100)
        i = int(pos)
        result[f'p{p}_ms'] = round(times[i] + (times[i+1] - times[i]) * (pos-i), 4)
    return result


def compare(cases, commits):
    differences = {}
    with tarfile.open(HERE / '../spark-evidence.tar.gz') as archive:
        spark = list(map(json.loads, archive.extractfile('lex.commit.jsonl')))
    require(len(spark) == len(cases), 'Spark length mismatch')
    for i, s in enumerate(spark):
        key = '|'.join(s[k] for k in ('group', 'context', 'raw', 'target'))
        require(key == cases[i] and s['repeat'] == i // 60, 'Spark order mismatch')
        if i >= 60 and (s['words'][0] == s['target']) != commits[i][1]:
            entry = differences.setdefault(key, {'jni_hits': 0, 'spark_hits': 0})
            entry['jni_hits' if commits[i][1] else 'spark_hits'] += 1
    return differences


def diagnostic(lines):
    cases = fixtures()
    require(len(lines) == 842 and re.fullmatch(r'load_ns [0-9]+', lines[0])
            and re.fullmatch(r'VmHWM:\s+[0-9]+ kB', lines[-1]), 'incomplete diagnostic')
    pos = 1
    rows = {}
    keeps = [s.split('|')[2] == s.split('|')[3] for s in cases]
    for mode, count in [('commit', 360), ('next', 360), ('missing', 60), ('corrupt', 60)]:
        rows[mode] = []
        for i in range(count):
            op, index, ns, keep, hit = lines[pos].split()
            pos += 1
            require(op == mode and index == str(i) and int(ns) >= 0
                    and keep == str(keeps[i]).lower() and hit in ('true', 'false'),
                    f'invalid {mode} row {i}')
            if count == 60:
                require((hit == 'true') == rows['commit'][i][1], 'fallback hit changed')
            rows[mode].append((int(ns), hit == 'true'))

    def score(mode, keep=None):
        hits = [hit for i, (_, hit) in enumerate(rows[mode])
                if i >= 60 and (keep is None or keeps[i] == keep)]
        return [sum(hits), len(hits)]

    return {
        'load_ns_once': int(lines[0].split()[1]),
        'process_vm_hwm_kib': int(lines[-1].split()[1]),
        'commit': latency(rows['commit'][60:]),
        'next': latency(rows['next'][60:]),
        'fix': score('commit', False), 'preserve': score('commit', True),
        'next_top3': score('next'),
        'disabled_loader_matching_hit_flags': {k: len(rows[k]) for k in ('missing', 'corrupt')},
        'disagreements_vs_spark_lex_measured_only': compare(cases, rows['commit']),
    }


def receipt():
    components = json.loads((DATA / 'packaged.json').read_text())
    inventory = (DATA / 'inventory-root.txt').read_text().splitlines()
    require(inventory[1].split()[0] == components['assets/monolith_lexicon.bin'],
            'lexicon mismatch')
    return {
        'installed_apk_sha256': APK, 'components_sha256': components,
        'visible_cover_idle_median': memory(),
        'isolated_jni_display_argument_1': diagnostic((DATA / 'bench-1.txt').read_text().splitlines()),
        'end_to_end': None,
    }


if __name__ == '__main__':
    print(json.dumps(receipt(), sort_keys=True, indent=2, ensure_ascii=False))
