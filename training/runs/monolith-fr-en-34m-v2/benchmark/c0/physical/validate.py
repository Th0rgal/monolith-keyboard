"""Offline structural checks for C0 aggregates. No collection or release verdict."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
APK = json.loads((HERE / '../razr/receipt.json').read_text())['installed_apk_sha256']
CASES = 'fa3a9c9da452da63e37ac85e93abe395b3ab9386180bec640da5231b01defbfb'
DISPLAYS = {'folded': 1, 'unfolded': 0}
FAULTS = ('missing', 'corrupt', 'cancellation', 'service_death')


def require(ok, field):
    if not ok:
        raise ValueError(field)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def fields(obj, names, path):
    require(type(obj) is dict and obj.keys() == set(names), path)


def integer(obj, name, path, minimum=1):
    n = obj[name]
    require(type(n) is int and minimum <= n < 2**63, f'{path}.{name}')
    return n


def timing(obj, path):
    fields(obj, ('count', 'p50_ns', 'p95_ns', 'p99_ns'), path)
    count = integer(obj, 'count', path)
    lo, mid, hi = (integer(obj, k, path) for k in ('p50_ns', 'p95_ns', 'p99_ns'))
    require(lo <= mid <= hi and (count > 1 or lo == hi), path)
    return count


def display(obj, path):
    fields(obj, ('display', 'cold_load', 'cold_commit', 'warm_commit', 'next',
                 'peak_rss_kib', 'thermal', 'energy', 'fallback'), path)
    require(integer(obj, 'display', path, 0) == DISPLAYS[path], path + '.display')
    integer(obj, 'peak_rss_kib', path)
    cold = timing(obj['cold_load'], path + '.cold_load')
    require(cold == timing(obj['cold_commit'], path + '.cold_commit'), path + '.cold_count')
    warm = timing(obj['warm_commit'], path + '.warm_commit')
    timing(obj['next'], path + '.next')

    t = obj['thermal']
    prefix = path + '.thermal'
    fields(t, ('duration_ms', 'samples', 'start', 'peak', 'end'), prefix)
    duration = integer(t, 'duration_ms', prefix)
    samples = integer(t, 'samples', prefix, 2)
    start, peak, end = (integer(t, k, prefix, 0) for k in ('start', 'peak', 'end'))
    require(max(start, end) <= peak <= 6 and (samples > 2 or max(start, end) == peak), prefix)
    require(obj['warm_commit']['p99_ns'] <= duration * 1_000_000, path + '.warm_commit')

    e = obj['energy']
    prefix = path + '.energy'
    fields(e, ('matched_idle', 'active_ms', 'idle_ms', 'active_uj', 'idle_uj', 'commits'), prefix)
    require(e['matched_idle'] is True and integer(e, 'active_ms', prefix)
            == integer(e, 'idle_ms', prefix) == duration, prefix)
    require(integer(e, 'commits', prefix) == warm, prefix + '.commits')
    net = integer(e, 'active_uj', prefix) - integer(e, 'idle_uj', prefix)

    fields(obj['fallback'], FAULTS, path + '.fallback')
    for fault in FAULTS:
        f = obj['fallback'][fault]
        prefix = path + '.fallback.' + fault
        fields(f, ('triggered', 'safe', 'recovery'), prefix)
        n = integer(f, 'triggered', prefix)
        require(integer(f, 'safe', prefix, 0) == n, prefix + '.safe')
        require(timing(f['recovery'], prefix + '.recovery') == n, prefix + '.recovery')
    return Fraction(net, warm)


def validate(raw):
    obj = json.loads(raw, object_pairs_hook=unique)
    identity = {'schema': 'c0-physical-v1', 'scope': 'razr60ultra-live-ime-e2e',
                'apk_sha256': APK, 'synthetic_cases_sha256': CASES}
    fields(obj, (*identity, *DISPLAYS), 'root')
    for name, value in identity.items():
        require(obj[name] == value, name)
    return {name: display(obj[name], name) for name in DISPLAYS}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    try:
        results = validate(args.receipt.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError, RecursionError):
        parser.exit(1, 'Missing or unreadable aggregate JSON.\n')
    except ValueError as exc:
        parser.exit(1, f'Invalid or unsafe evidence at {exc}.\n')
    print('Structural checks only. Provenance and C0 acceptance require review.')
    for posture, value in results.items():
        print(f'{posture} net µJ/commit = {value}')
