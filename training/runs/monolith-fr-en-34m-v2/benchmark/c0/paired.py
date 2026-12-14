"""Generate the paired C0 failure ledger from the frozen synthetic archive."""
from collections import Counter, defaultdict
import json
import tarfile

from verify import ARCHIVE, HERE, RED, digest, require


def measured(tar, model, mode):
    rows = (json.loads(line) for line in tar.extractfile(f'{model}.{mode}.jsonl'))
    result = {}
    for row in rows:
        if row['repeat'] == 0:
            continue
        key = (row['group'], row['context'], row['raw'], row['target'], row['repeat'])
        require(key not in result, 'duplicate measured case')
        result[key] = tuple(row['words'])
    require(len(result) == 300, 'incomplete measured sweep')
    return result


def compare(left, right, mode):
    require(left.keys() == right.keys(), 'unpaired rows')
    totals = Counter()
    changes = defaultdict(Counter)
    for key, a in left.items():
        b = right[key]
        target = key[3]
        if mode == 'commit':
            totals['changed_commit'] += a[0] != b[0]
            a, b = a[1:], b[1:]
        else:
            if (target in a) != (target in b):
                changes['gained' if target in b else 'lost'][target] += 1
        totals['different_lists'] += a != b
        totals['order_only'] += a != b and sorted(a) == sorted(b)
    return dict(totals), dict(changes)


def report():
    path = HERE / 'spark-evidence.tar.gz'
    require(digest(path) == ARCHIVE, 'archive changed')
    models = ['lex', *RED]
    with tarfile.open(path) as tar:
        commits = {m: measured(tar, m, 'commit') for m in models}
        nexts = {m: measured(tar, m, 'next') for m in ('v1-q8_0', 'v2-q8_0')}
    a, b = 'v1-q8_0', 'v2-q8_0'
    require(all(rows.keys() == commits[a].keys() for rows in (*commits.values(), *nexts.values())),
            'fixture drift')
    misses = defaultdict(Counter)
    for model, records in commits.items():
        for key, output in records.items():
            if output[0] != key[3]:
                misses[key[:4] + (output[0],)][model] += 1

    lines = ['# Frozen Spark comparison', '',
             'Seed 907, 60 distinct synthetic fixtures, five measured sweeps. Warm-up excluded.',
             'The counts below refer to repeated cases. Alternate spellings still count as misses.',
             'These are host probes. They cannot establish keyboard quality on new text.', '',
             '## Commit mismatches', '',
             'Each cell counts occurrences of the shown output out of five. Zero means that',
             'particular miss was absent. The native suite failures are tracked separately.', '',
             '| Group | Raw | Expected | Observed | ' + ' | '.join(models) + ' |',
             '|---|---|---|---|' + '---:|' * len(models)]
    for (group, _, raw, target, out), counts in sorted(misses.items()):
        lines.append('| ' + ' | '.join([group, raw, target, out, *(str(counts[m]) for m in models)]) + ' |')
    lines += ['', '## V1 Q8 compared with V2 Q8', '']
    totals, _ = compare(commits[a], commits[b], 'commit')
    lines += [f"Committed strings changed on {totals['changed_commit']}/300 calls. Ordered suggestion lists",
              f"differed on {totals['different_lists']}/300 calls, including {totals['order_only']} changes in order alone.", '']
    totals, changes = compare(nexts[a], nexts[b], 'next')
    lines += [f"Next-word lists differed on {totals['different_lists']}/300 calls. Top-three membership for",
              'the expected word changed on the following targets. Counts are out of five.', '']
    for label in ('gained', 'lost'):
        examples = ', '.join(f'{word} ({count})' for word, count in sorted(changes[label].items()))
        lines.append(f'- V2 {label} {examples}.')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    print(report(), end='')
