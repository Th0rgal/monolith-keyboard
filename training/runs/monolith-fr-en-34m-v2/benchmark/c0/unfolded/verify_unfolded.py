"""Recompute the display 0 supplement using the frozen folded analysis."""
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / 'evidence'
sys.path.insert(0, str(HERE / '../razr'))
import receipt as folded


def idle(rows):
    folded.require(len(rows) == 6, 'expected six readings')
    previous = None
    for row in rows:
        folded.require(row['apk_sha256'] == [folded.APK] and row['default_monolith'] is True
                       and row['posture'] == 'OPENED'
                       and row['ime'] == ['mCurTokenDisplayId=0', 'mInputShown=true']
                       and row['mapping'] == 'unverified' and row['stored_gguf_sha256'] is None,
                       'unexpected inventory')
        now = datetime.fromisoformat(row['utc'])
        folded.require(previous is None or now > previous, 'sample order')
        previous = now
        for key in ('RSS_KiB', 'PSS_KiB', 'process_rss_kib'):
            folded.require(type(row[key]) is int and row[key] > 0, 'memory sample')
        folded.require(row['RSS_KiB'] >= row['PSS_KiB'], 'invalid meminfo pair')
    return {k: statistics.median(row[k] for row in rows) for k in ('RSS_KiB', 'PSS_KiB')}


def state(lines):
    folded.require(lines == ['lexicon_match=true', 'gguf_present=false',
                             'gguf_maps=0', 'gguf_fds=0', 'stable=true'],
                   'incomplete or changed private inventory')


def appearance(lines):
    folded.require(len(lines) == 6, 'expected six launches')
    times = []
    for line in lines:
        match = re.fullmatch(r'C0_READY_NS=([1-9][0-9]*) HEIGHT=880 DISPLAY=0 FOCUSED=true EMPTY=true', line)
        folded.require(match is not None, 'invalid editor observation')
        times.append(int(match[1]))
    return {'count': len(times), 'min': min(times), 'median': statistics.median(times),
            'max': max(times)}


def supplement():
    state((DATA / 'probe-strict.txt').read_text().splitlines())
    rows = json.loads((DATA / 'visible-0.json').read_text())
    opened = (DATA / 'bench-0.txt').read_text().splitlines()
    closed = (folded.DATA / 'bench-1.txt').read_text().splitlines()
    folded.diagnostic(closed)
    result = folded.diagnostic(opened)
    changes = sum(a.split()[-1] != b.split()[-1]
                  for a, b in zip(opened[1:-1], closed[1:-1]))
    return {
        'installed_apk_sha256': folded.APK,
        'visible_unfolded_idle_median': idle(rows),
        'isolated_jni_display_argument_0': result,
        'jni_hit_flag_differences_all_rows_vs_folded': changes,
        'warm_ime_focus_to_inset_ns': appearance((DATA / 'appear.txt').read_text().splitlines()),
        'end_to_end': None,
    }


if __name__ == '__main__':
    print(json.dumps(supplement(), sort_keys=True, indent=2, ensure_ascii=False))
