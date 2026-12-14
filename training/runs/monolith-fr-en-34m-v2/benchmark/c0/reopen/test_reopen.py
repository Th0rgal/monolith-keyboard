"""Offline checks for the warm IME visibility cycle. No device I/O."""
import re
import statistics
import unittest
from pathlib import Path


def parse(text, display):
    lines = text.splitlines()
    expected = ['mCurId=md.th0rgal.monolithkeyboard/.ime.MonolithImeService',
                f'mCurTokenDisplayId={display}', 'mInputShown=true', 'mWindowVisible=true']
    if len(lines) != 5 or sorted(lines[:4]) != sorted(expected):
        raise ValueError('unexpected IME state')
    sample = re.fullmatch(
        rf'C0_REOPEN DISPLAY={display} INTACT=true VISIBLE=true FAILED=false COUNT=6 '
        r'NS=\[([1-9][0-9]*(?:, [1-9][0-9]*){5})\]', lines[4])
    if not sample:
        raise ValueError('incomplete visibility cycle')
    ns = list(map(int, sample[1].split(', ')))
    return min(ns), statistics.median(ns), max(ns)


def capture(display):
    return Path(__file__).with_name(f'display-{display}.txt').read_text()


class Visibility(unittest.TestCase):
    def test_unfolded(self):
        self.assertEqual(parse(capture(0), 0), (91956146, 106495182.5, 107855000))

    def test_incomplete(self):
        text = capture(0)
        for key in ['INTACT=true', 'VISIBLE=true', 'FAILED=false', 'COUNT=6', 'mInputShown=true',
                    'mWindowVisible=true', 'mCurTokenDisplayId=0', 'DISPLAY=0', '107855000, ']:
            with self.subTest(key=key), self.assertRaises(ValueError):
                parse(text.replace(key, ''), 0)
        with self.assertRaises(ValueError):
            parse(text, 1)


def outer(name):
    return (Path(__file__).parent / 'outer' / (name + '.txt')).read_text()


def flag_stats(text):
    """Separate signal, never accepted by the positive-inset parser."""
    lines = text.splitlines()
    if len(lines) != 5 or sorted(lines[:4]) != sorted([
            'mCurId=md.th0rgal.monolithkeyboard/.ime.MonolithImeService',
            'mCurTokenDisplayId=1', 'mInputShown=true', 'mWindowVisible=true']):
        raise ValueError('unexpected outer IME state')
    sample = re.fullmatch(
        r'C0_FLAG DISPLAY=1 INTACT=true VISIBLE=true FAILED=false COUNT=6 '
        r'NS=\[([1-9][0-9]*(?:, [1-9][0-9]*){5})\] BOTTOM=\[0, 0, 0, 0, 0, 0\]', lines[4])
    if not sample:
        raise ValueError('unexpected outer flag or height')
    times = list(map(int, sample[1].split(', ')))
    return min(times), statistics.median(times), max(times)


class Outer(unittest.TestCase):
    def test_flag_only(self):
        self.assertEqual(flag_stats(outer('flag')), (33562864, 33845599, 34347448))

    def test_no_positive_inset_result(self):
        for name in ('flag', 'incomplete', 'no-editor', 'inset'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                parse(outer(name), 1)

    def test_reject_altered_signals(self):
        for key in ('mCurTokenDisplayId=1', 'INTACT=true', 'DISPLAY=1', 'FAILED=false',
                    '33562864, ', 'BOTTOM=[0, ', 'COUNT=6', 'mWindowVisible=true'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                flag_stats(outer('flag').replace(key, ''))
