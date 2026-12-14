"""Fabricated in-memory examples only. Never submit them as evidence."""
import json
import unittest
from fractions import Fraction

import validate as v


def fixture():
    def timing():
        return dict(count=3, p50_ns=10, p95_ns=100, p99_ns=108)

    def display(number):
        return dict(display=number, cold_load=timing(), cold_commit=timing(),
                    warm_commit=timing(), next=timing(), peak_rss_kib=100,
                    thermal=dict(duration_ms=500, samples=4, start=0, peak=2, end=1),
                    energy=dict(matched_idle=True, active_ms=500, idle_ms=500,
                                active_uj=15, idle_uj=10, commits=3),
                    fallback={f: dict(triggered=3, safe=3, recovery=timing()) for f in v.FAULTS})

    return dict(schema='c0-physical-v1', scope='razr60ultra-live-ime-e2e',
                apk_sha256=v.APK, synthetic_cases_sha256=v.CASES,
                folded=display(1), unfolded=display(0))


class PhysicalTests(unittest.TestCase):
    def test_signed_energy(self):
        obj = fixture()
        obj['folded']['energy']['active_uj'] = 8
        self.assertEqual(v.validate(json.dumps(obj)),
                         {'folded': Fraction(-2, 3), 'unfolded': Fraction(5, 3)})

    def test_missing_fields_and_unexpected_keys(self):
        def walk(obj):
            for k, value in list(obj.items()):
                del obj[k]
                with self.assertRaises(ValueError):
                    v.validate(json.dumps(root))
                obj[k] = value
                if isinstance(value, dict):
                    walk(value)
            obj['unexpected'] = 'redacted'
            with self.assertRaises(ValueError):
                v.validate(json.dumps(root))
            del obj['unexpected']
        root = fixture()
        walk(root)

    def test_malformed(self):
        raw = json.dumps(fixture())
        for data in ('', 'null', '[]', '{}', raw[:-1], '{"folded":null,' + raw):
            with self.subTest(data_length=len(data)), self.assertRaises(ValueError):
                v.validate(data)

    def test_mismatches(self):
        for path, replacement in [
            ('scope', 'isolated-jni'), ('apk_sha256', '0'*64), ('synthetic_cases_sha256', ''),
            ('folded.display', 0), ('unfolded.display', False), ('folded.peak_rss_kib', 0),
            ('folded.cold_load.count', 2), ('folded.cold_commit.p95_ns', 109),
            ('folded.next.count', 0), ('folded.next.p50_ns', float('nan')),
            ('folded.warm_commit.p99_ns', 1.5), ('folded.thermal.samples', 1),
            ('folded.thermal.samples', 2), ('folded.warm_commit.p99_ns', 500000001),
            ('folded.thermal.peak', 0), ('folded.thermal.end', 7),
            ('folded.energy.matched_idle', 1), ('folded.energy.idle_ms', 499),
            ('folded.energy.commits', 2), ('folded.energy.active_uj', -1),
            ('folded.fallback.missing.safe', 0), ('folded.fallback.corrupt.triggered', 0),
            ('unfolded.fallback.cancellation.recovery.count', 2),
            ('unfolded.fallback.service_death.safe', 2),
        ]:
            root = obj = fixture()
            *keys, name = path.split('.')
            for key in keys:
                obj = obj[key]
            obj[name] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                v.validate(json.dumps(root))
