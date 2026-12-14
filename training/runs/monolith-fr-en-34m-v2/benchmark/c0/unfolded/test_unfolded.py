import json
import unittest

import verify_unfolded as v


class UnfoldedTests(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(v.supplement(), json.loads((v.HERE / 'summary.json').read_text()))

    def test_unstable_or_incomplete_state(self):
        rows = (v.DATA / 'probe-strict.txt').read_text().splitlines()
        for bad in (rows[:-1], rows[:-1] + ['stable=false'], rows + ['unexpected']):
            with self.assertRaises(ValueError):
                v.state(bad)

    def test_inventory(self):
        for key, bad in [('posture', 'CLOSED_HALL'), ('ime', ['mInputShown=false']),
                         ('apk_sha256', []), ('RSS_KiB', 0), ('PSS_KiB', True)]:
            rows = json.loads((v.DATA / 'visible-0.json').read_text())
            rows[-1][key] = bad
            with self.subTest(field=key), self.assertRaises(ValueError):
                v.idle(rows)

    def test_repeated_sample(self):
        rows = json.loads((v.DATA / 'visible-0.json').read_text())
        rows[-1] = rows[-2]
        with self.assertRaisesRegex(ValueError, 'sample order'):
            v.idle(rows)

    def test_appearance(self):
        rows = (v.DATA / 'appear.txt').read_text().splitlines()
        self.assertEqual(v.appearance(rows)['median'], 85162865)
        with self.assertRaises(ValueError):
            v.appearance(rows[:-1])
        for before, after in [('DISPLAY=0', 'DISPLAY=1'), ('EMPTY=true', 'EMPTY=false'),
                              ('FOCUSED=true', 'FOCUSED=false'), ('HEIGHT=880', 'HEIGHT=0'),
                              ('81166563', '0')]:
            with self.subTest(field=before), self.assertRaises(ValueError):
                v.appearance([rows[0].replace(before, after)] + rows[1:])
