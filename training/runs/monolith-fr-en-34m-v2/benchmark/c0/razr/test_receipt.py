import json
import unittest

import receipt


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.lines = (receipt.DATA / 'bench-1.txt').read_text().splitlines()

    def test_reference(self):
        self.assertEqual(receipt.receipt(), json.loads((receipt.HERE / 'receipt.json').read_text()))

    def test_warmup_excluded(self):
        self.lines[1] = 'commit 0 999999999 false true'
        self.assertEqual(receipt.diagnostic(self.lines)['commit']['over_22_ms'], 0)

    def test_incomplete(self):
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            receipt.diagnostic(self.lines[:-1])

    def test_wrong_order(self):
        self.lines[1] = self.lines[2]
        with self.assertRaisesRegex(ValueError, 'invalid commit'):
            receipt.diagnostic(self.lines)

    def test_changed_fallback(self):
        self.lines[721] = 'missing 0 1 false false'
        with self.assertRaisesRegex(ValueError, 'fallback hit changed'):
            receipt.diagnostic(self.lines)
