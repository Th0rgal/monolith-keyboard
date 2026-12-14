"""Simulate inventory shell replies, never contact a device."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / 'tools'))
import razr_inventory as inv


class InventoryTests(unittest.TestCase):
    def run_inventory(self, **overrides):
        answers = {
            'pm': ['package:/data/app/base.apk'],
            'sha256sum': ['a' * 64 + '  /data/app/base.apk'],
            'pidof': ['231', '231'],
            'ps': ['4567'],
            'stat': ['321:456:789', '321:456:789'],
            'model': ['b' * 64 + '  ' + inv.MODEL],
            'grep': ['2'],
        }
        answers.update(overrides)

        def reply(*args):
            if args[0] == 'run-as':
                self.assertEqual(args[1], inv.PACKAGE)
                if args[2] == 'grep':
                    self.assertIn(' 321 ', args[4])
                    self.assertEqual(args[5], '/proc/231/maps')
                key = 'model' if args[2] == 'sha256sum' else args[2]
            else:
                key = args[0]
            return answers[key].pop(0)

        with patch.object(inv, 'shell', side_effect=reply):
            return inv.inventory()

    def test_complete(self):
        self.assertEqual(self.run_inventory(), {
            'apk_sha256': ['a' * 64], 'stored_gguf_sha256': 'b' * 64,
            'mapping': 'matching_path_and_inode_observed', 'process_rss_kib': 4567})

    def test_missing_or_changed_file(self):
        for inputs in [dict(stat=['']), dict(stat=['321:456:789', '322:456:789']),
                       dict(model=['invalid'])]:
            result = self.run_inventory(**inputs)
            self.assertIsNone(result['stored_gguf_sha256'])
            self.assertEqual(result['mapping'], 'unverified')

    def test_no_mapping_proof(self):
        for inputs in [dict(grep=['0']), dict(grep=['']), dict(pidof=['231', '232'])]:
            result = self.run_inventory(**inputs)
            self.assertEqual(result['stored_gguf_sha256'], 'b' * 64)
            self.assertEqual(result['mapping'], 'unverified')

    def test_no_unique_process(self):
        for pid in ('', '0', '231 232'):
            result = self.run_inventory(pidof=[pid])
            self.assertIsNone(result['process_rss_kib'])
            self.assertIsNone(result['stored_gguf_sha256'])
            self.assertEqual(result['mapping'], 'unverified')

    def test_invalid_package(self):
        for inputs in [dict(pm=['']), dict(pm=['path:/base.apk']), dict(sha256sum=['malformed'])]:
            with self.assertRaises(ValueError):
                self.run_inventory(**inputs)
