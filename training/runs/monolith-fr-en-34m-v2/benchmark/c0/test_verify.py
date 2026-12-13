"""Mutation checks for the frozen reference data. No model or ADB access."""
import json
import random
import tarfile
import unittest
from unittest.mock import patch

import verify


class FrozenSparkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tarfile.open(verify.HERE / 'spark-evidence.tar.gz') as archive:
            cls.logs = {m.name: archive.extractfile(m).read().decode() for m in archive}
        cases = (verify.HERE.parent / 'cases.txt').read_text().splitlines()
        rng = random.Random(907)
        cls.order = [s for _ in range(6) for s in rng.sample(cases, 60)]
        cls.summary = (verify.HERE / 'summary.txt').read_text().split('v1-q8_0\n')[0]

    def test_digest_mismatch(self):
        with patch.object(verify, 'check_sources'), patch.object(verify, 'digest', return_value='0'*64):
            with self.assertRaisesRegex(ValueError, 'receipt SHA-256'):
                verify.main()

    def test_synthetic_rows(self):
        rows = self.logs['lex.commit.jsonl'].splitlines()
        for change in ('order', 'missing', 'hit', 'nonfinite'):
            with self.subTest(change=change):
                data = self.logs.copy()
                modified = rows.copy()
                if change == 'order':
                    modified[0], modified[1] = modified[1], modified[0]
                elif change == 'missing':
                    modified.pop()
                else:
                    row = json.loads(rows[61])
                    if change == 'hit':
                        row['words'][0] = '' if row['words'][0] == row['target'] else row['target']
                    else:
                        row['ms'] = float('nan')
                    modified[61] = json.dumps(row)
                data['lex.commit.jsonl'] = '\n'.join(modified)
                with self.assertRaisesRegex(ValueError, 'lex.commit'):
                    verify.check_sweep(data.__getitem__, 'lex', self.order, self.summary)

    def test_load_and_known_failure(self):
        key = 'suite-monolith-fr-en-34m-v2-q8_0.gguf.log'
        for marker in ('[PASS] Load GGUF', '[FAIL]'):
            data = self.logs.copy()
            data[key] = data[key].replace(marker, 'absent')
            with self.assertRaises(ValueError):
                verify.check_model(data.__getitem__, 'v2-q8_0')

    def test_changed_token_probe(self):
        key = 'v2-f16.tokens.json'
        data = self.logs.copy()
        tests = json.loads(data[key])
        tests[0][-1].append(99)
        data[key] = json.dumps(tests)
        with self.assertRaisesRegex(ValueError, 'ordinary'):
            verify.check_model(data.__getitem__, 'v2-f16')


if __name__ == '__main__':
    unittest.main()
