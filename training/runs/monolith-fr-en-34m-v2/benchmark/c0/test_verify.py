"""Mutation checks for the frozen reference data. No model or ADB access."""
import hashlib
import json
from pathlib import Path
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
        cls.text = (verify.HERE / 'summary.txt').read_text()
        cls.sections = verify.parse_summary(cls.text)
        cls.summary = cls.sections['lex']

    def test_archive_aggregates(self):
        for model, section in self.sections.items():
            with self.subTest(model=model):
                verify.check_sweep(self.logs.__getitem__, model, self.order, section)
                if model != 'lex':
                    verify.check_model(self.logs.__getitem__, model, section)

    def test_matching_edit_of_input_and_manifest(self):
        # Simulate both files changing together, without touching the checkout.
        original = Path.read_bytes
        for manifest, source in (
            (verify.HERE.parent / 'engine.sha256', verify.RUN / 'eval_summary.json'),
            (verify.HERE.parent / 'inputs.sha256', verify.RUN / 'hf_final/config.json'),
            (verify.RUN / 'gguf/gguf.sha256', verify.RUN / 'gguf/monolith-fr-en-34m-v2-f16.gguf'),
            (verify.HERE / 'SHA256SUMS', verify.HERE / 'summary.txt'),
        ):
            with self.subTest(manifest=manifest):
                replacement = b'changed'
                updated = hashlib.sha256(replacement).hexdigest().encode()
                edited = {source: replacement, manifest: updated + original(manifest)[64:]}
                def read(path):
                    return edited[path] if path in edited else original(path)
                with patch.object(Path, 'read_bytes', read):
                    with self.assertRaisesRegex(ValueError, 'frozen input ' + manifest.name):
                        verify.check_sources()

    def test_changed_fixtures(self):
        original = Path.read_bytes
        def read(path):
            return b'changed' if path.name == 'cases.txt' else original(path)
        with patch.object(Path, 'read_bytes', read):
            with self.assertRaisesRegex(ValueError, 'frozen input cases.txt'):
                verify.check_sources()

    def test_summary_structure(self):
        for text in (self.text + 'lex\n', self.text + 'top3 60 300\n',
                     self.text.replace('NFD 0 4\n', '', 1), self.text + 'unknown 1\n'):
            with self.assertRaises(ValueError):
                verify.parse_summary(text)

    def test_summary_metrics(self):
        model = 'v2-q8_0'
        for key, old, new in (
            ('commit', '8.551', '8.552'), ('commit', '7.153', '7.152'),
            ('commit', '14.042', '14.041'), ('commit', '43.648', '43.649'),
            ('commit', '>22 14', '>22 13'), ('next', '1.971', '1.970'),
            ('next', '>22 0', '>22 1'), ('top3', '65', '66'),
            ('keep', 'valid 145', 'valid 144'), ('fix', 'valid errors 5', 'valid errors 4'),
            ('fix', '135', '134'), ('keep', '145 150', '144 150'),
            ('rank', 'rank 12', 'rank 11'), ('rank', '0.0428', '0.0429'),
            ('rank', '0.1530', '0.1531'), ('NFD', '0 4', '4 4'),
            ('special', '0 8', '8 8'), ('ordinary', '528 528', '527 528'),
        ):
            with self.subTest(key=key, field=old):
                section = self.sections[model].copy()
                self.assertIn(old, section[key])
                section[key] = section[key].replace(old, new)
                with self.assertRaises(ValueError):
                    if key in ('rank', 'ordinary', 'NFD', 'special'):
                        verify.check_model(self.logs.__getitem__, model, section)
                    else:
                        verify.check_sweep(self.logs.__getitem__, model, self.order, section)

    def test_row_mutations(self):
        for mode, field, value in (('commit', 'valid', 2), ('commit', 'ms', 99.0),
                                   ('next', 'ms', True), ('next', 'ms', 99.0),
                                   ('next', 'words', []), ('commit', 'words', 'word')):
            with self.subTest(mode=mode, field=field, value=value):
                data = self.logs.copy()
                name = f'lex.{mode}.jsonl'
                rows = data[name].splitlines()
                row = json.loads(rows[60])
                row[field] = value
                rows[60] = json.dumps(row)
                data[name] = '\n'.join(rows)
                with self.assertRaisesRegex(ValueError, name):
                    verify.check_sweep(data.__getitem__, 'lex', self.order, self.summary)

    def test_changed_scores(self):
        model = 'v2-q8_0'
        scores = self.logs[model + '.scores.txt'].splitlines()
        for change in ('order', 'candidate', 'score', 'nonfinite', 'argmax'):
            with self.subTest(change=change):
                rows = scores.copy()
                if change == 'order':
                    rows[0], rows[1] = rows[1], rows[0]
                elif change == 'candidate':
                    rows[0] = rows[0].replace('ageable', 'other')
                else:
                    rows[0] = rows[0].replace('-5.7802', {
                        'score': '-5.79', 'nonfinite': 'nan', 'argmax': '-99'}[change])
                with self.assertRaisesRegex(ValueError, model):
                    verify.check_scores(model, rows, self.sections[model]['rank'])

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
                        row['words'][0] = 'miss' if row['words'][0] == row['target'] else row['target']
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
                verify.check_model(data.__getitem__, 'v2-q8_0', self.sections['v2-q8_0'])

    def test_changed_token_probe(self):
        key = 'v2-f16.tokens.json'
        data = self.logs.copy()
        tests = json.loads(data[key])
        tests[0][-1].append(99)
        data[key] = json.dumps(tests)
        with self.assertRaisesRegex(ValueError, 'ordinary'):
            verify.check_model(data.__getitem__, 'v2-f16', self.sections['v2-f16'])


if __name__ == '__main__':
    unittest.main()
