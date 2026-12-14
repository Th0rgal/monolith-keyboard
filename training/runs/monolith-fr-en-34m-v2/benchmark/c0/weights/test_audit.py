import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import audit


class PayloadTests(unittest.TestCase):
    def test_receipt_matches_pins_and_layout(self):
        record = json.loads((audit.HERE / 'receipt.json').read_bytes())
        self.assertEqual({name: row['sha256'] for name, row in record['files'].items()},
                         {v + '/' + name: sha for v, m in audit.PINS.items() for name, sha in m.items()})
        dims = dict(audit.shapes())
        self.assertEqual(len(dims), 74)
        self.assertEqual(sum(len(s) == 1 for s in dims.values()), 17)
        self.assertEqual(sum(audit.math.prod(s) for s in dims.values()),
                         record['v2_weights']['finite_fp16'])
        self.assertEqual(hashlib.sha256((audit.HERE / '../../../hf_final/tokenizer.json').read_bytes()).hexdigest(),
                         audit.PINS['v2']['hf_final/tokenizer.json'])

    def test_swapped_tokenizer_and_pointer(self):
        tok = audit.HERE / '../../../hf_final/tokenizer.json'
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            audit.checked(tok, audit.PINS['v1']['tokenizer.json'])
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / 'model.safetensors'
            fake.write_bytes(b'version https://git-lfs.github.com/spec/v1\n')
            with self.assertRaisesRegex(ValueError, 'pointer'):
                audit.checked(fake, hashlib.sha256(fake.read_bytes()).hexdigest())

    def test_tiny_tensor_mutations(self):
        def sample(bits=0, dtype='F16', offsets=(0, 2)):
            header = json.dumps({'__metadata__': {'format': 'pt'}, 'x': {
                'dtype': dtype, 'shape': [1], 'data_offsets': offsets}}).encode()
            return struct.pack('<Q', len(header)) + header + struct.pack('<H', bits)

        with patch.object(audit, 'shapes', return_value=[('x', [1])]):
            self.assertEqual(audit.tensor_inventory(sample(0x7bff))['finite_fp16'], 1)
            for bad in [sample(0x7c00), sample(0xffff), sample(0xfc00),
                        sample(dtype='BF16'), sample(offsets=(1, 3)),
                        sample()[:-1], sample() + b'X', sample()[:7]]:
                with self.assertRaises(ValueError):
                    audit.tensor_inventory(bad)
