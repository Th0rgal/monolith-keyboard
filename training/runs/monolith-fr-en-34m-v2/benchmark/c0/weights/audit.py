"""Read-only inventory of historical C0 payloads. Does not load an inference backend."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
PINS = {
    'v1': {
        'tokenizer.json': 'e9c50f1ab0d2a331815fc841b1417c982535ab68bfc8f1293441302631d93177',
        'monolith-bilingual-fr-en-q8_0.gguf': '2204d6871e95baf9f8137530a3d6fdb364e65625bef22ef8697a88b503a5f495',
        'monolith-bilingual-fr-en-q4_k_m.gguf': '960b87c6ffcce247e8dd36cadeaa866d19173e8ba32d1ba48caa4b3716e11214',
    },
    'v2': {
        'hf_final/tokenizer.json': '8f704c735db3cd85ac7b0832fcb1440e337868c800c2bd0df032973ffbd090a9',
        'hf_final/model.safetensors': 'e6915ab6037b7cd6ed3dc75cb94178bc974396aa136301febbdf054512a9fa63',
        'gguf/monolith-fr-en-34m-v2-f16.gguf': '9ac8bd1317b78fe977cc4f453d68ef0b6c9b9116d904950d29966af2cfa77cab',
        'gguf/monolith-fr-en-34m-v2-q8_0.gguf': '17f4d58e649e118ce33d7f115f7e71cf43a7de90e3750e026bf529100a4f54a8',
        'gguf/monolith-fr-en-34m-v2-q4_k_m.gguf': '742c7aec70abc9ecb5ae80ffbf81b5756f65063ac6348e9f8389916842b44777',
    },
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def checked(path, expected):
    data = path.read_bytes()
    require(not data.startswith(b'version https://git-lfs.github.com/spec/v1'), 'LFS pointer')
    require(hashlib.sha256(data).hexdigest() == expected, 'SHA-256 mismatch: ' + path.name)
    return data


def shapes():
    yield 'model.embed_tokens.weight', [16384, 512]
    for layer in range(8):
        prefix = f'model.layers.{layer}.'
        for part in ('input_layernorm', 'post_attention_layernorm'):
            yield prefix + part + '.weight', [512]
        for part in ('gate', 'up', 'down'):
            yield prefix + f'mlp.{part}_proj.weight', [512, 1536] if part == 'down' else [1536, 512]
        for part in ('q', 'k', 'v', 'o'):
            yield prefix + f'self_attn.{part}_proj.weight', [256 if part in ('k', 'v') else 512, 512]
    yield 'model.norm.weight', [512]


def tensor_inventory(data):
    require(len(data) >= 8, 'short header')
    start = 8 + struct.unpack_from('<Q', data)[0]
    require(8 < start <= len(data), 'header length')
    header = json.loads(data[8:start])
    require(header.pop('__metadata__', None) == {'format': 'pt'}, 'metadata')
    expected = dict(shapes())
    require(header.keys() == expected.keys(), 'tensor names')
    offset = 0
    matrix_count = 0
    for name in sorted(header, key=lambda k: header[k]['data_offsets'][0]):
        entry = header[name]
        require(entry['dtype'] == 'F16' and entry['shape'] == expected[name], name)
        end = offset + 2 * math.prod(expected[name])
        require(entry['data_offsets'] == [offset, end], 'payload offsets')
        offset = end
        matrix_count += len(expected[name]) == 2
    require(start + offset == len(data), 'payload size')
    for (bits,) in struct.iter_unpack('<H', memoryview(data)[start:]):
        require(bits & 0x7c00 != 0x7c00, 'nonfinite FP16')
    return dict(tensors=len(header), matrices=matrix_count, vectors=len(header)-matrix_count,
                finite_fp16=offset//2, header_sha256=hashlib.sha256(data[:start]).hexdigest())


def audit(v1, v2):
    files = {}
    vocab = {}
    for version, directory in [('v1', v1), ('v2', v2)]:
        for name, sha in PINS[version].items():
            data = checked(directory / name, sha)
            files[version + '/' + name] = dict(bytes=len(data), sha256=sha)
            if name.endswith('.gguf'):
                require(data[:4] == b'GGUF', 'GGUF magic')
            elif name.endswith('.safetensors'):
                tensors = tensor_inventory(data)
            else:
                tokens = json.loads(data)['model']['vocab']
                require(sorted(tokens.values()) == list(range(16384)), 'vocabulary IDs')
                vocab[version] = tokens
            del data
    shared = vocab['v1'].keys() & vocab['v2'].keys()
    return dict(files=files, v2_weights=tensors, vocabulary=dict(
        entries_per_version=16384, shared_tokens=len(shared),
        shared_tokens_with_same_id=sum(vocab['v1'][k] == vocab['v2'][k] for k in shared)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('v1', type=Path, help='lm-v1 release directory')
    parser.add_argument('v2', type=Path, help='materialized v2 run directory')
    args = parser.parse_args()
    print(json.dumps(audit(args.v1, args.v2), sort_keys=True, indent=2))
