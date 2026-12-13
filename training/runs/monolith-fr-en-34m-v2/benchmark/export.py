import json
from pathlib import Path
import sys

import gguf
import numpy as np
from safetensors.numpy import load_file

root = Path('../run/hf_final')
config = json.loads((root / 'config.json').read_text())
tok = json.loads((root / 'tokenizer.json').read_text())
assert config['tie_word_embeddings'] and config['model_type'] == 'llama'
assert tok['pre_tokenizer'] == dict(type='ByteLevel', add_prefix_space=False, trim_offsets=True, use_regex=True)
model = tok['model']
tokens = sorted(model['vocab'], key=model['vocab'].get)
assert model['type'] == 'BPE' and len(tokens) == config['vocab_size']
assert tokens[:4] == ['<unk>', '<s>', '</s>', '<pad>']
writer = gguf.GGUFWriter(sys.argv[1], 'llama')
writer.add_name('Monolith LM v2')
writer.add_file_type(1)
writer.add_context_length(config['max_position_embeddings'])
writer.add_embedding_length(config['hidden_size'])
writer.add_block_count(config['num_hidden_layers'])
writer.add_feed_forward_length(config['intermediate_size'])
writer.add_head_count(config['num_attention_heads'])
writer.add_head_count_kv(config['num_key_value_heads'])
writer.add_rope_dimension_count(config['head_dim'])
writer.add_rope_freq_base(config['rope_theta'])
writer.add_layer_norm_rms_eps(config['rms_norm_eps'])
writer.add_tokenizer_model('gpt2')
writer.add_tokenizer_pre('gpt-2')
writer.add_token_list(tokens)
writer.add_token_types([2, 3, 3, 3] + [1] * (len(tokens) - 4))
writer.add_token_merges([' '.join(pair) for pair in model['merges']])
writer.add_unk_token_id(0)
writer.add_bos_token_id(1)
writer.add_eos_token_id(2)
writer.add_pad_token_id(3)
writer.add_add_bos_token(True)
writer.add_add_eos_token(False)
mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.LLAMA, config['num_hidden_layers'])
weights = load_file(root / 'model.safetensors')
assert len(weights) == 74 and sum(array.size for array in weights.values()) == 33563136
for key, array in sorted(weights.items()):
    dest = mapping.get_name(key, try_suffixes=('.weight',))
    assert dest and array.dtype == np.float16 and np.isfinite(array).all(), key
    if key.endswith(('q_proj.weight', 'k_proj.weight')):
        heads = config['num_attention_heads' if 'q_proj' in key else 'num_key_value_heads']
        array = array.reshape(heads, 2, -1, array.shape[1]).swapaxes(1, 2).reshape(array.shape)
    writer.add_tensor(dest, array.astype(np.float32) if array.ndim == 1 else array)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
