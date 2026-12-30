import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

const TINY_CONFIG = {
  model_type: 'llama',
  vocab_size: 256,
  hidden_size: 16,
  intermediate_size: 32,
  num_hidden_layers: 2,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  max_position_embeddings: 512,
  rms_norm_eps: 1e-5,
  hidden_act: 'silu',
  tie_word_embeddings: true,
  attention_bias: false,
  mlp_bias: false,
  eos_token_id: 2,
}

function byteDirect(b) {
  return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174
}

function byteScalar(b) {
  if (byteDirect(b)) return b
  let n = 0
  for (let i = 0; i < b; i++) if (!byteDirect(i)) n += 1
  return 256 + n
}

function tokenizerJson() {
  const vocab = []
  for (let i = 0; i < 256; i++) vocab.push(`${JSON.stringify(String.fromCodePoint(byteScalar(i)))}:${i}`)
  return `{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"vocab":{${vocab.join(',')}},"merges":[]}}`
}

const SMOL_TEMPLATE = "{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"

function tokenizerConfig() {
  return JSON.stringify({ chat_template: SMOL_TEMPLATE })
}

function tinyParams() {
  const hidden = 16
  const vocab = 256
  const out = [['model.embed_tokens.weight', [vocab, hidden]]]
  for (let i = 0; i < 2; i++) {
    const prefix = `model.layers.${i}.`
    out.push(
      [`${prefix}self_attn.q_proj.weight`, [16, hidden]],
      [`${prefix}self_attn.k_proj.weight`, [8, hidden]],
      [`${prefix}self_attn.v_proj.weight`, [8, hidden]],
      [`${prefix}self_attn.o_proj.weight`, [hidden, 16]],
      [`${prefix}mlp.gate_proj.weight`, [32, hidden]],
      [`${prefix}mlp.up_proj.weight`, [32, hidden]],
      [`${prefix}mlp.down_proj.weight`, [hidden, 32]],
      [`${prefix}input_layernorm.weight`, [hidden]],
      [`${prefix}post_attention_layernorm.weight`, [hidden]],
    )
  }
  out.push(['model.norm.weight', [hidden]])
  return out
}

function packCheckpoint() {
  const specs = tinyParams()
  let offset = 0
  const tensors = []
  const chunks = []
  for (const [name, shape] of specs) {
    const count = shape.reduce((a, b) => a * b, 1)
    const values = new Float32Array(count)
    values.fill(0.02)
    const bytes = Buffer.from(values.buffer)
    tensors.push({ name, shape, start: offset, end: offset + bytes.length })
    chunks.push(bytes)
    offset += bytes.length
  }
  const header = {}
  for (const tensor of tensors) header[tensor.name] = { dtype: 'F32', shape: tensor.shape, data_offsets: [tensor.start, tensor.end] }
  const headerBytes = Buffer.from(JSON.stringify(header))
  const out = Buffer.alloc(8 + headerBytes.length + offset)
  out.writeBigUInt64LE(BigInt(headerBytes.length), 0)
  headerBytes.copy(out, 8)
  let at = 8 + headerBytes.length
  for (const chunk of chunks) {
    chunk.copy(out, at)
    at += chunk.length
  }
  return out
}

export function writeTiny(dir) {
  mkdirSync(dir, { recursive: true })
  writeFileSync(join(dir, 'config.json'), JSON.stringify(TINY_CONFIG))
  writeFileSync(join(dir, 'model.safetensors'), packCheckpoint())
  writeFileSync(join(dir, 'tokenizer.json'), tokenizerJson())
  writeFileSync(join(dir, 'tokenizer_config.json'), tokenizerConfig())
}
