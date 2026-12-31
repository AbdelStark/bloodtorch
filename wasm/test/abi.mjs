#!/usr/bin/env node
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const WASM_DIR = path.join(ROOT, "wasm");
const MODULE = path.join(WASM_DIR, "bloodtorch.wasm");
const TINY_CONFIG = {
  model_type: "llama",
  vocab_size: 256,
  hidden_size: 16,
  intermediate_size: 32,
  num_hidden_layers: 2,
  num_attention_heads: 4,
  num_key_value_heads: 2,
  max_position_embeddings: 512,
  rms_norm_eps: 1e-5,
  hidden_act: "silu",
  tie_word_embeddings: true,
  attention_bias: false,
  mlp_bias: false,
  eos_token_id: 2,
};

let failed = 0;

function fail(message) {
  failed += 1;
  console.log(`FAIL    ${message}`);
}

function pass(name) {
  console.log(`ok      ${name}`);
}

function which(name) {
  for (const dir of (process.env.PATH ?? "").split(path.delimiter)) {
    const candidate = path.join(dir, name);
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

function bloodBin() {
  return which("blood") ?? path.join(os.homedir(), ".blood", "bin", "blood");
}

function buildEnv() {
  const env = { ...process.env };
  const homebrewClang = "/opt/homebrew/opt/llvm/bin/clang";
  const homebrewLd = "/opt/homebrew/bin/wasm-ld";
  if (!env.BLOOD_CC && fs.existsSync(homebrewClang)) env.BLOOD_CC = homebrewClang;
  if (!env.BLOOD_WASM_LD_REAL && env.BLOOD_WASM_LD && !env.BLOOD_WASM_LD.endsWith(`${path.sep}wasm-ld`) && fs.existsSync(env.BLOOD_WASM_LD)) {
    env.BLOOD_WASM_LD_REAL = env.BLOOD_WASM_LD;
  }
  if (!env.BLOOD_WASM_LD_REAL && fs.existsSync(homebrewLd)) env.BLOOD_WASM_LD_REAL = homebrewLd;
  env.BLOOD_WASM_LD = path.join(WASM_DIR, "wasm-ld");
  const extras = [];
  if (env.BLOOD_CC && env.BLOOD_CC.includes(path.sep)) extras.push(path.dirname(env.BLOOD_CC));
  extras.push(path.join(os.homedir(), ".blood", "bin"));
  env.PATH = [...extras, env.PATH ?? ""].join(path.delimiter);
  return env;
}

function buildModule() {
  const blood = bloodBin();
  if (!fs.existsSync(blood)) {
    console.error(`blood not found: ${blood}`);
    process.exit(1);
  }
  const built = spawnSync(
    blood,
    ["build", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "-o", MODULE, "--release"],
    { cwd: WASM_DIR, env: buildEnv(), encoding: "utf8" },
  );
  if (built.status !== 0) {
    console.error(`wasm build failed\n${built.stdout}${built.stderr}`);
    process.exit(1);
  }
}

function byteDirect(b) {
  return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
}

function byteScalar(b) {
  if (byteDirect(b)) return b;
  let n = 0;
  for (let i = 0; i < b; i++) if (!byteDirect(i)) n += 1;
  return 256 + n;
}

function byteId(scalar) {
  for (let i = 0; i < 256; i++) if (byteScalar(i) === scalar) return i;
  return null;
}

function tokenizerJson(longToken) {
  const vocab = [];
  for (let i = 0; i < 256; i++) {
    vocab.push(`${JSON.stringify(String.fromCodePoint(byteScalar(i)))}:${i}`);
  }
  const added = longToken
    ? `[{"id":256,"content":${JSON.stringify("L".repeat(300))},"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}]`
    : "[]";
  return `{"version":"1.0","truncation":null,"padding":null,"added_tokens":${added},"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"vocab":{${vocab.join(",")}},"merges":[]}}`;
}

function tinyParams(vocab) {
  const hidden = 16;
  const out = [["model.embed_tokens.weight", [vocab, hidden]]];
  for (let i = 0; i < 2; i++) {
    const prefix = `model.layers.${i}.`;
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
    );
  }
  out.push(["model.norm.weight", [hidden]]);
  return out;
}

function packCheckpoint(vocab, bumpLast) {
  const specs = tinyParams(vocab);
  let offset = 0;
  const tensors = [];
  const chunks = [];
  for (const [name, shape] of specs) {
    const count = shape.reduce((a, b) => a * b, 1);
    const values = new Float32Array(count);
    values.fill(0.02);
    if (bumpLast && name === "model.embed_tokens.weight") {
      for (let j = 0; j < shape[1]; j++) values[(vocab - 1) * shape[1] + j] = 1;
    }
    const bytes = Buffer.from(values.buffer);
    tensors.push({ name, shape, start: offset, end: offset + bytes.length });
    chunks.push(bytes);
    offset += bytes.length;
  }
  const header = {};
  for (const tensor of tensors) {
    header[tensor.name] = { dtype: "F32", shape: tensor.shape, data_offsets: [tensor.start, tensor.end] };
  }
  const headerBytes = Buffer.from(JSON.stringify(header));
  const out = Buffer.alloc(8 + headerBytes.length + offset);
  out.writeBigUInt64LE(BigInt(headerBytes.length), 0);
  headerBytes.copy(out, 8);
  let at = 8 + headerBytes.length;
  for (const chunk of chunks) {
    chunk.copy(out, at);
    at += chunk.length;
  }
  return out;
}

function writeTiny(dir, { vocab = 256, longToken = false } = {}) {
  fs.mkdirSync(dir, { recursive: true });
  const config = { ...TINY_CONFIG, vocab_size: vocab };
  fs.writeFileSync(path.join(dir, "config.json"), JSON.stringify(config));
  fs.writeFileSync(path.join(dir, "model.safetensors"), packCheckpoint(vocab, longToken));
  fs.writeFileSync(path.join(dir, "tokenizer.json"), tokenizerJson(longToken));
}

function nativeBytes(dir, args) {
  const ran = spawnSync(
    bloodBin(),
    ["run", "--release", "bt.cli.main", "--", "run", dir, "--prompt", "x", "--raw", ...args],
    { cwd: ROOT, encoding: "buffer", env: buildEnv() },
  );
  if (ran.status !== 0) {
    fail(`native run failed: ${ran.stderr.toString()}`);
    return Buffer.alloc(0);
  }
  return ran.stdout;
}

function idsFromBytes(bytes) {
  const ids = [];
  for (const value of bytes) {
    const id = byteId(value);
    if (id === null) return null;
    ids.push(id);
  }
  return ids;
}

function instantiate(files, hooks = {}) {
  let memory;
  const view = () => new Uint8Array(memory.buffer);
  const readName = (ptr, len) => Buffer.from(view().subarray(ptr >>> 0, (ptr >>> 0) + Number(len))).toString("utf8");
  const instance = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(MODULE)), {
    env: {
      bt_host_file_size(ptr, len) {
        const data = files.get(readName(ptr, len));
        return data ? BigInt(data.length) : -1n;
      },
      bt_host_file_read(ptr, len, at, dst, dstLen) {
        const name = readName(ptr, len);
        if (hooks.read) return hooks.read(name, Number(at), dst >>> 0, dstLen >>> 0, view, files);
        const data = files.get(name);
        if (!data) return -1;
        const start = Number(at);
        const want = dstLen >>> 0;
        if (start + want > data.length) return Math.max(0, data.length - start);
        view().set(data.subarray(start, start + want), dst >>> 0);
        return want;
      },
      bt_host_now_ms() {
        return performance.now();
      },
    },
  });
  memory = instance.exports.memory;
  if (instance.exports.__wasm_call_ctors) instance.exports.__wasm_call_ctors();
  return { exports: instance.exports, view };
}

function alloc(exports, size) {
  const ptr = exports.blood_alloc(size, 1) >>> 0;
  if (ptr === 0) {
    console.error(`blood_alloc failed for ${size} bytes`);
    process.exit(1);
  }
  return ptr;
}

function lastError(exports, view) {
  const ptr = alloc(exports, 1024);
  const n = exports.bt_last_error(ptr, 1024);
  const text = n >= 0 ? Buffer.from(view().subarray(ptr, ptr + n)).toString("utf8") : "";
  exports.blood_free(ptr, 1024);
  return text;
}

function loadFiles(dir) {
  const files = new Map();
  for (const name of fs.readdirSync(dir)) files.set(name, fs.readFileSync(path.join(dir, name)));
  return files;
}

function generate(exports, view, handle, options) {
  const prompt = Buffer.from(options.prompt ?? "x", "utf8");
  const promptPtr = alloc(exports, Math.max(prompt.length, 1));
  if (prompt.length > 0) view().set(prompt, promptPtr);
  const begin = exports.bt_generate_begin(
    handle,
    promptPtr,
    prompt.length,
    options.raw ?? 1,
    options.maxNew ?? 16,
    options.temperature ?? 0,
    options.topP ?? 1,
    BigInt(options.seed ?? 1),
  );
  exports.blood_free(promptPtr, Math.max(prompt.length, 1));
  if (begin < 0) return { begin, error: lastError(exports, view), bytes: Buffer.alloc(0), statuses: [] };
  const cap = options.out ?? 256;
  const outPtr = alloc(exports, cap);
  const chunks = [];
  const statuses = [];
  for (let i = 0; i < 64; i++) {
    const status = exports.bt_generate_next(handle, outPtr, cap);
    statuses.push(status);
    if (status < 0) break;
    if (status > 0) chunks.push(Buffer.from(view().subarray(outPtr, outPtr + status)));
  }
  exports.blood_free(outPtr, cap);
  const ended = exports.bt_generate_end(handle);
  return { begin, ended, bytes: Buffer.concat(chunks), statuses };
}

function expect(name, condition, detail) {
  if (condition) pass(name);
  else fail(`${name}: ${detail}`);
}

function testNativeIds(dir) {
  const files = loadFiles(dir);
  const { exports, view } = instantiate(files);
  const buffer = alloc(exports, 32);
  const linear = (inputs) => exports.bt_run_linear(buffer, inputs, buffer, 2, buffer, 0, buffer + 16, 1, 2, 1);
  expect("linear refuses a wrong length", linear(3) === -3 && linear(2) === 0, `got ${linear(3)} and ${linear(2)}`);
  exports.blood_free(buffer, 32);
  expect("abi version", exports.bt_abi_version() === 1, `got ${exports.bt_abi_version()}`);
  const handle = exports.bt_model_open(64);
  expect("tiny open", handle !== 0n, lastError(exports, view));
  if (handle === 0n) return;

  const greedy = generate(exports, view, handle, { maxNew: 16, seed: 1 });
  const nativeGreedy = nativeBytes(dir, ["--seed", "1", "--max-new-tokens", "16"]);
  expect("greedy text matches native", Buffer.compare(greedy.bytes, nativeGreedy) === 0, `${greedy.bytes.toString("hex")} vs ${nativeGreedy.toString("hex")}`);
  expect("greedy ids match native", JSON.stringify(idsFromBytes(greedy.bytes)) === JSON.stringify(idsFromBytes(nativeGreedy)), "decoded ids differ");
  expect("greedy ends at token limit", greedy.statuses.at(-1) === -2, `status ${greedy.statuses.at(-1)}`);

  const sampled = generate(exports, view, handle, { maxNew: 16, seed: 7, temperature: 0.8, topP: 0.9 });
  const nativeSampled = nativeBytes(dir, ["--temperature", "0.8", "--top-p", "0.9", "--seed", "7", "--max-new-tokens", "16"]);
  expect("seeded text matches native", Buffer.compare(sampled.bytes, nativeSampled) === 0, `${sampled.bytes.toString("hex")} vs ${nativeSampled.toString("hex")}`);
  expect("seeded ids match native", JSON.stringify(idsFromBytes(sampled.bytes)) === JSON.stringify(idsFromBytes(nativeSampled)), "decoded ids differ");

  const timingsPtr = alloc(exports, 4096);
  const timingsLen = exports.bt_timings(handle, timingsPtr, 4096);
  const timings = timingsLen >= 0 ? JSON.parse(Buffer.from(view().subarray(timingsPtr, timingsPtr + timingsLen)).toString("utf8")) : null;
  exports.blood_free(timingsPtr, 4096);
  expect("timings schema", timings?.schema === "bloodtorch.timings.v1", JSON.stringify(timings));
  expect("timings decode count", timings?.decode?.tokens === 16, JSON.stringify(timings?.decode));
  expect("close", exports.bt_model_close(handle) === 0, "close failed");
}

function testHandles(dir) {
  const { exports, view } = instantiate(loadFiles(dir));
  const invented = 1n;
  expect("close invalid", exports.bt_model_close(invented) === -10, "expected -10");
  expect("timings invalid", exports.bt_timings(invented, alloc(exports, 256), 256) === -10, "expected -10");
  expect("end invalid", exports.bt_generate_end(invented) === -10, "expected -10");
  const promptPtr = alloc(exports, 1);
  view()[promptPtr] = 120;
  expect(
    "begin invalid",
    exports.bt_generate_begin(invented, promptPtr, 1, 1, 4, 0, 1, 1n) === -10,
    "expected -10",
  );
  expect("next invalid", exports.bt_generate_next(invented, alloc(exports, 256), 256) === -10, "expected -10");

  const handle = exports.bt_model_open(64);
  expect("open for state tests", handle !== 0n, lastError(exports, view));
  if (handle === 0n) return;
  expect("next before begin", exports.bt_generate_next(handle, alloc(exports, 256), 256) === -10, "expected -10");
  expect("end before begin", exports.bt_generate_end(handle) === -10, "expected -10");
  expect("begin", exports.bt_generate_begin(handle, promptPtr, 1, 1, 4, 0, 1, 1n) === 0, lastError(exports, view));
  expect("begin while live", exports.bt_generate_begin(handle, promptPtr, 1, 1, 4, 0, 1, 1n) === -10, "expected -10");
  expect("end live", exports.bt_generate_end(handle) === 0, "end failed");
  expect("next after end", exports.bt_generate_next(handle, alloc(exports, 256), 256) === -10, "expected -10");
  expect("close live model", exports.bt_model_close(handle) === 0, "close failed");
  expect("close twice", exports.bt_model_close(handle) === -10, "expected -10");
  expect("begin after close", exports.bt_generate_begin(handle, promptPtr, 1, 1, 4, 0, 1, 1n) === -10, "expected -10");
  exports.blood_free(promptPtr, 1);
}

function testBuffers(dir, longDir) {
  const { exports, view } = instantiate(loadFiles(dir));
  const handle = exports.bt_model_open(64);
  expect("open for buffer tests", handle !== 0n, lastError(exports, view));
  if (handle === 0n) return;
  const promptPtr = alloc(exports, 1);
  view()[promptPtr] = 120;
  expect("begin for short out", exports.bt_generate_begin(handle, promptPtr, 1, 1, 2, 0, 1, 1n) === 0, lastError(exports, view));
  const small = alloc(exports, 255);
  expect("out of 255", exports.bt_generate_next(handle, small, 255) === -11, "expected -11");
  const out = alloc(exports, 256);
  const first = exports.bt_generate_next(handle, out, 256);
  expect("retry after 255 keeps the token", first === 1, `status ${first}`);
  exports.bt_generate_end(handle);
  exports.blood_free(small, 255);
  exports.blood_free(out, 256);
  exports.blood_free(promptPtr, 1);
  exports.bt_model_close(handle);

  const long = instantiate(loadFiles(longDir));
  const longHandle = long.exports.bt_model_open(64);
  expect("open long-token model", longHandle !== 0n, lastError(long.exports, long.view));
  if (longHandle === 0n) return;
  const longPrompt = alloc(long.exports, 1);
  long.view()[longPrompt] = 120;
  expect(
    "begin long token",
    long.exports.bt_generate_begin(longHandle, longPrompt, 1, 1, 1, 0, 1, 1n) === 0,
    lastError(long.exports, long.view),
  );
  const longOut = alloc(long.exports, 256);
  expect("long token with 256-byte out", long.exports.bt_generate_next(longHandle, longOut, 256) === -11, "expected -11");
  const wide = alloc(long.exports, 512);
  const written = long.exports.bt_generate_next(longHandle, wide, 512);
  const text = written > 0 ? Buffer.from(long.view().subarray(wide, wide + written)).toString("utf8") : "";
  expect("long token kept until a wide buffer", written === 300 && text === "L".repeat(300), `status ${written} length ${text.length}`);
  long.exports.bt_generate_end(longHandle);
  long.exports.bt_model_close(longHandle);
}

function testShortRead(dir) {
  const files = loadFiles(dir);
  const { exports, view } = instantiate(files, {
    read(name, at, dst, want, view, held) {
      const data = held.get(name);
      if (!data) return -1;
      if (want === 0) return 0;
      const n = Math.min(want - 1, Math.max(0, data.length - at));
      if (n > 0) view().set(data.subarray(at, at + n), dst);
      return n;
    },
  });
  const handle = exports.bt_model_open(64);
  const error = lastError(exports, view);
  expect("short read fails open", handle === 0n, `handle ${handle}`);
  expect("short read is recorded", error.includes("load.short_read"), error);
}

function testMissingFile() {
  const { exports, view } = instantiate(new Map());
  const handle = exports.bt_model_open(0);
  const error = lastError(exports, view);
  expect("missing file fails open", handle === 0n, `handle ${handle}`);
  expect("missing file is recorded", error.includes("load.not_found"), error);
}

function main() {
  buildModule();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "bt-abi-"));
  const longDir = fs.mkdtempSync(path.join(os.tmpdir(), "bt-abi-long-"));
  writeTiny(dir);
  writeTiny(longDir, { vocab: 257, longToken: true });
  testNativeIds(dir);
  testHandles(dir);
  testBuffers(dir, longDir);
  testShortRead(dir);
  testMissingFile();
  fs.rmSync(dir, { recursive: true, force: true });
  fs.rmSync(longDir, { recursive: true, force: true });
  if (failed > 0) {
    console.log(`abi: ${failed} failed`);
    process.exit(1);
  }
  console.log("abi: all passed");
}

main();
