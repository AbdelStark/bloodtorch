#!/usr/bin/env node
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const WASM_DIR = path.join(ROOT, "wasm");
const MODULE = path.join(WASM_DIR, "bloodtorch.wasm");
const MODEL_DIR = path.join(ROOT, ".cache/models/smollm2-135m-instruct");
const PROTOCOL_PATH = path.join(ROOT, "fixtures/llm/protocol.json");
const MODELS_PATH = path.join(ROOT, "fixtures/models.json");
const SMOL_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct";
const MAX_SEQ = 1024;
const PREFILL_WARMUP = 1;
const PREFILL_ITERATIONS = 5;
const DECODE_WARMUP = 1;
const DECODE_ITERATIONS = 5;
const LOAD_WARMUP = 1;
const LOAD_ITERATIONS = 5;
const ENGLISH_PATH = path.join(ROOT, "LICENSE-APACHE");
const ENGLISH_BYTES = 1_000_000;
const WEIGHT_ROWS = 576;
const WEIGHT_COLUMNS = 1536;
const MATMUL_WARMUP = 20;
const MATMUL_ITERATIONS = 100;
const MIN_SAMPLE_NS = 1_000_000n;
const GZIP_BUDGET = Math.floor(1.5 * 1024 * 1024);
const USAGE = `usage: node bench/wasm/run.mjs [--only prefill|decode|memory|load|encode|matmul|bundle] [--out <file>]`;
const MODEL_BENCHMARKS = ["prefill", "decode", "memory", "load", "encode"];
const SECTION_NAMES = {
  0: "custom",
  1: "type",
  2: "import",
  3: "function",
  4: "table",
  5: "memory",
  6: "global",
  7: "export",
  8: "start",
  9: "element",
  10: "code",
  11: "data",
  12: "datacount",
};

function fail(message) {
  console.error(message);
  process.exit(1);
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

function parseArgs(argv) {
  let out = null;
  let only = null;
  for (let i = 0; i < argv.length; i += 2) {
    const flag = argv[i];
    const value = argv[i + 1];
    if (value === undefined) return null;
    if (flag === "--out") out = value;
    else if (flag === "--only" && [...MODEL_BENCHMARKS, "matmul", "bundle"].includes(value)) only = value;
    else return null;
  }
  return { out, only };
}

function needsModel(only) {
  return only === null || MODEL_BENCHMARKS.includes(only);
}

function commandOutput(program, args, extraEnv = {}) {
  const ran = spawnSync(program, args, {
    cwd: ROOT,
    encoding: "utf8",
    env: { ...process.env, ...extraEnv },
  });
  if (ran.status !== 0) fail(`${program} ${args.join(" ")} failed\n${ran.stderr}`);
  return ran.stdout.trim();
}

function buildModule() {
  const blood = bloodBin();
  if (!fs.existsSync(blood)) fail(`blood not found: ${blood}`);
  const built = spawnSync(
    blood,
    ["build", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "-o", MODULE, "--release"],
    { cwd: WASM_DIR, env: buildEnv(), encoding: "utf8" },
  );
  if (built.status !== 0) fail(`wasm build failed\n${built.stdout}${built.stderr}`);
}

function loadProtocol() {
  const file = process.env.BLOODTORCH_BENCH_PROTOCOL || PROTOCOL_PATH;
  const protocol = JSON.parse(fs.readFileSync(file, "utf8"));
  if (protocol.schema !== "bloodtorch.llm-protocol.v1") fail("protocol schema is not bloodtorch.llm-protocol.v1");
  if (protocol.model !== "smollm2-135m-instruct") fail("protocol model is not smollm2-135m-instruct");
  if (protocol.max_seq !== MAX_SEQ) fail("protocol max_seq is not 1024");
  if (!Array.isArray(protocol.prefill) || protocol.prefill.length !== 3) fail("protocol prefill is incomplete");
  for (const prompt of protocol.prefill) {
    if (prompt.input_ids.length !== prompt.length) fail("protocol prefill length differs from its ids");
  }
  if (protocol.decode.input_ids.length !== protocol.decode.prompt_tokens) fail("protocol decode prompt length differs");
  if (protocol.decode.output_ids.length !== protocol.decode.new_tokens) fail("protocol decode golden length differs");
  return protocol;
}

function loadModelInfo() {
  const pinned = JSON.parse(fs.readFileSync(MODELS_PATH, "utf8"));
  const model = pinned.models.find((item) => item.repo === SMOL_REPO);
  if (!model) fail("fixtures/models.json does not pin HuggingFaceTB/SmolLM2-135M-Instruct");
  return { repo: model.repo, revision: model.revision, dtype: "bf16" };
}

function loadFiles(dir) {
  if (!fs.existsSync(path.join(dir, "config.json"))) {
    fail("the pinned SmolLM2 checkpoint is missing; run python3 tools/fetch_models.py");
  }
  const files = new Map();
  for (const name of fs.readdirSync(dir)) files.set(name, fs.readFileSync(path.join(dir, name)));
  return files;
}

function instantiate(files) {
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
        const data = files.get(readName(ptr, len));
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
  return { exports: instance.exports, view, memory: () => memory };
}

function alloc(exports, size, align = 1) {
  const ptr = exports.blood_alloc(size, align) >>> 0;
  if (ptr === 0) fail(`blood_alloc failed for ${size} bytes`);
  return ptr;
}

function lastError(exports, view) {
  const ptr = alloc(exports, 1024);
  const n = exports.bt_last_error(ptr, 1024);
  const text = n >= 0 ? Buffer.from(view().subarray(ptr, ptr + n)).toString("utf8") : "";
  exports.blood_free(ptr, 1024);
  return text;
}

function openTokenizer(exports, view, json) {
  const ptr = alloc(exports, json.length);
  view().set(json, ptr);
  const handle = exports.bt_tokenizer_open(ptr, json.length);
  exports.blood_free(ptr, json.length);
  if (handle === 0n) fail("tokenizer.json is not supported");
  return handle;
}

function decodeIds(exports, view, handle, ids) {
  const idsPtr = alloc(exports, Math.max(ids.length, 1) * 4, 4);
  new Uint32Array(exports.memory.buffer, idsPtr, ids.length).set(ids);
  let cap = Math.max(ids.length * 16, 256);
  for (;;) {
    const outPtr = alloc(exports, cap);
    const n = exports.bt_tokenizer_decode(handle, idsPtr, ids.length, outPtr, cap);
    if (n === -4) {
      exports.blood_free(outPtr, cap);
      cap *= 2;
      continue;
    }
    if (n < 0) {
      exports.blood_free(outPtr, cap);
      exports.blood_free(idsPtr, Math.max(ids.length, 1) * 4);
      fail(`tokenizer decode failed with status ${n}`);
    }
    const text = Buffer.from(view().subarray(outPtr, outPtr + n));
    exports.blood_free(outPtr, cap);
    exports.blood_free(idsPtr, Math.max(ids.length, 1) * 4);
    return text;
  }
}

function encodeText(exports, view, handle, text) {
  const bytes = Buffer.from(text);
  const textPtr = alloc(exports, Math.max(bytes.length, 1));
  if (bytes.length > 0) view().set(bytes, textPtr);
  let cap = Math.max(bytes.length, 16);
  for (;;) {
    const idsPtr = alloc(exports, cap * 4, 4);
    const n = exports.bt_tokenizer_encode(handle, textPtr, bytes.length, idsPtr, cap);
    if (n === -4) {
      exports.blood_free(idsPtr, cap * 4);
      cap *= 2;
      continue;
    }
    if (n < 0) {
      exports.blood_free(textPtr, Math.max(bytes.length, 1));
      exports.blood_free(idsPtr, cap * 4);
      fail(`tokenizer encode failed with status ${n}`);
    }
    const ids = Array.from(new Uint32Array(exports.memory.buffer, idsPtr, n));
    exports.blood_free(textPtr, Math.max(bytes.length, 1));
    exports.blood_free(idsPtr, cap * 4);
    return ids;
  }
}

function sameIds(got, want) {
  return got.length === want.length && got.every((id, i) => id === want[i]);
}

function promptOf(exports, view, handle, ids) {
  const text = decodeIds(exports, view, handle, ids);
  const encoded = encodeText(exports, view, handle, text);
  if (!sameIds(encoded, ids)) fail("protocol ids do not round-trip through the tokenizer");
  return text;
}

function beginGenerate(exports, view, handle, prompt, maxNew) {
  const promptPtr = alloc(exports, Math.max(prompt.length, 1));
  if (prompt.length > 0) view().set(prompt, promptPtr);
  const started = process.hrtime.bigint();
  const begin = exports.bt_generate_begin(handle, promptPtr, prompt.length, 1, maxNew, 0, 1, 0n);
  const prefillNs = process.hrtime.bigint() - started;
  exports.blood_free(promptPtr, Math.max(prompt.length, 1));
  if (begin < 0) fail(`generate begin failed: ${lastError(exports, view)}`);
  return prefillNs;
}

function prefillOnce(exports, view, handle, prompt) {
  beginGenerate(exports, view, handle, prompt, 1);
  if (exports.bt_generate_end(handle) !== 0) fail("generate end failed");
}

function generate(exports, view, handle, prompt, maxNew) {
  beginGenerate(exports, view, handle, prompt, maxNew);
  const outPtr = alloc(exports, 256);
  const chunks = [];
  const times = [];
  let tokens = 0;
  let first = true;
  for (;;) {
    const tokenStart = process.hrtime.bigint();
    let status = 0;
    const pieces = [];
    do {
      status = exports.bt_generate_next(handle, outPtr, 256);
      if (status > 0) pieces.push(Buffer.from(view().subarray(outPtr, outPtr + status)));
    } while (status === 0);
    if (status < 0) {
      if (status !== -1 && status !== -2 && status !== -3) {
        exports.blood_free(outPtr, 256);
        fail(`generate next failed with status ${status}: ${lastError(exports, view)}`);
      }
      break;
    }
    tokens += 1;
    chunks.push(Buffer.concat(pieces));
    if (first) first = false;
    // The last call selects a token and does not run the model.
    else if (tokens < maxNew) times.push(Number(process.hrtime.bigint() - tokenStart) / 1e6);
    if (tokens >= maxNew) break;
  }
  exports.blood_free(outPtr, 256);
  if (exports.bt_generate_end(handle) !== 0) fail("generate end failed");
  return { bytes: Buffer.concat(chunks), times, tokens };
}

function nativeBytes(prompt) {
  const ran = spawnSync(
    bloodBin(),
    [
      "run",
      "--release",
      "bt.cli.main",
      "--",
      "run",
      MODEL_DIR,
      "--prompt",
      "-",
      "--raw",
      "--seed",
      "0",
      "--max-new-tokens",
      "64",
      "--max-seq",
      "1024",
    ],
    { cwd: ROOT, encoding: "buffer", env: buildEnv(), input: prompt },
  );
  if (ran.status !== 0) fail(`native run failed: ${ran.stderr.toString()}`);
  return ran.stdout;
}

function percentile(sorted, p) {
  const position = p * (sorted.length - 1);
  const below = Math.floor(position);
  if (below + 1 === sorted.length) return sorted[below];
  return sorted[below] + (sorted[below + 1] - sorted[below]) * (position - below);
}

function measured(name, params, unit, warmup, batch, values) {
  if (values.length === 0) fail(`${name} produced no samples`);
  const ranked = [...values].sort((a, b) => a - b);
  if (ranked[0] <= 0) fail(`${name} produced a non-positive sample`);
  return {
    name,
    params,
    unit,
    iterations: values.length,
    warmup,
    batch,
    samples: values.length,
    median: percentile(ranked, 0.5),
    q1: percentile(ranked, 0.25),
    q3: percentile(ranked, 0.75),
    min: ranked[0],
    max: ranked[ranked.length - 1],
  };
}

function constant(name, params, unit, value) {
  if (!(value > 0)) fail(`${name} measured a non-positive value`);
  return {
    name,
    params,
    unit,
    iterations: 1,
    warmup: 0,
    batch: 1,
    samples: 1,
    median: value,
    q1: value,
    q3: value,
    min: value,
    max: value,
  };
}

function benchPrefill(exports, view, handle, prompt, text) {
  for (let i = 0; i < PREFILL_WARMUP; i++) prefillOnce(exports, view, handle, text);
  let batch = 1;
  const samples = [];
  while (samples.length < PREFILL_ITERATIONS) {
    const start = process.hrtime.bigint();
    for (let i = 0; i < batch; i++) prefillOnce(exports, view, handle, text);
    const elapsed = process.hrtime.bigint() - start;
    if (elapsed < MIN_SAMPLE_NS) {
      batch *= 2;
      samples.length = 0;
    } else {
      samples.push((prompt.length * batch * 1e9) / Number(elapsed));
    }
  }
  return measured("prefill", { prompt_tokens: prompt.length }, "tokens/s", PREFILL_WARMUP, batch, samples);
}

function checkGolden(bytes, golden) {
  if (Buffer.compare(bytes, golden) !== 0) fail("decode ids differ from the golden");
}

function benchDecode(exports, view, handle, prompt, text, golden) {
  for (let i = 0; i < DECODE_WARMUP; i++) {
    const run = generate(exports, view, handle, text, prompt.new_tokens);
    checkGolden(run.bytes, golden);
  }
  const times = [];
  let last = null;
  for (let i = 0; i < DECODE_ITERATIONS; i++) {
    last = generate(exports, view, handle, text, prompt.new_tokens);
    checkGolden(last.bytes, golden);
    if (last.times.length !== prompt.new_tokens - 2) fail("decode kept the wrong number of token times");
    times.push(...last.times);
  }
  const native = nativeBytes(text);
  if (Buffer.compare(last.bytes, native) !== 0) fail("decode ids differ from native");
  const result = measured(
    "decode",
    { prompt_tokens: prompt.prompt_tokens, new_tokens: prompt.new_tokens },
    "ms/token",
    DECODE_WARMUP,
    1,
    times,
  );
  result.iterations = DECODE_ITERATIONS;
  result.samples = times.length;
  result.p95 = percentile([...times].sort((a, b) => a - b), 0.95);
  return result;
}

// Files and a ready model with its tokenizer. The warmup run fills the file cache.
function benchLoad(exports, view, files) {
  const times = [];
  for (let i = 0; i < LOAD_WARMUP + LOAD_ITERATIONS; i++) {
    files.clear();
    const start = process.hrtime.bigint();
    for (const [name, data] of loadFiles(MODEL_DIR)) files.set(name, data);
    const handle = exports.bt_model_open(MAX_SEQ);
    const elapsed = process.hrtime.bigint() - start;
    if (handle === 0n) fail(`model open failed: ${lastError(exports, view)}`);
    if (exports.bt_model_close(handle) !== 0) fail("model close failed");
    if (i >= LOAD_WARMUP) times.push(Number(elapsed) / 1e6);
  }
  return measured("load", {}, "ms", LOAD_WARMUP, 1, times);
}

function benchEncode(exports, view, tokenizer) {
  const license = fs.readFileSync(ENGLISH_PATH);
  const text = Buffer.alloc(ENGLISH_BYTES, license);
  const times = [];
  for (let i = 0; i < LOAD_WARMUP + LOAD_ITERATIONS; i++) {
    const start = process.hrtime.bigint();
    const ids = encodeText(exports, view, tokenizer, text);
    const elapsed = process.hrtime.bigint() - start;
    if (Buffer.compare(decodeIds(exports, view, tokenizer, ids), text) !== 0) fail("the encoded text does not decode to itself");
    if (i >= LOAD_WARMUP) times.push(Number(elapsed) / 1e6);
  }
  return measured("encode", { length: ENGLISH_BYTES }, "ms", LOAD_WARMUP, 1, times);
}

function benchMatmul() {
  const { exports } = instantiate(new Map());
  // A linear congruential generator: the same numbers in each run.
  let state = 1;
  const values = (n) => Float32Array.from({ length: n }, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 31 - 1;
  });
  const weights = values(WEIGHT_ROWS * WEIGHT_COLUMNS);
  const wide = alloc(exports, weights.length * 4, 4);
  const half = alloc(exports, weights.length * 2, 2);
  const x = alloc(exports, 32 * WEIGHT_COLUMNS * 4, 4);
  const out = alloc(exports, 32 * WEIGHT_ROWS * 4, 4);
  new Float32Array(exports.memory.buffer, wide, weights.length).set(weights);
  new Uint16Array(exports.memory.buffer, half, weights.length).set(new Uint32Array(weights.buffer).map((bits) => bits >>> 16));
  new Float32Array(exports.memory.buffer, x, 32 * WEIGHT_COLUMNS).set(values(32 * WEIGHT_COLUMNS));
  const results = [];
  for (const dtype of ["f32", "bf16"]) {
    for (const rows of [1, 32]) {
      const linear = (runs) => {
        const lengths = dtype === "f32" ? [weights.length, 0] : [0, weights.length];
        const status = exports.bt_run_linear(
          x, rows * WEIGHT_COLUMNS, wide, lengths[0], half, lengths[1], out, rows * WEIGHT_ROWS, WEIGHT_COLUMNS, runs,
        );
        if (status !== 0) fail(`linear failed with status ${status}`);
      };
      const outBits = () => Buffer.from(exports.memory.buffer.slice(out, out + rows * WEIGHT_ROWS * 4));
      linear(MATMUL_WARMUP);
      const got = outBits();
      linear(0);
      if (Buffer.compare(got, outBits()) !== 0) fail("linear differs from the reference kernel");
      let batch = 1;
      const rates = [];
      while (rates.length < MATMUL_ITERATIONS) {
        const start = process.hrtime.bigint();
        linear(batch);
        const elapsed = process.hrtime.bigint() - start;
        if (elapsed < MIN_SAMPLE_NS) {
          batch *= 2;
          rates.length = 0;
        } else {
          rates.push((2 * rows * WEIGHT_COLUMNS * WEIGHT_ROWS * batch) / Number(elapsed));
        }
      }
      results.push(measured("matmul", { input_rows: rows, weight_dtype: dtype }, "GFLOP/s", MATMUL_WARMUP, batch, rates));
    }
  }
  return results;
}

function kvBytes(config, maxSeq) {
  const heads = config.num_key_value_heads ?? config.num_attention_heads;
  const headDim = config.hidden_size / config.num_attention_heads;
  return 2 * config.num_hidden_layers * heads * headDim * maxSeq * 4;
}

function readLeb(bytes, at) {
  let value = 0;
  let shift = 0;
  for (;;) {
    if (at >= bytes.length) fail("wasm section length is truncated");
    const byte = bytes[at];
    at += 1;
    value |= (byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) return { value, at };
    shift += 7;
  }
}

function sectionsOf(bytes) {
  if (bytes.length < 8 || bytes.subarray(0, 4).toString("binary") !== "\0asm") fail("bloodtorch.wasm is not a wasm module");
  const sections = [];
  let at = 8;
  while (at < bytes.length) {
    const id = bytes[at];
    at += 1;
    const size = readLeb(bytes, at);
    at = size.at;
    const start = at;
    at += size.value;
    if (at > bytes.length) fail("wasm section overruns the module");
    let name = SECTION_NAMES[id] ?? `id${id}`;
    if (id === 0) {
      const custom = readLeb(bytes, start);
      name = `custom:${bytes.subarray(custom.at, custom.at + custom.value).toString("utf8")}`;
    }
    sections.push({ name, bytes: size.value });
  }
  return sections;
}

function benchBundle() {
  const bytes = fs.readFileSync(MODULE);
  const gzip = zlib.gzipSync(bytes, { level: 9 });
  console.error(`bundle raw ${bytes.length}`);
  console.error(`bundle gzip ${gzip.length}`);
  for (const section of sectionsOf(bytes)) console.error(`section ${section.name} ${section.bytes}`);
  if (gzip.length > GZIP_BUDGET) fail(`gzip size ${gzip.length} exceeds PB-9 ${GZIP_BUDGET}`);
  return [
    constant("bundle", { stage: "raw" }, "bytes", bytes.length),
    constant("bundle", { stage: "gzip" }, "bytes", gzip.length),
  ];
}

function hostInfo() {
  const cpus = os.cpus();
  if (cpus.length === 0) fail("this machine cannot be described");
  return {
    cpu: cpus[0].model,
    cores: cpus.length,
    memory_bytes: os.totalmem(),
    os: commandOutput("uname", ["-sr"]),
    runner: process.env.ImageOS || "local",
    js_engine: `Node ${process.versions.node}`,
  };
}

function snapshot(results, model) {
  const version = commandOutput("env", ["-u", "BLOOD_TOOLCHAIN_ACTIVE", "blood", "--version"], buildEnv());
  const words = version.split(" ");
  if (words.length < 2) fail("blood --version did not report a version");
  return {
    schema: "bloodtorch.bench.v1",
    protocol: "v0.1",
    created: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
    source: {
      commit: commandOutput("git", ["rev-parse", "HEAD"]),
      dirty: commandOutput("git", ["status", "--porcelain"]).length > 0,
    },
    toolchain: {
      blood: words[1],
      cpu_target: process.env.BLOOD_CPU || "default",
      flags: ["--release"],
    },
    target: "wasm32-unknown-unknown",
    host: hostInfo(),
    model,
    results,
  };
}

function writeSnapshot(document, out) {
  const text = `${JSON.stringify(document, null, 2)}\n`;
  if (out) fs.writeFileSync(out, text);
  else process.stdout.write(text);
}

function main() {
  const options = parseArgs(process.argv.slice(2));
  if (!options) {
    console.error(USAGE);
    process.exit(2);
  }
  buildModule();
  const results = [];
  let model = null;
  if (needsModel(options.only)) {
    const protocol = loadProtocol();
    model = loadModelInfo();
    const files = loadFiles(MODEL_DIR);
    const runtime = instantiate(files);
    const { exports, view } = runtime;
    const tokenizer = openTokenizer(exports, view, files.get("tokenizer.json"));
    const handle = exports.bt_model_open(MAX_SEQ);
    if (handle === 0n) fail(`model open failed: ${lastError(exports, view)}`);
    const wantPrefill = (options.only ?? "prefill") === "prefill";
    const wantDecode = (options.only ?? "decode") === "decode";
    const wantMemory = (options.only ?? "memory") === "memory";
    if (wantMemory) results.push(constant("memory", { stage: "load" }, "bytes", runtime.memory().buffer.byteLength));
    if (wantPrefill) {
      for (const prompt of protocol.prefill) {
        results.push(benchPrefill(exports, view, handle, prompt, promptOf(exports, view, tokenizer, prompt.input_ids)));
      }
    }
    let text = null;
    if (wantDecode || wantMemory) {
      text = promptOf(exports, view, tokenizer, protocol.decode.input_ids);
      const golden = decodeIds(exports, view, tokenizer, protocol.decode.output_ids);
      if (wantDecode) results.push(benchDecode(exports, view, handle, protocol.decode, text, golden));
      else {
        const run = generate(exports, view, handle, text, protocol.decode.new_tokens);
        checkGolden(run.bytes, golden);
      }
    }
    if (wantMemory) {
      const afterDecode = runtime.memory().buffer.byteLength;
      results.push(constant("memory", { stage: "decode" }, "bytes", afterDecode));
      const config = JSON.parse(files.get("config.json").toString("utf8"));
      results.push(constant("memory", { stage: "kv" }, "bytes", kvBytes(config, protocol.max_seq)));
      generate(exports, view, handle, text, 8);
      if (runtime.memory().buffer.byteLength > afterDecode) {
        fail(`PB-8: linear memory grew from ${afterDecode} to ${runtime.memory().buffer.byteLength} during decode`);
      }
    }
    if (exports.bt_model_close(handle) !== 0) fail("model close failed");
    if ((options.only ?? "encode") === "encode") results.push(benchEncode(exports, view, tokenizer));
    exports.bt_tokenizer_close(tokenizer);
    if ((options.only ?? "load") === "load") results.push(benchLoad(exports, view, files));
  }
  if ((options.only ?? "matmul") === "matmul") results.push(...benchMatmul());
  if ((options.only ?? "bundle") === "bundle") results.push(...benchBundle());
  writeSnapshot(snapshot(results, model), options.out);
}

main();
