#!/usr/bin/env node
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const WASM_DIR = path.join(ROOT, "wasm");
const MODULE = path.join(WASM_DIR, "bloodtorch.wasm");
const ABI = path.join(WASM_DIR, "abi.json");
const EXTRA = path.join(WASM_DIR, "test", "extra_import.wasm");
const FIXTURES = path.join(ROOT, "fixtures");
const DTYPE = { f32: 0, f16: 1, bf16: 2 };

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

function buildModule(entry, out, cwd) {
  const blood = bloodBin();
  if (!fs.existsSync(blood)) fail(`blood not found: ${blood}`);
  const built = spawnSync(
    blood,
    ["build", ...entry, "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "-o", out, "--release"],
    { cwd, env: buildEnv(), encoding: "utf8" },
  );
  if (built.status !== 0) {
    fail(`wasm build failed\n${built.stdout}${built.stderr}`);
  }
}

function surface(bytes) {
  const module = new WebAssembly.Module(bytes);
  return {
    imports: WebAssembly.Module.imports(module)
      .map((item) => `${item.module}.${item.name}:${item.kind}`)
      .sort(),
    exports: WebAssembly.Module.exports(module)
      .map((item) => `${item.name}:${item.kind}`)
      .sort(),
  };
}

function sameList(got, want) {
  return got.length === want.length && got.every((item, i) => item === want[i]);
}

function checkAbi(bytes, expected) {
  const got = surface(bytes);
  if (!sameList(got.imports, expected.imports) || !sameList(got.exports, expected.exports)) {
    fail(
      `import or export list differs from wasm/abi.json\n` +
        `imports: ${JSON.stringify(got.imports)}\n` +
        `exports: ${JSON.stringify(got.exports)}`,
    );
  }
}

function checkExtraImport(expected) {
  const got = surface(fs.readFileSync(EXTRA));
  if (sameList(got.imports, expected.imports) && sameList(got.exports, expected.exports)) {
    fail("extra import fixture matched wasm/abi.json");
  }
}

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, "utf8"));
}

function digest(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

function loadOpsCases() {
  const manifest = readJson(path.join(FIXTURES, "manifest.json"));
  const cases = [];
  for (const file of manifest.files) {
    if (!file.path.startsWith("ops/")) continue;
    const bytes = fs.readFileSync(path.join(FIXTURES, file.path));
    if (bytes.length !== file.bytes || digest(bytes) !== file.sha256) {
      fail(`fixtures/${file.path}: differs from its digest in manifest.json`);
    }
    const trace = JSON.parse(bytes.toString("utf8"));
    if (trace.schema !== "bloodtorch.trace.v1") fail(`fixtures/${file.path}: unexpected schema`);
    cases.push(...trace.cases);
  }
  if (cases.length === 0) fail("no ops cases in the manifest");
  return cases;
}

function tolerance(id) {
  const table = readJson(path.join(FIXTURES, "tolerances.json"));
  const entry = table.tolerances.find((item) => item.id === id);
  if (!entry) fail(`tolerances.json: missing ${id}`);
  if (entry.rule === "exact") return { exact: true, limit: 0 };
  if (entry.rule === "absolute") return { exact: false, limit: entry.value };
  fail(`tolerances.json: ${id} is not exact or absolute`);
}

function pendingOps() {
  const list = readJson(path.join(FIXTURES, "pending.json"));
  return list.cases.filter((item) => item.suite === "ops");
}

function pendingTokenizer() {
  const list = readJson(path.join(FIXTURES, "pending.json"));
  return list.cases.filter((item) => item.suite === "tokenizer");
}

function loadTokenizerSuite() {
  const manifest = readJson(path.join(FIXTURES, "manifest.json"));
  const file = manifest.files.find((item) => item.path === "tokenizer/suite.json");
  if (!file) fail("fixtures/tokenizer/suite.json: not listed in manifest.json");
  const bytes = fs.readFileSync(path.join(FIXTURES, file.path));
  if (bytes.length !== file.bytes || digest(bytes) !== file.sha256) {
    fail("fixtures/tokenizer/suite.json: differs from its digest in manifest.json");
  }
  const suite = JSON.parse(bytes.toString("utf8"));
  if (suite.schema !== "bloodtorch.tokenizer.v1") fail("fixtures/tokenizer/suite.json: unexpected schema");
  if (suite.cases.length < 400) fail("fixtures/tokenizer/suite.json: fewer than 400 cases");
  return suite;
}

function loadTokenizerJson(directory, repo) {
  const models = readJson(path.join(FIXTURES, "models.json"));
  const model = models.models.find((item) => item.repo === repo);
  if (!model) fail(`fixtures/models.json: missing ${repo}`);
  const pinned = model.files.find((item) => item.path === "tokenizer.json");
  if (!pinned) fail(`fixtures/models.json: no digest for ${repo} tokenizer.json`);
  const file = path.join(ROOT, ".cache", "models", directory, "tokenizer.json");
  if (!fs.existsSync(file)) fail(`${file}: download the pinned tokenizer.json`);
  const bytes = fs.readFileSync(file);
  if (bytes.length !== pinned.bytes || digest(bytes) !== pinned.sha256) {
    fail(`${file}: differs from its digest in models.json`);
  }
  return bytes;
}

function openTokenizer(exports, json) {
  const ptr = alloc(exports, json.length, 1);
  new Uint8Array(exports.memory.buffer, ptr, json.length).set(json);
  let handle;
  try {
    handle = exports.bt_tokenizer_open(ptr, json.length);
  } catch (error) {
    exports.blood_free(ptr, json.length);
    fail(`tokenizer load trapped: ${error}`);
  }
  exports.blood_free(ptr, json.length);
  if (handle === 0n || handle === 0) fail("tokenizer.json is not supported");
  return handle;
}

function encodeIds(exports, handle, text) {
  const bytes = Buffer.from(text, "utf8");
  const textPtr = alloc(exports, Math.max(bytes.length, 1), 1);
  if (bytes.length > 0) new Uint8Array(exports.memory.buffer, textPtr, bytes.length).set(bytes);
  const cap = Math.max(bytes.length, 16);
  const idsPtr = alloc(exports, cap * 4, 4);
  let status;
  try {
    status = exports.bt_tokenizer_encode(handle, textPtr, bytes.length, idsPtr, cap);
  } catch (error) {
    exports.blood_free(textPtr, Math.max(bytes.length, 1));
    exports.blood_free(idsPtr, cap * 4);
    return { problem: `trapped: ${error}` };
  }
  const result = { status };
  if (status >= 0) {
    result.ids = Array.from(new Uint32Array(exports.memory.buffer, idsPtr, status));
  }
  exports.blood_free(textPtr, Math.max(bytes.length, 1));
  exports.blood_free(idsPtr, cap * 4);
  return result;
}

function compareTokenizerCase(exports, handles, c) {
  if (c.ids.length !== 2) return "ids are not for both checkpoints";
  for (const expected of c.ids) {
    const handle = handles[expected.model];
    if (handle === undefined) return `ids name ${expected.model}`;
    const got = encodeIds(exports, handle, c.text);
    if (got.problem) return `${expected.model} ${got.problem}`;
    if (got.status < 0) return `${expected.model} status ${got.status}`;
    if (got.ids.length !== expected.ids.length) {
      return `${expected.model} has ${got.ids.length} ids instead of ${expected.ids.length}`;
    }
    for (let i = 0; i < got.ids.length; i++) {
      if (got.ids[i] !== expected.ids[i]) {
        return `${expected.model} differs at ${i}, got ${got.ids[i]}, want ${expected.ids[i]}`;
      }
    }
  }
  return null;
}

function f32FromBits(bits) {
  const buf = Buffer.alloc(4);
  buf.writeUInt32LE(bits >>> 0);
  return buf.readFloatLE();
}

function widen(hex, dtype) {
  const bits = Number.parseInt(hex, 16) >>> 0;
  if (dtype === "f32") return f32FromBits(bits);
  if (dtype === "bf16") return f32FromBits((bits << 16) >>> 0);
  const sign = (bits & 0x8000) << 16;
  let exp = (bits >> 10) & 0x1f;
  let frac = bits & 0x3ff;
  let out;
  if (exp === 0) {
    if (frac === 0) out = sign;
    else {
      exp = 113;
      while ((frac & 0x400) === 0) {
        frac <<= 1;
        exp -= 1;
      }
      out = sign | (exp << 23) | ((frac & 0x3ff) << 13);
    }
  } else if (exp === 31) {
    out = sign | 0x7f800000 | (frac << 13);
  } else {
    out = sign | ((exp + 112) << 23) | (frac << 13);
  }
  return f32FromBits(out);
}

function largestError(got, want, exact) {
  let worst = 0;
  for (let i = 0; i < got.length; i++) {
    const a = got[i];
    const b = want[i];
    const aBits = Buffer.alloc(4);
    const bBits = Buffer.alloc(4);
    aBits.writeFloatLE(a);
    bBits.writeFloatLE(b);
    if (aBits.readUInt32LE() === bBits.readUInt32LE() || (Number.isNaN(a) && Number.isNaN(b))) continue;
    let error = Math.abs(a - b);
    if (Number.isNaN(error) || (exact && error === 0)) error = Number.POSITIVE_INFINITY;
    if (error > worst) worst = error;
  }
  return worst;
}

function alloc(exports, size, align) {
  const ptr = exports.blood_alloc(size, align) >>> 0;
  if (ptr === 0) fail(`blood_alloc failed for ${size} bytes`);
  return ptr;
}

function runCase(instance, c) {
  const exports = instance.exports;
  const text = Buffer.from(JSON.stringify(c));
  const count = Math.max(1, ...c.outputs.map((item) => item.bits.length));
  const textPtr = alloc(exports, text.length, 1);
  const metaPtr = alloc(exports, 16 * 4, 4);
  const outPtr = alloc(exports, count * 4, 4);
  new Uint8Array(exports.memory.buffer, textPtr, text.length).set(text);
  let status;
  try {
    status = exports.bt_run_case(textPtr, text.length, metaPtr, 16, outPtr, count);
  } catch (error) {
    exports.blood_free(textPtr, text.length);
    exports.blood_free(metaPtr, 64);
    exports.blood_free(outPtr, count * 4);
    return { problem: `trapped: ${error}` };
  }
  const result = { status };
  if (status >= 0) {
    const meta = new Uint32Array(exports.memory.buffer, metaPtr, 16);
    const rank = meta[0];
    result.shape = Array.from(meta.slice(1, 1 + rank));
    result.dtype = meta[1 + rank];
    result.values = Float32Array.from(new Float32Array(exports.memory.buffer, outPtr, status));
  }
  exports.blood_free(textPtr, text.length);
  exports.blood_free(metaPtr, 64);
  exports.blood_free(outPtr, count * 4);
  return result;
}

// The module returns the first output that a case lists, so each one is asked for alone.
function compareCase(instance, c, kernels, conversions) {
  for (const output of c.outputs) {
    const problem = compareOutput(instance, { ...c, outputs: [output] }, kernels, conversions);
    if (problem) return problem;
  }
  return null;
}

function compareOutput(instance, c, kernels, conversions) {
  const got = runCase(instance, c);
  if (got.problem) return got.problem;
  if (got.status < 0) return got.status === -2 ? "not implemented" : `status ${got.status}`;

  const expected = c.outputs[0];
  if (got.shape.join(",") !== expected.shape.join(",") || got.dtype !== DTYPE[expected.dtype]) {
    return `output ${expected.name} has another shape or dtype`;
  }
  if (got.values.length !== expected.bits.length) {
    return `output ${expected.name} has another shape or dtype`;
  }
  const want = expected.bits.map((hex) => widen(hex, expected.dtype));
  const rule = c.op.startsWith("to_") ? conversions : kernels;
  const error = largestError(got.values, want, rule.exact);
  if (!(error <= rule.limit)) return `output ${expected.name} is out of tolerance`;
  return null;
}

// The suites of bloodtorch-parity, compiled to a module of their own: the published one has no autograd.
function runSuites() {
  const file = path.join(ROOT, "runs", "parity.wasm");
  fs.mkdirSync(path.dirname(file), { recursive: true });
  buildModule(["bt.bench.parity_wasm"], file, ROOT);
  const { exports } = new WebAssembly.Instance(new WebAssembly.Module(fs.readFileSync(file)), {});
  if (exports.__wasm_call_ctors) exports.__wasm_call_ctors();
  const lend = (bytes) => {
    const ptr = alloc(exports, bytes.length, 1);
    new Uint8Array(exports.memory.buffer, ptr, bytes.length).set(bytes);
    return [ptr, bytes.length];
  };
  const listed = readJson(path.join(FIXTURES, "manifest.json")).files.map((item) => item.path);
  let good = true;
  for (const [suite, folder] of [["grads", "grads/"], ["lean", "lean/"], ["llm", "tiny/"]]) {
    const paths = ["manifest.json", "tolerances.json", "pending.json", ...listed.filter((item) => item.startsWith(folder))];
    const files = Object.fromEntries(paths.map((item) => [item, fs.readFileSync(path.join(FIXTURES, item), "utf8")]));
    const out = lend(new Uint8Array(1 << 20));
    const length = exports.bt_parity(...lend(Buffer.from(suite)), ...lend(Buffer.from(JSON.stringify(files))), ...out);
    const text = Buffer.from(exports.memory.buffer, out[0], Math.abs(length)).toString();
    console.log(text.split("\n").filter((line) => !line.startsWith("        ")).join("\n"));
    if (length < 0 || !/: [1-9]\d* passed, 0 failed, \d+ pending$/.test(text)) good = false;
  }
  return good;
}

function main() {
  buildModule([], MODULE, WASM_DIR);
  const expected = readJson(ABI);
  const bytes = fs.readFileSync(MODULE);
  checkAbi(bytes, expected);
  checkExtraImport(expected);

  const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), {
    env: {
      bt_host_file_size: () => -1n,
      bt_host_file_read: () => -1,
      bt_host_now_ms: () => 0,
    },
  });
  if (instance.exports.__wasm_call_ctors) instance.exports.__wasm_call_ctors();

  const cases = loadOpsCases();
  const kernels = tolerance("T-OP");
  const conversions = tolerance("T-EXACT");
  const pending = pendingOps();
  const pendingKeys = new Set(pending.map((item) => `${item.op}/${item.case}`));
  let passed = 0;
  let failed = 0;
  let skipped = 0;
  let listed = 0;

  for (const c of cases) {
    const name = `${c.op}/${c.case}`;
    const problem = compareCase(instance, c, kernels, conversions);
    if (pendingKeys.has(name)) {
      listed += 1;
      if (problem) {
        skipped += 1;
        console.log(`pending ${name}: ${problem}`);
      } else {
        failed += 1;
        console.log(`FAIL    ${name}: passes, so remove it from pending.json`);
      }
    } else if (problem) {
      failed += 1;
      console.log(`FAIL    ${name}: ${problem}`);
    } else {
      passed += 1;
    }
  }

  if (listed !== pending.length) {
    failed += 1;
    console.log("FAIL    pending.json names a case of ops that does not exist, or one case twice");
  }
  console.log(`ops: ${passed} passed, ${failed} failed, ${skipped} pending`);

  const suite = loadTokenizerSuite();
  const handles = {
    "smollm2-135m-instruct": openTokenizer(
      instance.exports,
      loadTokenizerJson("smollm2-135m-instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    ),
    "qwen2.5-0.5b-instruct": openTokenizer(
      instance.exports,
      loadTokenizerJson("qwen2.5-0.5b-instruct", "Qwen/Qwen2.5-0.5B-Instruct"),
    ),
  };
  const pendingTokens = pendingTokenizer();
  const pendingTokenKeys = new Set(pendingTokens.map((item) => item.case));
  let tokenPassed = 0;
  let tokenFailed = 0;
  let tokenSkipped = 0;
  let tokenListed = 0;
  for (const c of suite.cases) {
    const problem = compareTokenizerCase(instance.exports, handles, c);
    if (pendingTokenKeys.has(c.case)) {
      tokenListed += 1;
      if (problem) {
        tokenSkipped += 1;
        console.log(`pending ${c.case}: ${problem}`);
      } else {
        tokenFailed += 1;
        console.log(`FAIL    ${c.case}: passes, so remove it from pending.json`);
      }
    } else if (problem) {
      tokenFailed += 1;
      console.log(`FAIL    ${c.case}: ${problem}`);
    } else {
      tokenPassed += 1;
    }
  }
  if (tokenListed !== pendingTokens.length) {
    tokenFailed += 1;
    console.log("FAIL    pending.json names a case of tokenizer that does not exist, or one case twice");
  }
  for (const handle of Object.values(handles)) instance.exports.bt_tokenizer_close(handle);
  console.log(`tokenizer: ${tokenPassed} passed, ${tokenFailed} failed, ${tokenSkipped} pending`);

  const fingerprint = instance.exports.bt_fingerprint();
  console.log(`fingerprint ${fingerprint}`);
  if (passed + failed === 0) fail("no case ran");
  if (tokenPassed + tokenFailed === 0) fail("no tokenizer case ran");
  process.exit(!runSuites() || failed + tokenFailed > 0 ? 1 : 0);
}

main();
