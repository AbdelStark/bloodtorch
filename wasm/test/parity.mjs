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
  if (!env.BLOOD_WASM_LD && fs.existsSync(homebrewLd)) env.BLOOD_WASM_LD = homebrewLd;
  const extras = [];
  if (env.BLOOD_CC) extras.push(path.dirname(env.BLOOD_CC));
  extras.push(path.join(os.homedir(), ".blood", "bin"));
  env.PATH = [...extras, env.PATH ?? ""].join(path.delimiter);
  return env;
}

function buildModule() {
  const blood = bloodBin();
  if (!fs.existsSync(blood)) fail(`blood not found: ${blood}`);
  const built = spawnSync(
    blood,
    ["build", "--target", "wasm32-unknown-unknown", "--emit", "cdylib", "-o", MODULE, "--release"],
    { cwd: WASM_DIR, env: buildEnv(), encoding: "utf8" },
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

function compareCase(instance, c, kernels, conversions) {
  const got = runCase(instance, c);
  if (got.problem) return got.problem;
  if (got.status < 0) return got.status === -2 ? "not implemented" : `status ${got.status}`;
  if (c.outputs.length !== 1) return `it has ${c.outputs.length} outputs instead of 1`;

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

function main() {
  buildModule();
  const expected = readJson(ABI);
  const bytes = fs.readFileSync(MODULE);
  checkAbi(bytes, expected);
  checkExtraImport(expected);

  const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes), {});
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
  const fingerprint = instance.exports.bt_fingerprint();
  console.log(`fingerprint ${fingerprint}`);
  if (passed + failed === 0) fail("no case ran");
  process.exit(failed > 0 ? 1 : 0);
}

main();
