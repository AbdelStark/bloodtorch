#!/usr/bin/env node
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const RUNNER = path.join(ROOT, "bench/wasm/run.mjs");
const SCHEMA = path.join(ROOT, "docs/schemas/bench.v1.json");

function fail(message) {
  console.error(message);
  process.exit(1);
}

function run(args, extra = {}) {
  return spawnSync(process.execPath, [RUNNER, ...args], {
    cwd: ROOT,
    encoding: "utf8",
    env: process.env,
    ...extra,
  });
}

function which(name) {
  for (const dir of (process.env.PATH ?? "").split(path.delimiter)) {
    const candidate = path.join(dir, name);
    if (fs.existsSync(candidate)) return candidate;
  }
  return null;
}

function blood(args) {
  const bin = which("blood") ?? path.join(os.homedir(), ".blood", "bin", "blood");
  return spawnSync(bin, args, { cwd: ROOT, encoding: "utf8", env: process.env });
}

function validateSnapshot(document) {
  const schema = JSON.parse(fs.readFileSync(SCHEMA, "utf8"));
  const problems = [];
  for (const key of schema.required) {
    if (!(key in document)) problems.push(`missing ${key}`);
  }
  if (document.schema !== "bloodtorch.bench.v1") problems.push("schema");
  if (document.protocol !== "v0.1") problems.push("protocol");
  if (document.target !== "wasm32-unknown-unknown") problems.push("target");
  if (typeof document.host?.js_engine !== "string" || document.host.js_engine.length === 0) problems.push("js_engine");
  if (!Array.isArray(document.results) || document.results.length === 0) problems.push("results");
  const names = new Set(["prefill", "decode", "matmul", "kernels", "memory", "load", "encode", "bundle"]);
  for (const result of document.results ?? []) {
    if (!names.has(result.name)) problems.push(`name ${result.name}`);
    if (result.skipped) continue;
    for (const key of ["unit", "iterations", "warmup", "batch", "samples", "median", "q1", "q3", "min", "max"]) {
      if (!(key in result)) problems.push(`${result.name} missing ${key}`);
    }
    if (!(result.median > 0)) problems.push(`${result.name} median`);
    const order = [result.min, result.q1, result.median, result.q3, result.max];
    if (order.some((value, i) => i > 0 && value < order[i - 1])) problems.push(`${result.name} order`);
    if (result.name === "decode" && !(result.p95 > 0)) problems.push("decode p95");
    if (result.name !== "decode" && "p95" in result) problems.push(`${result.name} p95`);
  }
  return problems;
}

function schemaCheck(file) {
  const uv = path.join(os.homedir(), ".local/bin/uv");
  const command = fs.existsSync(uv) ? uv : "uv";
  const ran = spawnSync(
    command,
    [
      "run",
      "--locked",
      "--directory",
      "tools",
      "python",
      "-c",
      "from fixtures import check_document, load; from pathlib import Path; import sys; problems = check_document(load(Path(sys.argv[1])));\nprint('\\n'.join(problems)); raise SystemExit(1 if problems else 0)",
      file,
    ],
    { cwd: ROOT, encoding: "utf8" },
  );
  if (ran.error || ran.status !== 0) fail(`schema validation failed\n${ran.stdout}${ran.stderr}`);
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "bt-wasm-bench-"));
const first = path.join(dir, "first.json");
const second = path.join(dir, "second.json");

const usage = run(["--only", "kernels"]);
if (usage.status !== 2) fail(`usage exit ${usage.status}`);

const ran = run(["--out", first]);
if (ran.status !== 0) fail(`run failed\n${ran.stdout}${ran.stderr}`);
if (!ran.stderr.includes("section ")) fail("bundle size breakdown was not printed");
const snapshot = JSON.parse(fs.readFileSync(first, "utf8"));
const problems = validateSnapshot(snapshot);
if (problems.length > 0) fail(`snapshot is invalid: ${problems.join(", ")}`);
schemaCheck(first);

const names = snapshot.results.map((result) => result.name);
for (const name of ["prefill", "decode", "memory", "load", "encode", "matmul", "bundle"]) {
  if (!names.includes(name)) fail(`snapshot is missing ${name}`);
}
const decode = snapshot.results.find((result) => result.name === "decode");
if (decode.samples !== 310) fail(`decode samples ${decode.samples}`);
const bundle = snapshot.results.filter((result) => result.name === "bundle");
if (bundle.length !== 2) fail("bundle needs raw and gzip results");
if (snapshot.model?.repo !== "HuggingFaceTB/SmolLM2-135M-Instruct") fail("snapshot model");

const again = run(["--out", second]);
if (again.status !== 0) fail(`second run failed\n${again.stdout}${again.stderr}`);
const compared = blood(["run", "--release", "bt.bench.main", "--", "compare", first, second]);
if (compared.status !== 0) fail(`compare refused two wasm runs\n${compared.stdout}${compared.stderr}`);
if (!compared.stdout.includes("decode")) fail("compare did not report decode");

const wrong = JSON.parse(fs.readFileSync(path.join(ROOT, "fixtures/llm/protocol.json"), "utf8"));
wrong.decode.output_ids[0] += 1;
const golden = path.join(dir, "protocol.json");
fs.writeFileSync(golden, JSON.stringify(wrong));
const rejected = run(["--only", "decode", "--out", path.join(dir, "wrong.json")], {
  env: { ...process.env, BLOODTORCH_BENCH_PROTOCOL: golden },
});
if (rejected.status !== 1) fail(`wrong golden exit ${rejected.status}`);
if (fs.existsSync(path.join(dir, "wrong.json"))) fail("wrong golden wrote a snapshot");
if (!rejected.stderr.includes("decode ids differ from the golden")) fail(rejected.stderr);

fs.rmSync(dir, { recursive: true, force: true });
console.log("wasm bench: all passed");
