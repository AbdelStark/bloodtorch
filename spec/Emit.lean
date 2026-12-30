import BloodTorchSpec

/-! Writes golden traces in the format `bloodtorch.trace.v1` of RFC-0014, one file per operation. -/

open BloodTorchSpec

/-! ### Inputs -/

/-- Linear congruential generator modulo 2^32. The top 24 bits of each state give a value in
[-1, 1) that `Float32` represents exactly. -/
abbrev Gen := StateM UInt32

def next : Gen Float32 := do
  let s := (← get) * 1664525 + 1013904223
  set s
  return Float32.ofNat (s >>> 8).toNat / 8388608 - 1

def randVec (n : Nat) : Gen (Vec Float32) := (List.range n).toArray.mapM fun _ => next
def randMat (rows cols : Nat) : Gen (Mat Float32) := (List.range rows).toArray.mapM fun _ => randVec cols

/-! ### Trace documents -/

structure Tensor where
  name : String
  shape : List Nat
  data : Array Float32

structure Case where
  op : String
  name : String
  attrs : List (String × String) := []
  inputs : List Tensor
  outputs : List Tensor

def vec (name : String) (x : Vec Float32) : Tensor := ⟨name, [x.size], x⟩
def mat (name : String) (cols : Nat) (x : Mat Float32) : Tensor := ⟨name, [x.size, cols], x.flatten⟩

def quote (s : String) : String := s!"\"{s}\""

/-- Eight lowercase hexadecimal digits, most significant first (TR-1). -/
def hex (x : Float32) : String :=
  String.ofList ((List.range 8).map fun i => Nat.digitChar (x.toBits.toNat / 16 ^ (7 - i) % 16))

def Tensor.json (t : Tensor) : String :=
  let bits := ", ".intercalate (t.data.toList.map (quote ∘ hex))
  s!"\{\"name\": {quote t.name}, \"dtype\": \"f32\", \"shape\": {t.shape}, \"bits\": [{bits}]}"

def Case.json (c : Case) : String :=
  let attrs := ", ".intercalate (c.attrs.map fun (k, v) => s!"{quote k}: {v}")
  let tensors (ts : List Tensor) := ",\n        ".intercalate (ts.map Tensor.json)
  s!"    \{
      \"op\": {quote c.op},
      \"case\": {quote c.name},
      \"attrs\": \{{attrs}},
      \"inputs\": [
        {tensors c.inputs}
      ],
      \"outputs\": [
        {tensors c.outputs}
      ]
    }"

def document (cases : List Case) : String :=
  s!"\{
  \"schema\": \"bloodtorch.trace.v1\",
  \"producer\": \{\"name\": \"lean\", \"version\": {quote Lean.versionString}, \"platform\": {quote System.Platform.target}},
  \"cases\": [
{",\n".intercalate (cases.map Case.json)}
  ]
}\n"

/-! ### Cases. Reduced dimensions are at most 64, as T-OP requires. -/

/-- Shapes for row-wise operations: below, at, and above a multiple of the sixteen lanes. -/
def rowShapes : List (Nat × Nat) := [(1, 1), (2, 16), (3, 33), (1, 64)]

def rowCases (op : String) (attrs : List (String × String)) (f : Vec Float32 → Vec Float32) :
    Gen (List Case) :=
  rowShapes.mapM fun (m, d) => do
    let x ← randMat m d
    return { op, name := s!"{m}x{d}", attrs, inputs := [mat "x" d x], outputs := [mat "out" d (x.map f)] }

def eps : Float32 := 1e-5
def epsAttr : String × String := ("eps", "1e-5")

def sumCases : Gen (List Case) := [1, 15, 16, 17, 33, 64].mapM fun n => do
  let x ← randVec n
  return { op := "sum", name := s!"{n}", inputs := [vec "x" x], outputs := [⟨"out", [], #[sum x]⟩] }

def dotCases : Gen (List Case) := [1, 16, 33, 64].mapM fun n => do
  let a ← randVec n
  let b ← randVec n
  return { op := "dot", name := s!"{n}", inputs := [vec "a" a, vec "b" b], outputs := [⟨"out", [], #[dot a b]⟩] }

def matShapes : List (Nat × Nat × Nat) := [(1, 1, 1), (2, 16, 3), (3, 33, 5), (4, 64, 2)]

def matmulCases : Gen (List Case) := matShapes.mapM fun (m, k, n) => do
  let a ← randMat m k
  let b ← randMat k n
  return { op := "matmul", name := s!"{m}x{k}x{n}", inputs := [mat "a" k a, mat "b" n b],
           outputs := [mat "out" n (matmul a b n)] }

def linearCases : Gen (List Case) := do
  let cases ← matShapes.mapM fun (m, k, n) => [false, true].mapM fun biased => do
    let x ← randMat m k
    let w ← randMat n k
    let b ← randVec n
    let bias := if biased then some b else none
    return { op := "linear", name := s!"{m}x{k}x{n}{if biased then "_bias" else ""}"
             inputs := [mat "x" k x, mat "weight" k w] ++ bias.toList.map (vec "bias")
             outputs := [mat "out" n (linear x w bias)] }
  return cases.flatten

def rmsNormCases : Gen (List Case) := rowShapes.mapM fun (m, d) => do
  let x ← randMat m d
  let w ← randVec d
  return { op := "rms_norm", name := s!"{m}x{d}", attrs := [epsAttr], inputs := [mat "x" d x, vec "weight" w]
           outputs := [mat "out" d (x.map (rmsNorm · w eps))] }

def layerNormCases : Gen (List Case) := do
  let cases ← rowShapes.mapM fun (m, d) => [false, true].mapM fun affine => do
    let x ← randMat m d
    let w ← randVec d
    let b ← randVec d
    let (weight, bias) := if affine then (some w, some b) else (none, none)
    return { op := "layer_norm", name := s!"{m}x{d}{if affine then "_affine" else ""}", attrs := [epsAttr]
             inputs := mat "x" d x :: (weight.toList.map (vec "weight") ++ bias.toList.map (vec "bias"))
             outputs := [mat "out" d (x.map (layerNorm · weight bias eps))] }
  return cases.flatten

def ropeCases : Gen (List Case) := [(2, 0), (4, 1), (16, 7), (64, 31)].mapM fun (d, p) => do
  let x ← randVec d
  return { op := "rope", name := s!"{d}_at_{p}", attrs := [("theta", "10000"), ("position", s!"{p}")]
           inputs := [vec "x" x], outputs := [vec "out" (rope x (ropeAngles 10000 d p))] }

/-- Four query heads over two key and value heads, each of width 4. -/
def attentionCases : Gen (List Case) := [1, 2, 8].mapM fun n => do
  let q ← randMat n 16
  let k ← randMat n 8
  let v ← randMat n 8
  return { op := "attention", name := s!"{n}", attrs := [("num_heads", "4"), ("num_key_value_heads", "2")]
           inputs := [mat "q" 16 q, mat "k" 8 k, mat "v" 8 v]
           outputs := [mat "out" 16 (groupedAttention 4 2 4 q k v)] }

/-! A decoder with hidden size 16, 4 query and 2 key heads, and vocabulary 32. Tensors carry the
names of checkpoint parameters. -/

def config : Config Float32 := { heads := 4, kvHeads := 2, headDim := 4, theta := 10000, eps }

def configAttrs : List (String × String) :=
  [("num_attention_heads", "4"), ("num_key_value_heads", "2"), ("rope_theta", "10000"), ("rms_norm_eps", "1e-5")]

/-- Projection weights in [-1/4, 1/4). With full-range weights activations grow past 20, where one
unit in the last place approaches the absolute tolerance T-OP. -/
def randProj (rows cols : Nat) : Gen (Mat Float32) :=
  return (← randMat rows cols).map (·.map (· / 4))

def randLayer : Gen (DecoderLayer Float32) := do
  return { inputNorm := ← randVec 16, qProj := ← randProj 16 16, kProj := ← randProj 8 16, vProj := ← randProj 8 16
           oProj := ← randProj 16 16, postNorm := ← randVec 16, gateProj := ← randProj 32 16
           upProj := ← randProj 32 16, downProj := ← randProj 16 32 }

def layerWeights (pre : String) (l : DecoderLayer Float32) : List Tensor :=
  [ vec s!"{pre}input_layernorm.weight" l.inputNorm, mat s!"{pre}self_attn.q_proj.weight" 16 l.qProj,
    mat s!"{pre}self_attn.k_proj.weight" 16 l.kProj, mat s!"{pre}self_attn.v_proj.weight" 16 l.vProj,
    mat s!"{pre}self_attn.o_proj.weight" 16 l.oProj, vec s!"{pre}post_attention_layernorm.weight" l.postNorm,
    mat s!"{pre}mlp.gate_proj.weight" 16 l.gateProj, mat s!"{pre}mlp.up_proj.weight" 16 l.upProj,
    mat s!"{pre}mlp.down_proj.weight" 32 l.downProj ]

def probeTensors (ps : Probes Float32) : List Tensor :=
  ps.map fun (name, x) => mat name (row x 0).size x

def decoderLayerCases : Gen (List Case) := do
  let l ← randLayer
  let h ← randMat 8 16
  let (_, probes) := l.run config "layer" h
  return [{ op := "decoder_layer", name := "hidden16", attrs := configAttrs
            inputs := mat "hidden" 16 h :: layerWeights "" l, outputs := probeTensors probes }]

def modelCases : Gen (List Case) := do
  let embed ← randMat 32 16
  let layers := [← randLayer, ← randLayer]
  let norm ← randVec 16
  let lmHead ← randProj 32 16
  let ids := [3, 1, 4, 1, 5, 9, 2, 6]
  let probes := Model.run { config, embed, layers, norm, lmHead } ids
  return [{ op := "model", name := "two_layers", attrs := ("ids", s!"{ids}") :: configAttrs
            inputs := mat "model.embed_tokens.weight" 16 embed ::
              (layers.zipIdx.flatMap fun (l, i) => layerWeights s!"model.layers.{i}." l) ++
              [vec "model.norm.weight" norm, mat "lm_head.weight" 16 lmHead]
            outputs := probeTensors probes }]

/-- Every shape with at most `rank` dimensions of sizes 0 to 3. -/
def smallShapes : Nat → List (List Nat)
  | 0 => [[]]
  | rank + 1 => smallShapes rank ++ (indices (List.replicate (rank + 1) 4))

/-- A shape as three numbers aligned at the last, with -1 for each absent leading dimension. -/
def shapeRow (s : List Nat) : Vec Float32 :=
  (List.replicate (3 - s.length) (-1) ++ s.map Float32.ofNat).toArray

/-- The broadcast shape of every pair of small shapes. A trace holds tensors only, so row `i` of the
two inputs is a pair of shapes and row `i` of the output is their broadcast, or -2 throughout. -/
def broadcastCases : Gen (List Case) := do
  let pairs := (smallShapes 3).flatMap fun a => (smallShapes 3).map fun b => (a, b)
  let table (f : List Nat × List Nat → Vec Float32) := (pairs.map f).toArray
  return [{ op := "broadcast_shape", name := "every_pair", attrs := [("absent", "-1"), ("incompatible", "-2")]
            inputs := [mat "a" 3 (table fun p => shapeRow p.1), mat "b" 3 (table fun p => shapeRow p.2)]
            outputs := [mat "out" 3 (table fun (a, b) => ((broadcastShape a b).map shapeRow).getD #[-2, -2, -2])] }]

/-- File name, seed, and cases. Each file has its own seed, so adding one does not change the others. -/
def suites : List (String × UInt32 × Gen (List Case)) :=
  [ ("sum", 1, sumCases), ("dot", 2, dotCases), ("matmul", 3, matmulCases), ("linear", 4, linearCases),
    ("softmax", 5, rowCases "softmax" [] softmax), ("rms_norm", 6, rmsNormCases), ("layer_norm", 7, layerNormCases),
    ("silu", 8, rowCases "silu" [] silu),
    ("gelu", 9, return (← rowCases "gelu" [("approximate", quote "none")] gelu)),
    ("gelu_tanh", 10, rowCases "gelu" [("approximate", quote "tanh")] geluTanh),
    ("rope", 11, ropeCases), ("attention", 12, attentionCases), ("decoder_layer", 13, decoderLayerCases),
    ("model", 14, modelCases), ("broadcast_shape", 15, broadcastCases) ]

def main (args : List String) : IO UInt32 := do
  let ["--out", dir] := args
    | IO.eprintln "usage: emit --out <dir>"; return 2
  IO.FS.createDirAll dir
  for (name, seed, cases) in suites do
    IO.FS.writeFile s!"{dir}/{name}.json" (document (cases.run' seed))
  return 0
