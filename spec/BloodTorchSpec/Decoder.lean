import BloodTorchSpec.Attention

/-! A decoder-only model of the Llama family, evaluated on a whole sequence. See RFC-0011. -/

namespace BloodTorchSpec

structure Config (α : Type) where
  heads : Nat
  kvHeads : Nat
  headDim : Nat
  theta : α
  eps : α

/-- Weights of one layer. Matrices hold one output per row, as checkpoints do. -/
structure DecoderLayer (α : Type) where
  inputNorm : Vec α
  qProj : Mat α
  kProj : Mat α
  vProj : Mat α
  oProj : Mat α
  postNorm : Vec α
  gateProj : Mat α
  upProj : Mat α
  downProj : Mat α

structure Model (α : Type) where
  config : Config α
  embed : Mat α
  layers : List (DecoderLayer α)
  norm : Vec α
  lmHead : Mat α

/-- Values at the probe points of RFC-0011, in execution order. -/
abbrev Probes (α : Type) := List (String × Mat α)

variable {α : Type} [Scalar α]

def addRows (a b : Mat α) : Mat α :=
  build a.size fun i => build (row a i).size fun c => at0 (row a i) c + at0 (row b i) c

/-- Rotates every head of every row by the angles of its position. -/
def rotate (c : Config α) (heads : Nat) (x : Mat α) : Mat α :=
  build x.size fun p =>
    let angles := ropeAngles c.theta c.headDim p
    ((List.range heads).flatMap fun r => (rope (head (row x p) c.headDim r) angles).toList).toArray

def DecoderLayer.attention (l : DecoderLayer α) (c : Config α) (x : Mat α) : Mat α :=
  let q := rotate c c.heads (linear x l.qProj)
  let k := rotate c c.kvHeads (linear x l.kProj)
  linear (groupedAttention c.heads c.kvHeads c.headDim q k (linear x l.vProj)) l.oProj

def DecoderLayer.mlp (l : DecoderLayer α) (x : Mat α) : Mat α :=
  let gate := (linear x l.gateProj).map silu
  let up := linear x l.upProj
  linear (build x.size fun i => build (row up i).size fun c => at0 (row gate i) c * at0 (row up i) c)
    l.downProj

/-- Output of one layer, and its probes under `name`. -/
def DecoderLayer.run (l : DecoderLayer α) (c : Config α) (name : String) (h : Mat α) :
    Mat α × Probes α :=
  let a := h.map (rmsNorm · l.inputNorm c.eps)
  let attn := l.attention c a
  let h := addRows h attn
  let mlp := l.mlp (h.map (rmsNorm · l.postNorm c.eps))
  let h := addRows h mlp
  (h, [(s!"{name}.input_layernorm", a), (s!"{name}.self_attn", attn), (s!"{name}.mlp", mlp), (name, h)])

/-- Every probe for a token sequence. The last one is `logits`, one row per position. -/
def Model.run (m : Model α) (ids : List Nat) : Probes α :=
  let h := (ids.map (row m.embed)).toArray
  let (h, probes) := m.layers.zipIdx.foldl (init := (h, [("embed", h)])) fun (h, probes) (l, i) =>
    let (h, new) := l.run m.config s!"layers.{i}" h
    (h, probes ++ new)
  let h := h.map (rmsNorm · m.norm m.config.eps)
  probes ++ [("norm", h), ("logits", linear h m.lmHead)]

/-! Two layers, hidden size 16, 4 query and 2 key heads, vocabulary 32, with arbitrary weights. -/

private def testMat (seed rows cols : Nat) : Mat Float32 :=
  build rows fun i => build cols fun j => Float32.sin (Float32.ofNat (seed + i * cols + j))

private def testModel : Model Float32 where
  config := { heads := 4, kvHeads := 2, headDim := 4, theta := 10000, eps := 1e-5 }
  embed := testMat 1 32 16
  layers := (List.range 2).map fun l => {
    inputNorm := row (testMat (l + 2) 1 16) 0, qProj := testMat (l + 3) 16 16
    kProj := testMat (l + 4) 8 16, vProj := testMat (l + 5) 8 16, oProj := testMat (l + 6) 16 16
    postNorm := row (testMat (l + 7) 1 16) 0, gateProj := testMat (l + 8) 32 16
    upProj := testMat (l + 9) 32 16, downProj := testMat (l + 10) 16 32 }
  norm := row (testMat 12 1 16) 0
  lmHead := testMat 13 32 16

private def testLogits (ids : List Nat) : Mat Float32 := ((testModel.run ids).getLast?.map (·.2)).getD #[]

#guard (testModel.run [3, 1]).map (·.1) = ["embed",
  "layers.0.input_layernorm", "layers.0.self_attn", "layers.0.mlp", "layers.0",
  "layers.1.input_layernorm", "layers.1.self_attn", "layers.1.mlp", "layers.1", "norm", "logits"]
#guard (testLogits [3, 1, 4]).map (·.size) = #[32, 32, 32]
-- LM-2: the last token changes only the last row.
#guard
  let a := testLogits [3, 1, 4, 1, 5]
  let b := testLogits [3, 1, 4, 1, 9]
  a.pop == b.pop ∧ a.back? != b.back? ∧ a.all (·.all Float32.isFinite)

end BloodTorchSpec
