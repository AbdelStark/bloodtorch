import BloodTorchSpec.Scalar

/-! Operations the kernels are judged against. Each follows the definition table of RFC-0004,
including evaluation order. Vectors are arrays; reading past the end gives zero. -/

namespace BloodTorchSpec

abbrev Vec (α : Type) := Array α
/-- Rows of equal length. -/
abbrev Mat (α : Type) := Array (Array α)

variable {α : Type}

def at0 [Zero α] (x : Vec α) (i : Nat) : α := x.getD i 0

/-- `n` values given by index. -/
def build (n : Nat) (f : Nat → α) : Array α := ((List.range n).map f).toArray

/-- NUM-1: sixteen lanes, a fixed combining tree, then the remaining terms in order. -/
def sum [Zero α] [Add α] (x : Vec α) : α :=
  let body := x.size - x.size % 16
  let s := (List.range body).foldl (init := Array.replicate 16 (0 : α)) fun s i =>
    s.modify (i % 16) (· + at0 x i)
  let v j := (at0 s j + at0 s (j + 4)) + (at0 s (j + 8) + at0 s (j + 12))
  (List.range' body (x.size % 16)).foldl (init := (v 0 + v 1) + (v 2 + v 3)) fun acc i => acc + at0 x i

variable [Scalar α]

def dot (a b : Vec α) : α := sum (build a.size fun i => at0 a i * at0 b i)

/-- `out[i, j] = dot(x[i], w[j]) + bias[j]`. -/
def linear (x w : Mat α) (bias : Option (Vec α) := none) : Mat α :=
  x.map fun row => build w.size fun j =>
    let y := dot row (w.getD j #[])
    match bias with
    | none => y
    | some b => y + at0 b j

/-- `out[i, j] = dot(a[i], b[.., j])`, for `b` with `n` columns. -/
def matmul (a b : Mat α) (n : Nat) : Mat α :=
  a.map fun row => build n fun j => dot row (b.map (at0 · j))

def softmax (x : Vec α) : Vec α :=
  let m := x.foldl max (at0 x 0)
  let e := x.map fun v => Scalar.exp (v - m)
  let total := sum e
  e.map (· / total)

def rmsNorm (x weight : Vec α) (eps : α) : Vec α :=
  let scale := 1 / Scalar.sqrt (sum (x.map fun v => v * v) / Scalar.ofNat x.size + eps)
  build x.size fun i => at0 x i * scale * at0 weight i

def layerNorm (x : Vec α) (weight bias : Option (Vec α)) (eps : α) : Vec α :=
  let d := Scalar.ofNat x.size
  let mean := sum x / d
  let var := sum (x.map fun v => (v - mean) * (v - mean)) / d
  let denom := Scalar.sqrt (var + eps)
  build x.size fun i =>
    let y := (at0 x i - mean) / denom
    let y := match weight with | none => y | some w => y * at0 w i
    match bias with | none => y | some b => y + at0 b i

def silu (x : Vec α) : Vec α := x.map fun v => v * (1 / (1 + Scalar.exp (-v)))

def half : α := 1 / Scalar.ofNat 2

def gelu (x : Vec α) : Vec α :=
  x.map fun v => half * v * (1 + Scalar.erf (v / Scalar.sqrt (Scalar.ofNat 2)))

/-- `√(2/π)`, written as the quotient of integers that `Float32` represents exactly. -/
def sqrtTwoOverPi : α := Scalar.ofNat 13386282 / Scalar.ofNat 16777216

def geluTanh (x : Vec α) : Vec α :=
  let c := Scalar.ofNat 44715 / Scalar.ofNat 1000000
  x.map fun v => half * v * (1 + Scalar.tanh (sqrtTwoOverPi * (v + c * (v * v * v))))

/-- Angles of one position: `p / theta^(2j / d)` for each `j < d/2`. -/
def ropeAngles (theta : α) (d p : Nat) : Vec α :=
  build (d / 2) fun j =>
    Scalar.ofNat p * (1 / Scalar.pow theta (Scalar.ofNat (2 * j) / Scalar.ofNat d))

/-- Split-half rotation of one head: `x * cos + (-b, a) * sin` for halves `(a, b)` of `x`. -/
def rope (x angles : Vec α) : Vec α :=
  let h := x.size / 2
  build x.size fun i =>
    let t := at0 angles (i % h)
    let r := if i < h then -(at0 x (i + h)) else at0 x (i - h)
    at0 x i * Scalar.cos t + r * Scalar.sin t

/-! The combining tree. Over integers the order is invisible, so the last checks use terms that
record it. -/

#guard sum (#[] : Vec Int) = 0
#guard sum (#[7] : Vec Int) = 7
#guard sum (build 16 fun i => (i : Int)) = 120
#guard sum (build 17 fun i => (i : Int)) = 136
#guard sum (build 67 fun i => (i * i : Int)) = 98021

/-- A sum with its bracketing. -/
inductive Term | zero | leaf (i : Nat) | add (a b : Term) deriving DecidableEq
instance : Zero Term := ⟨.zero⟩
instance : Add Term := ⟨.add⟩

#guard
  let lane j := Term.add .zero (.leaf j)
  let v j := (lane j + lane (j + 4)) + (lane (j + 8) + lane (j + 12))
  sum (build 17 Term.leaf) = ((v 0 + v 1) + (v 2 + v 3)) + .leaf 16

#guard (sqrtTwoOverPi : Float32) == 0.7978845608028654
#guard softmax (#[3, 3, 3, 3] : Vec Float32) == #[0.25, 0.25, 0.25, 0.25]
-- Subtracting the maximum keeps large inputs finite.
#guard softmax (#[10000, 10000] : Vec Float32) == #[0.5, 0.5]
#guard linear (#[#[1, 2]] : Mat Float32) #[#[3, 4], #[5, 6]] (some #[1, 0]) == #[#[12, 17]]
#guard matmul (#[#[1, 2]] : Mat Float32) #[#[3, 4], #[5, 6]] 2 == #[#[13, 16]]
#guard silu (#[0] : Vec Float32) == #[0]
#guard gelu (#[0] : Vec Float32) == #[0] ∧ geluTanh (#[0] : Vec Float32) == #[0]
#guard layerNorm (#[1, 3] : Vec Float32) none none 0 == #[-1, 1]
#guard rmsNorm (#[3, 4, 0, 0] : Vec Float32) #[1, 1, 1, 2] 0 == #[3 * 0.4, 4 * 0.4, 0, 0]
-- Position 0 is the identity.
#guard rope (#[1, 2, 3, 4] : Vec Float32) (ropeAngles 10000 4 0) == #[1, 2, 3, 4]

end BloodTorchSpec
-- Isolation check.
