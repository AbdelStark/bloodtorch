import BloodTorchSpec.Ops

/-! Causal attention. The weight from a position to a later one is the literal zero, by a condition on
indices, not a small number left by an exponential. See RFC-0004 and RFC-0013. -/

namespace BloodTorchSpec

variable {α : Type}

def row (m : Mat α) (i : Nat) : Vec α := m.getD i #[]

/-- The causal mask. -/
def weight [Zero α] (p : Vec α) (i j : Nat) : α := if j ≤ i then at0 p j else 0

variable [Scalar α]

/-- Softmax over the scores of positions `0..=i`; later positions take no part in it. -/
def probs (q : Vec α) (k : Nat → Vec α) (d i : Nat) : Vec α :=
  softmax (build (i + 1) fun j => dot q (k j) / Scalar.sqrt (Scalar.ofNat d))

/-- Weight from position `i`, with query `q`, to position `j`, for one head of width `d`. -/
def attnWeight (q : Vec α) (k : Nat → Vec α) (d i j : Nat) : α := weight (probs q k d i) i j

/-- Output of one head at position `i`: value rows added in increasing position, each scaled by
`attnWeight q k d i j`. The probabilities are computed once per row. -/
def attend (q : Vec α) (k v : Nat → Vec α) (d i : Nat) : Vec α :=
  let p := probs q k d i
  (List.range (i + 1)).foldl (init := build d fun _ => 0) fun acc j =>
    build d fun c => at0 acc c + weight p i j * at0 (v j) c

/-- The part of a row that belongs to head `r`, when heads of width `d` lie side by side. -/
def head (x : Vec α) (d r : Nat) : Vec α := build d fun c => at0 x (r * d + c)

/-- Position `i` of grouped-query attention. Query head `r` reads key and value head
`r / (heads / kvHeads)`. -/
def groupedRow (heads kvHeads d : Nat) (q k v : Mat α) (i : Nat) : Vec α :=
  ((List.range heads).flatMap fun r =>
    let g := r / (heads / kvHeads)
    (attend (head (row q i) d r) (fun j => head (row k j) d g) (fun j => head (row v j) d g) d i).toList
  ).toArray

def groupedAttention (heads kvHeads d : Nat) (q k v : Mat α) : Mat α :=
  build q.size (groupedRow heads kvHeads d q k v)

private def eye : Mat Float32 := #[#[1, 0], #[0, 1]]

-- Position 0 can attend only to itself, so its output is the first value row.
#guard row (groupedAttention 1 1 2 eye eye #[#[5, 6], #[7, 8]]) 0 == #[5, 6]
-- Query heads 0 and 1 read value head 0; heads 2 and 3 read value head 1.
#guard groupedAttention 4 2 1 (#[#[1, 2, 3, 4]] : Mat Float32) #[#[1, 1]] #[#[10, 20]]
  == #[#[10, 10, 20, 20]]
-- Equal scores share the weight among the visible positions only.
#guard (List.range 3).map (attnWeight (#[0] : Vec Float32) (fun _ => #[1]) 1 1) == [0.5, 0.5, 0]

end BloodTorchSpec
