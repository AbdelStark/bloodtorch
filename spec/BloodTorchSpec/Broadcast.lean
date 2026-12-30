/-! Broadcast shapes, by the rule NumPy and PyTorch use. See RFC-0003. -/

namespace BloodTorchSpec

/-- Broadcast of one dimension. `none` means that the sizes are incompatible. -/
def dim (x y : Nat) : Option Nat :=
  if x = y then some x else if x = 1 then some y else if y = 1 then some x else none

/-- Broadcast of shapes stored last dimension first, where they align. -/
def shape : List Nat → List Nat → Option (List Nat)
  | [], ys => some ys
  | xs, [] => some xs
  | x :: xs, y :: ys => (dim x y).bind fun d => (shape xs ys).map (d :: ·)

/-- Broadcast of shapes in their usual order. -/
def broadcastShape (a b : List Nat) : Option (List Nat) :=
  (shape a.reverse b.reverse).map List.reverse

#guard broadcastShape [3, 1] [1, 4] = some [3, 4]
#guard broadcastShape [2] [3] = none
#guard broadcastShape [2, 3] [2] = none
-- Unequal ranks align at the last dimension.
#guard broadcastShape [5, 1, 4] [3, 1] = some [5, 3, 4]
#guard broadcastShape [] [2, 3] = some [2, 3]
-- A size of 0 combines with 0 and 1 only.
#guard broadcastShape [0] [1] = some [0]
#guard broadcastShape [0] [0] = some [0]
#guard broadcastShape [0] [2] = none

end BloodTorchSpec
