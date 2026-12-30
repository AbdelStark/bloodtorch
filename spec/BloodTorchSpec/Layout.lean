/-! Strided layouts: which buffer positions an index can reach. See RFC-0003 and RFC-0013. -/

namespace BloodTorchSpec

/-- One dimension of a layout. The stride counts elements. -/
structure Axis where
  dim : Nat
  stride : Nat
  deriving Repr, DecidableEq

abbrev Axes := List Axis

/-- An index is valid when it has exactly one in-range entry per axis. -/
def Valid : Axes → List Nat → Prop
  | [], [] => True
  | a :: as, i :: is => i < a.dim ∧ Valid as is
  | _, _ => False

instance instDecidableValid : (as : Axes) → (is : List Nat) → Decidable (Valid as is)
  | [], [] => .isTrue trivial
  | [], _ :: _ => .isFalse id
  | _ :: _, [] => .isFalse id
  | a :: as, i :: is => by
      have := instDecidableValid as is
      unfold Valid
      infer_instance

/-- Element position relative to the layout offset. -/
def position : Axes → List Nat → Nat
  | a :: as, i :: is => i * a.stride + position as is
  | _, _ => 0

/-- Largest position a valid index reaches, when every dimension is positive. -/
def span : Axes → Nat
  | [] => 0
  | a :: as => (a.dim - 1) * a.stride + span as

/-- Number of elements of a shape. -/
def numel : List Nat → Nat
  | [] => 1
  | d :: ds => d * numel ds

/-- Row-major layout without gaps. -/
def contiguous : List Nat → Axes
  | [] => []
  | d :: ds => ⟨d, numel ds⟩ :: contiguous ds

/-- Axes together with the position of the first element. -/
structure Layout where
  offset : Nat
  axes : Axes
  deriving Repr, DecidableEq

/-- Keep `len` entries of axis `k`, starting at entry `start`. -/
def Layout.narrow (l : Layout) (k start len : Nat) : Layout :=
  match l.axes[k]? with
  | none => l
  | some a => ⟨l.offset + start * a.stride, l.axes.set k ⟨len, a.stride⟩⟩

/-- Broadcast expansion with axes and sizes stored last dimension first: an axis of size 1 becomes
one of the requested size with stride 0, and so does a missing leading axis. -/
def expandRev : Axes → List Nat → Axes
  | as, [] => as
  | [], d :: ds => ⟨d, 0⟩ :: expandRev [] ds
  | a :: as, d :: ds => (if a.dim = 1 then ⟨d, 0⟩ else a) :: expandRev as ds

/-- Read a layout as if it had a larger shape, without copying. -/
def Layout.expand (l : Layout) (shape : List Nat) : Layout :=
  ⟨l.offset, (expandRev l.axes.reverse shape.reverse).reverse⟩

/-- Every index of a shape, in row-major order. -/
def indices : List Nat → List (List Nat)
  | [] => [[]]
  | d :: ds => (List.range d).flatMap fun i => (indices ds).map (i :: ·)

/-! A 2 by 3 tensor, and its transpose over the same buffer. -/

#guard contiguous [2, 3] = [⟨2, 3⟩, ⟨3, 1⟩]
#guard (indices [2, 3]).map (position (contiguous [2, 3])) = [0, 1, 2, 3, 4, 5]
#guard (indices [3, 2]).map (position (contiguous [2, 3]).reverse) = [0, 3, 1, 4, 2, 5]
#guard span (contiguous [2, 3]).reverse = 5
#guard Valid (contiguous [2, 3]) [1, 2]
#guard ¬ Valid (contiguous [2, 3]) [2, 0]
#guard ¬ Valid (contiguous [2, 3]) [1]
-- A scalar has one index, the empty one.
#guard contiguous [] = [] ∧ Valid [] [] ∧ numel [] = 1

-- Rows 1 and 2 of a 4 by 3 tensor.
#guard Layout.narrow ⟨0, contiguous [4, 3]⟩ 0 1 2 = ⟨3, [⟨2, 3⟩, ⟨3, 1⟩]⟩
-- Column 2 of the same tensor.
#guard Layout.narrow ⟨0, contiguous [4, 3]⟩ 1 2 1 = ⟨2, [⟨4, 3⟩, ⟨1, 1⟩]⟩
-- A 3 by 1 tensor read as 2 by 3 by 4.
#guard Layout.expand ⟨5, contiguous [3, 1]⟩ [2, 3, 4] = ⟨5, [⟨2, 0⟩, ⟨3, 1⟩, ⟨4, 0⟩]⟩
#guard (indices [3, 2]).map (position (Layout.expand ⟨0, contiguous [3, 1]⟩ [3, 2]).axes) = [0, 0, 1, 1, 2, 2]

end BloodTorchSpec
