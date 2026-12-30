/-! Feasibility evidence for RFC-0013. Core Lean only, no Mathlib.
Check with: `lean docs/spec/evidence/ViewBounds.lean` on leanprover/lean4:v4.37.0. -/

structure Axis where
  dim : Nat
  stride : Nat

abbrev Axes := List Axis

/-- An index is valid when it has one in-range entry per axis. -/
def Valid : Axes → List Nat → Prop
  | [], [] => True
  | a :: as, i :: is => i < a.dim ∧ Valid as is
  | _, _ => False

/-- Element position relative to the layout offset. -/
def position : Axes → List Nat → Nat
  | a :: as, i :: is => i * a.stride + position as is
  | _, _ => 0

/-- Largest reachable position. -/
def span : Axes → Nat
  | [] => 0
  | a :: as => (a.dim - 1) * a.stride + span as

theorem position_le_span : ∀ (as : Axes) (is : List Nat), Valid as is → position as is ≤ span as
  | [], [], _ => by simp [position, span]
  | a :: as, i :: is, h => by
      have h1 : i ≤ a.dim - 1 := Nat.le_sub_one_of_lt h.1
      have h2 := Nat.mul_le_mul_right a.stride h1
      have h3 := position_le_span as is h.2
      simp only [position, span]; omega

/-- TEN-1 implies every valid index is inside the buffer. -/
theorem in_bounds (offset len : Nat) (as : Axes) (is : List Nat)
    (wf : offset + span as < len) (h : Valid as is) : offset + position as is < len := by
  have := position_le_span as is h; omega

/-- `transpose` and `permute` reorder axes, so they preserve the bound. -/
theorem span_perm {as bs : Axes} (h : as.Perm bs) : span as = span bs := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [span, ih]
  | swap => simp only [span]; omega
  | trans _ _ i1 i2 => exact i1.trans i2

def numel : List Nat → Nat
  | [] => 1
  | d :: ds => d * numel ds

def contiguous : List Nat → Axes
  | [] => []
  | d :: ds => ⟨d, numel ds⟩ :: contiguous ds

theorem numel_pos : ∀ ds : List Nat, (∀ d ∈ ds, 0 < d) → 0 < numel ds
  | [], _ => by simp [numel]
  | d :: ds, h => by
      have h1 := h d (by simp)
      have h2 := numel_pos ds (fun x hx => h x (by simp [hx]))
      exact Nat.mul_pos h1 h2

/-- A contiguous layout reaches exactly the last element, so `reshape` is in bounds. -/
theorem span_contiguous : ∀ ds : List Nat, (∀ d ∈ ds, 0 < d) →
    span (contiguous ds) + 1 = numel ds
  | [], _ => by simp [span, contiguous, numel]
  | d :: ds, h => by
      have ih := span_contiguous ds (fun x hx => h x (by simp [hx]))
      have hd := h d (by simp)
      obtain ⟨k, rfl⟩ : ∃ k, d = k + 1 := ⟨d - 1, by omega⟩
      simp only [span, contiguous, numel, Nat.add_sub_cancel, Nat.succ_mul]
      omega

/-- Broadcast of one dimension; `none` means incompatible. -/
def dim (x y : Nat) : Option Nat :=
  if x = y then some x else if x = 1 then some y else if y = 1 then some x else none

theorem dim_assoc (x y z : Nat) : (dim x y).bind (dim · z) = (dim y z).bind (dim x ·) := by
  unfold dim; repeat' split
  all_goals simp_all

/-- Broadcast of shapes stored last dimension first. -/
def shape : List Nat → List Nat → Option (List Nat)
  | [], ys => some ys
  | xs, [] => some xs
  | x :: xs, y :: ys => (dim x y).bind fun d => (shape xs ys).map (d :: ·)

theorem shape_nil_right (xs : List Nat) : shape xs [] = some xs := by cases xs <;> rfl

theorem shape_left (x y z : Nat) (xs ys zs : List Nat) :
    (shape (x :: xs) (y :: ys)).bind (shape · (z :: zs)) =
      ((dim x y).bind (dim · z)).bind fun d => ((shape xs ys).bind (shape · zs)).map (d :: ·) := by
  cases h1 : dim x y <;> cases h2 : shape xs ys <;> simp [shape, h1, h2]

theorem shape_right (x y z : Nat) (xs ys zs : List Nat) :
    (shape (y :: ys) (z :: zs)).bind (shape (x :: xs) ·) =
      ((dim y z).bind (dim x ·)).bind fun d => ((shape ys zs).bind (shape xs ·)).map (d :: ·) := by
  cases h1 : dim y z <;> cases h2 : shape ys zs <;> simp [shape, h1, h2]

theorem shape_assoc : ∀ xs ys zs : List Nat,
    (shape xs ys).bind (shape · zs) = (shape ys zs).bind (shape xs ·)
  | [], ys, zs => by simp [shape]
  | x :: xs, [], zs => by simp [shape]
  | x :: xs, y :: ys, [] => by simp [shape_nil_right]
  | x :: xs, y :: ys, z :: zs => by
      rw [shape_left, shape_right, dim_assoc, shape_assoc xs ys zs]

/-- Attention weights are defined to be literal zero off the causal mask. -/
def weight {α : Type} [Zero α] (p : Nat → Nat → α) (i j : Nat) : α := if j ≤ i then p i j else 0

theorem causal {α : Type} [Zero α] (p : Nat → Nat → α) (i j : Nat) (h : i < j) : weight p i j = 0 := by
  simp [weight, Nat.not_le.mpr h]

#print axioms in_bounds
#print axioms span_contiguous
#print axioms shape_assoc
#print axioms causal
