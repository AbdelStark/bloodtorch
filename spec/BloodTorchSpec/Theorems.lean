import BloodTorchSpec.Layout

/-! The public theorems. `spec/README.md` states each in prose. -/

namespace BloodTorchSpec

theorem position_le_span : ∀ (as : Axes) (is : List Nat), Valid as is → position as is ≤ span as
  | [], [], _ => by simp [position, span]
  | a :: as, i :: is, h => by
      have h1 : i ≤ a.dim - 1 := Nat.le_sub_one_of_lt h.1
      have h2 := Nat.mul_le_mul_right a.stride h1
      have h3 := position_le_span as is h.2
      simp only [position, span]; omega

/-- TEN-1 implies that every valid index is inside the buffer. -/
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

/-- A layout with a zero-size dimension has no valid index, so `in_bounds` holds vacuously there. -/
theorem not_valid_of_zero_dim {as : Axes} {a : Axis} (ha : a ∈ as) (hz : a.dim = 0) :
    ∀ is, ¬ Valid as is := by
  induction ha with
  | head => intro is h; cases is with
    | nil => exact h
    | cons i is => have := h.1; omega
  | tail _ _ ih => intro is h; cases is with
    | nil => exact h
    | cons i is => exact ih is h.2

end BloodTorchSpec
