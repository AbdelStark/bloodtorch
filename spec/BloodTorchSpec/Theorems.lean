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

theorem span_set {as : Axes} {k : Nat} {a : Axis} {start len : Nat} (ha : as[k]? = some a)
    (h : start + len ≤ a.dim) (h0 : 0 < len) :
    start * a.stride + span (as.set k ⟨len, a.stride⟩) ≤ span as := by
  induction as generalizing k with
  | nil => simp at ha
  | cons b bs ih =>
    cases k with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at ha
      subst ha
      have := Nat.mul_le_mul_right b.stride (show start + (len - 1) ≤ b.dim - 1 by omega)
      rw [Nat.add_mul] at this
      simp only [List.set_cons_zero, span]; omega
    | succ k =>
      have := ih (by simpa using ha)
      simp only [List.set_cons_succ, span]; omega

/-- `narrow` preserves TEN-1. -/
theorem narrow_in_bounds {l : Layout} {n k start len : Nat} {a : Axis}
    (wf : l.offset + span l.axes < n) (ha : l.axes[k]? = some a)
    (h : start + len ≤ a.dim) (h0 : 0 < len) :
    (l.narrow k start len).offset + span (l.narrow k start len).axes < n := by
  have := span_set ha h h0
  simp only [Layout.narrow, ha]; omega

theorem span_expandRev_le : ∀ (as : Axes) (ds : List Nat), span (expandRev as ds) ≤ span as
  | as, [] => by simp [expandRev]
  | [], d :: ds => by
      have := span_expandRev_le [] ds
      simp only [expandRev, span] at *; omega
  | a :: as, d :: ds => by
      have := span_expandRev_le as ds
      simp only [expandRev, span]
      split <;> simp_all <;> omega

/-- Reading through a broadcast layout stays inside the original buffer. -/
theorem broadcast_position_in_bounds {l : Layout} {n : Nat} (shape is : List Nat)
    (wf : l.offset + span l.axes < n) (h : Valid (l.expand shape).axes is) :
    (l.expand shape).offset + position (l.expand shape).axes is < n := by
  refine in_bounds _ n _ is ?_ h
  have h1 := span_expandRev_le l.axes.reverse shape.reverse
  have h2 := span_perm (List.reverse_perm l.axes)
  have h3 := span_perm (List.reverse_perm (expandRev l.axes.reverse shape.reverse))
  simp only [Layout.expand]; omega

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
