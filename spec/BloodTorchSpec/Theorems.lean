import BloodTorchSpec.Attention
import BloodTorchSpec.Broadcast
import BloodTorchSpec.Layout

/-! The public theorems. `spec/README.md` states each in prose. -/

namespace BloodTorchSpec

/-! ### Layouts -/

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

/-! ### Broadcasting -/

/-- Associativity over `Option` includes failure: both groupings fail for the same inputs. -/
theorem dim_assoc (x y z : Nat) : (dim x y).bind (dim · z) = (dim y z).bind (dim x ·) := by
  unfold dim; repeat' split
  all_goals simp_all

theorem shape_nil_right (xs : List Nat) : shape xs [] = some xs := by cases xs <;> rfl

theorem shape_left (x y z : Nat) (xs ys zs : List Nat) :
    (shape (x :: xs) (y :: ys)).bind (shape · (z :: zs)) =
      ((dim x y).bind (dim · z)).bind fun d => ((shape xs ys).bind (shape · zs)).map (d :: ·) := by
  cases h1 : dim x y <;> cases h2 : shape xs ys <;> simp [shape, h1, h2]

theorem shape_right (x y z : Nat) (xs ys zs : List Nat) :
    (shape (y :: ys) (z :: zs)).bind (shape (x :: xs) ·) =
      ((dim y z).bind (dim x ·)).bind fun d => ((shape ys zs).bind (shape xs ·)).map (d :: ·) := by
  cases h1 : dim y z <;> cases h2 : shape ys zs <;> simp [shape, h1, h2]

/-- Broadcasting is associative, including which inputs fail. -/
theorem shape_assoc : ∀ xs ys zs : List Nat,
    (shape xs ys).bind (shape · zs) = (shape ys zs).bind (shape xs ·)
  | [], ys, zs => by simp [shape]
  | x :: xs, [], zs => by simp [shape]
  | x :: xs, y :: ys, [] => by simp [shape_nil_right]
  | x :: xs, y :: ys, z :: zs => by
      rw [shape_left, shape_right, dim_assoc, shape_assoc xs ys zs]

theorem dim_comm (x y : Nat) : dim x y = dim y x := by
  unfold dim; repeat' split
  all_goals simp_all

/-- Broadcasting is commutative. -/
theorem shape_comm : ∀ xs ys : List Nat, shape xs ys = shape ys xs
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | x :: xs, y :: ys => by simp only [shape]; rw [dim_comm, shape_comm xs ys]

theorem expandRev_dims : ∀ (as : Axes) (ds : List Nat), shape (as.map (·.dim)) ds = some ds →
    (expandRev as ds).map (·.dim) = ds
  | [], [], _ => rfl
  | a :: as, [], h => by simp [shape] at h
  | [], d :: ds, _ => by simp [expandRev, expandRev_dims [] ds rfl]
  | a :: as, d :: ds, h => by
      simp only [List.map_cons, shape, dim] at h
      have ih := expandRev_dims as ds
      simp only [expandRev, List.map_cons]
      split at h
      · split <;> simp_all
      · split at h <;> simp_all
        split at h <;> simp_all

/-- `expand` yields the requested shape whenever the layout's own shape broadcasts to it. -/
theorem expand_dims (l : Layout) (target : List Nat)
    (h : broadcastShape (l.axes.map (·.dim)) target = some target) :
    (l.expand target).axes.map (·.dim) = target := by
  have h' : shape ((l.axes.reverse).map (·.dim)) target.reverse = some target.reverse := by
    simp only [broadcastShape, Option.map_eq_some_iff] at h
    obtain ⟨r, hr, hrev⟩ := h
    rw [List.map_reverse, hr, ← hrev, List.reverse_reverse]
  simp only [Layout.expand, List.map_reverse, expandRev_dims _ _ h', List.reverse_reverse]

/-! ### Attention -/

variable {α : Type} [Scalar α]

/-- No position attends to a later one. -/
theorem causal (q : Vec α) (k : Nat → Vec α) (d i j : Nat) (h : i < j) : attnWeight q k d i j = 0 := by
  simp [attnWeight, weight, Nat.not_le.mpr h]

/-- `a` and `b` hold the same rows at positions `0..=i`. -/
def AgreeTo (i : Nat) (a b : Mat α) : Prop := ∀ p, p ≤ i → row a p = row b p

theorem build_congr {β : Type} {n : Nat} {f g : Nat → β} (h : ∀ i, i < n → f i = g i) :
    build n f = build n g := by
  unfold build
  congr 1
  exact List.map_congr_left fun i hi => h i (List.mem_range.mp hi)

theorem foldl_congr {β γ : Type} {f g : β → γ → β} :
    ∀ (l : List γ) (b : β), (∀ b, ∀ c ∈ l, f b c = g b c) → l.foldl f b = l.foldl g b
  | [], _, _ => rfl
  | c :: cs, b, h => by
      simp only [List.foldl_cons]
      rw [h b c (by simp)]
      exact foldl_congr cs _ fun b c hc => h b c (by simp [hc])

theorem attend_congr (q : Vec α) {k k' v v' : Nat → Vec α} (d : Nat) {i : Nat}
    (hk : ∀ j, j ≤ i → k j = k' j) (hv : ∀ j, j ≤ i → v j = v' j) :
    attend q k v d i = attend q k' v' d i := by
  have hp : probs q k d i = probs q k' d i := by
    unfold probs
    congr 1
    exact build_congr fun j hj => by rw [hk j (by omega)]
  unfold attend
  simp only [hp]
  refine foldl_congr _ _ fun acc j hj => ?_
  rw [hv j (by have := List.mem_range.mp hj; omega)]

omit [Scalar α] in
theorem row_build {n i : Nat} (f : Nat → Vec α) (h : i < n) : row (build n f) i = f i := by
  simp [row, build, h]

/-- Output row `i` depends only on inputs at positions `0..=i`, whatever follows them. -/
theorem causal_prefix (heads kvHeads d : Nat) {q k v q' k' v' : Mat α} {i : Nat}
    (hi : i < q.size) (hi' : i < q'.size)
    (hq : row q i = row q' i) (hk : AgreeTo i k k') (hv : AgreeTo i v v') :
    row (groupedAttention heads kvHeads d q k v) i =
      row (groupedAttention heads kvHeads d q' k' v') i := by
  have heads_eq (r : Nat) := attend_congr (head (row q' i) d r) d (i := i)
    (k := fun j => head (row k j) d (r / (heads / kvHeads)))
    (k' := fun j => head (row k' j) d (r / (heads / kvHeads)))
    (v := fun j => head (row v j) d (r / (heads / kvHeads)))
    (v' := fun j => head (row v' j) d (r / (heads / kvHeads)))
    (fun j hj => by simp only [hk j hj]) (fun j hj => by simp only [hv j hj])
  unfold groupedAttention
  rw [row_build _ hi, row_build _ hi']
  simp only [groupedRow, hq, heads_eq]

end BloodTorchSpec
