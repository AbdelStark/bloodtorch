import BloodTorchSpec.Theorems

/-! Prints the axioms behind every theorem. `tools/ci/spec_audit.py` compares the output with
`spec/axioms.txt`. An unproved claim appears here as `sorryAx`, even when it is buried in a lemma. -/

open BloodTorchSpec

#print axioms position_le_span
#print axioms in_bounds
#print axioms span_perm
#print axioms numel_pos
#print axioms span_contiguous
#print axioms span_set
#print axioms narrow_in_bounds
#print axioms span_expandRev_le
#print axioms broadcast_position_in_bounds
#print axioms not_valid_of_zero_dim
#print axioms dim_assoc
#print axioms shape_nil_right
#print axioms shape_left
#print axioms shape_right
#print axioms shape_assoc
#print axioms dim_comm
#print axioms shape_comm
#print axioms expandRev_dims
#print axioms expand_dims
#print axioms causal
#print axioms build_congr
#print axioms foldl_congr
#print axioms attend_congr
#print axioms row_build
#print axioms causal_prefix
