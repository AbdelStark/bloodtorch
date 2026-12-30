/-! The arithmetic the operations are defined over. Theorems use only this structure, so they hold
for `Float32` too. See RFC-0013. -/

namespace BloodTorchSpec

class Scalar (α : Type) extends Zero α, One α, Add α, Sub α, Mul α, Div α, Neg α, Max α where
  exp : α → α
  sqrt : α → α
  sin : α → α
  cos : α → α
  tanh : α → α
  erf : α → α
  pow : α → α → α
  ofNat : Nat → α

/-- `2/√π · e^(-x²) · Σ 2ⁿ x^(2n+1) / (2n+1)!!` for `|x| < 6`, and `±1` beyond.

Every term has the sign of `x`, so the sum has no cancellation. At `|x| < 6` the terms omitted after
200 are below 1e-60, and 200 rounded additions of `Float` contribute a relative error below 1e-13.
At `|x| ≥ 6` the distance of `erf` from `±1` is below 3e-17. Rounding to `Float32` therefore
dominates: the result is within 0.51 units in the last place. -/
def erfFloat (x : Float) : Float :=
  if x.isNaN then x
  else if x ≥ 6 then 1
  else if x ≤ -6 then -1
  else
    let (_, total) := (List.range 200).foldl (init := (x, x)) fun (term, total) n =>
      let term := term * 2 * x * x / (2 * n.toFloat + 3)
      (term, total + term)
    2 / Float.sqrt 3.141592653589793 * Float.exp (-x * x) * total

instance : Scalar Float32 where
  zero := 0
  one := 1
  exp := Float32.exp
  sqrt := Float32.sqrt
  sin := Float32.sin
  cos := Float32.cos
  tanh := Float32.tanh
  erf x := (erfFloat x.toFloat).toFloat32
  pow := Float32.pow
  ofNat := Float32.ofNat

/-- Published values of the error function (Abramowitz and Stegun, table 7.1), rounded to `Float32`. -/
def erfTable : List (Float32 × Float32) :=
  [(0, 0), (0.1, 0.1124629160), (0.5, 0.5204998778), (1, 0.8427007929), (1.5, 0.9661051465),
    (2, 0.9953222650), (3, 0.9999779095), (-1, -0.8427007929)]

#guard erfTable.all fun (x, y) => Scalar.erf x == y
#guard (Scalar.erf (0 / 0 : Float32)).isNaN
#guard Scalar.erf (1 / 0 : Float32) == 1

end BloodTorchSpec
