import Mathlib

/-!
# TUCIP mathematical checks

Checked with Lean 4.33.1 and mathlib 0df444a360eaa60ab8c11dca51a86af692955474.
Run `lake env lean TUCIP.lean` from a project with that mathlib revision.

The results below concern exact real arithmetic. The force theorems take energy
symmetry and the directional derivative definition of force as hypotheses.
The QEq result assumes a positive semidefinite full Coulomb matrix.
This file does not model neural network weights, floating point, or GPU kernels.
-/

open Matrix Filter Topology
namespace TUCIP

abbrev V := Fin 3 → ℝ
abbrev Mat := Matrix (Fin 3) (Fin 3) ℝ
def rotate (Q S : Mat) := Q * S * Qᵀ
noncomputable def regularized (δ : ℝ) (S : Mat) := (max S.det δ)⁻¹ • S.adjugate

section Geometry
variable (Q : Mat) (h : Qᵀ * Q = 1)
include h

theorem parity : Q.det * Q.det = 1 := by
  simpa [det_mul] using congrArg Matrix.det h

theorem pairedTriples (A B : Mat) :
    (Q * A).det * (Q * B).det = A.det * B.det := by
  rw [det_mul, det_mul, mul_mul_mul_comm, parity Q h, one_mul]

theorem innerInvariant (v w : V) : (Q *ᵥ v) ⬝ᵥ (Q *ᵥ w) = v ⬝ᵥ w := by
  rw [dotProduct_mulVec, ← mulVec_transpose, mulVec_mulVec, h, one_mulVec]

theorem radial (g : ℝ → ℝ) (v : V) :
    g ((Q *ᵥ v) ⬝ᵥ (Q *ᵥ v)) • (Q *ᵥ v) = Q *ᵥ (g (v ⬝ᵥ v) • v) := by
  rw [innerInvariant Q h, mulVec_smul]

theorem composeRotate (A B : Mat) :
    rotate Q A * rotate Q B = rotate Q (A * B) := by
  unfold rotate
  rw [← mul_assoc, ← mul_assoc, mul_assoc _ Qᵀ Q, h, mul_one, mul_assoc Q A B]

theorem covariance (L : Mat) :
    rotate Q L * (rotate Q L)ᵀ = rotate Q (L * Lᵀ) := by
  have ht : (rotate Q L)ᵀ = rotate Q Lᵀ := by
    simp [rotate, Matrix.transpose_mul, mul_assoc]
  rw [ht, composeRotate Q h]

theorem traceInvariant (S : Mat) : (rotate Q S).trace = S.trace := by
  unfold rotate
  rw [trace_mul_cycle, h, one_mul]

theorem detInvariant (S : Mat) : (rotate Q S).det = S.det := by
  unfold rotate
  rw [det_mul, det_mul, det_transpose, mul_comm Q.det S.det, mul_assoc,
    parity Q h, mul_one]

/-- Only Q needs to be invertible. The result applies even to singular S. -/
theorem adjugateCovariant (k : Q * Qᵀ = 1) (S : Mat) :
    (rotate Q S).adjugate = rotate Q S.adjugate := by
  have a : Q.adjugate = Q.det • Qᵀ := by
    calc
      _ = Q.adjugate * (Q * Qᵀ) := by rw [k, mul_one]
      _ = _ := by rw [← mul_assoc, adjugate_mul, Matrix.smul_mul, one_mul]
  have b : Qᵀ.adjugate = Q.det • Q := by
    calc
      _ = Qᵀ.adjugate * (Qᵀ * Q) := by rw [h, mul_one]
      _ = _ := by rw [← mul_assoc, adjugate_mul, Matrix.smul_mul, one_mul, det_transpose]
  unfold rotate
  rw [adjugate_mul_distrib, adjugate_mul_distrib, a, b, ← mul_assoc,
    Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, parity Q h, one_smul]

theorem regularizedCovariant (k : Q * Qᵀ = 1) (δ : ℝ) (S : Mat) :
    regularized δ (rotate Q S) = rotate Q (regularized δ S) := by
  unfold regularized
  rw [detInvariant Q h, adjugateCovariant Q h k]
  unfold rotate
  rw [Matrix.mul_smul, Matrix.smul_mul]

theorem quadraticInvariant (S : Mat) (d : V) :
    (Q *ᵥ d) ⬝ᵥ (rotate Q S *ᵥ (Q *ᵥ d)) = d ⬝ᵥ (S *ᵥ d) := by
  have aux : rotate Q S *ᵥ (Q *ᵥ d) = Q *ᵥ (S *ᵥ d) := by
    unfold rotate
    rw [mulVec_mulVec, mul_assoc _ Qᵀ Q, h, mul_one, mulVec_mulVec]
  rw [aux, innerInvariant Q h]

theorem mahalanobis (k : Q * Qᵀ = 1) (δ : ℝ) (S : Mat) (d : V) :
    (Q *ᵥ d) ⬝ᵥ (regularized δ (rotate Q S) *ᵥ (Q *ᵥ d)) =
      d ⬝ᵥ (regularized δ S *ᵥ d) := by
  rw [regularizedCovariant Q h k, quadraticInvariant Q h]

end Geometry

theorem covariancePSD (L : Mat) : (L * Lᵀ).PosSemidef := by
  simpa only [conjTranspose_eq_transpose_of_trivial] using
    Matrix.posSemidef_self_mul_conjTranspose L

/-- The ordinary inverse is recovered for determinants at or above the positive floor. -/
theorem aboveFloor (δ : ℝ) (hd : 0 < δ) (S : Mat) (hs : δ ≤ S.det) :
    S * regularized δ S = 1 := by
  rw [regularized, max_eq_left hs, Matrix.mul_smul, mul_adjugate, smul_smul,
    inv_mul_cancel₀ (ne_of_gt (hd.trans_le hs)), one_smul]

section Forces
variable {n : ℕ}
abbrev Config (n : ℕ) := Fin n → V

def act (Q : Mat) (c : V) (X : Config n) : Config n := fun i => Q *ᵥ X i + c
def IsForce (E : Config n → ℝ) (R F : Config n) : Prop :=
  ∀ v : Config n, HasDerivAt (fun t : ℝ => E (R + t • v)) (-(∑ i, F i ⬝ᵥ v i)) 0

theorem forceCovariant (Q : Mat) (k : Q * Qᵀ = 1) (c : V)
    (E : Config n → ℝ) (hinv : ∀ X, E (act Q c X) = E X)
    (R F G : Config n) (hF : IsForce E R F) (hG : IsForce E (act Q c R) G) :
    ∀ i, G i = Q *ᵥ F i := by
  have eq (v : Config n) : ∑ i, G i ⬝ᵥ (Q *ᵥ v i) = ∑ i, F i ⬝ᵥ v i := by
    have path : (fun t : ℝ => E (act Q c R + t • (fun i => Q *ᵥ v i))) =
        (fun t : ℝ => E (R + t • v)) := by
      funext t
      rw [← hinv (R + t • v)]
      congr 1
      funext i
      simp only [act, Pi.add_apply, Pi.smul_apply, mulVec_add, mulVec_smul]
      abel
    have d := hG (fun i => Q *ᵥ v i)
    rw [path] at d
    exact neg_injective (d.unique (hF v))
  intro i
  have ht : Qᵀ *ᵥ G i = F i := by
    funext j
    have z := eq (Pi.single i (Pi.single j 1))
    simp [Pi.single_apply, apply_ite, dotProduct_single] at z
    rw [mulVec_transpose]
    exact z
  rw [← ht, mulVec_mulVec, k, one_mulVec]

theorem netForce (E : Config n → ℝ) (R F : Config n)
    (hF : IsForce E R F) (hinv : ∀ c : V, E (R + fun _ => c) = E R) :
    ∑ i, F i = 0 := by
  have eq (v : V) : (∑ i, F i) ⬝ᵥ v = 0 := by
    have p : (fun t : ℝ => E (R + t • (fun _ => v))) = fun _ => E R := by
      funext t
      exact hinv (t • v)
    have d := hF (fun _ => v)
    rw [p] at d
    rw [sum_dotProduct]
    exact neg_eq_zero.mp (d.unique (hasDerivAt_const (0 : ℝ) (E R)))
  funext i
  simpa using eq (Pi.single i 1)

end Forces

section Electrostatics

noncomputable def erf (x : ℝ) := 2 / Real.sqrt Real.pi * ∫ t in (0 : ℝ)..x, Real.exp (-(t^2))

theorem gaussianSelf (σ : ℝ) (hσ : 0 < σ) :
    Tendsto (fun r : ℝ => erf (r / Real.sqrt (2 * (σ^2 + σ^2))) / r)
      (𝓝[≠] 0) (𝓝 (1 / (Real.sqrt Real.pi * σ))) := by
  have root : Real.sqrt (2 * (σ^2 + σ^2)) = 2 * σ := by
    rw [show 2 * (σ^2 + σ^2) = (2 * σ)^2 by ring, Real.sqrt_sq (by positivity)]
  have hc : Continuous (fun t : ℝ => Real.exp (-(t^2))) := by fun_prop
  have hi := intervalIntegral.integral_hasDerivAt_right
    (hc.intervalIntegrable (μ := MeasureTheory.volume) 0 0)
    (hc.stronglyMeasurableAtFilter _ _) hc.continuousAt
  have he : HasDerivAt erf (2 / Real.sqrt Real.pi) 0 := by
    have proof := hi.const_mul (2 / Real.sqrt Real.pi)
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, neg_zero, Real.exp_zero, mul_one] at proof
    exact proof
  have hd : HasDerivAt (fun r : ℝ => erf (r / (2 * σ))) (1 / (Real.sqrt Real.pi * σ)) 0 := by
    have he' : HasDerivAt erf (2 / Real.sqrt Real.pi) ((0 : ℝ) / (2 * σ)) := by simpa
    have aux := he'.comp 0 ((hasDerivAt_id' (0 : ℝ)).div_const (2 * σ))
    rw [show 2 / Real.sqrt Real.pi * (1 / (2 * σ)) =
      1 / (Real.sqrt Real.pi * σ) by field_simp] at aux
    exact aux
  have zero : erf 0 = 0 := by simp [erf]
  rw [root]
  simpa [zero, div_eq_mul_inv, mul_comm] using hasDerivAt_iff_tendsto_slope_zero.mp hd

theorem qeqPositive {m : ℕ} (C : Matrix (Fin m) (Fin m) ℝ) (hc : C.PosSemidef)
    (η : Fin m → ℝ) (hη : ∀ i, 0 < η i) : (C + diagonal η).PosDef := by
  rw [add_comm]
  exact (Matrix.PosDef.diagonal hη).add_posSemidef hc

theorem projectedCharge {m : ℕ} (q w : Fin m → ℝ) (Q : ℝ) (hw : (∑ i, w i) ≠ 0) :
    (∑ i, (q i - w i * ((∑ j, q j) - Q) / (∑ j, w j))) = Q := by
  rw [Finset.sum_sub_distrib, ← Finset.sum_div, ← Finset.sum_mul]
  field_simp
  ring

end Electrostatics
end TUCIP
