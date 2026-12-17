import Mathlib

/-!
# The optimization step

Lean 4.37 + Mathlib, no `sorry`, standard axioms only (see the `#print axioms` lines at the end).

`h = Real.binEntropy` is the natural-log binary entropy, `H2 = h / log 2` the one in bits,
`f = h ^ 2`.

Part 1.  `F1 … F4` are `f', f'', f''', f''''` on `(0,1)`; `B_pos` is the key inequality
`(1/2) x²(1-x)² f'''' > 0` on `(0, 1/2)`.  From it, `pair_improve`: two unequal positive
coordinates can always be improved at fixed sum.  Then `optimization_step`:

  max { √(∑ H₂(xᵢ)²) : xᵢ ∈ [0, 1/2], ∑ xᵢ ≤ γ } = max_{1 ≤ m ≤ k} √m · H₂(min(γ/m, 1/2))

for every `k ≥ 1`, `γ ≥ 0` (stated with `IsGreatest`, so the maximum is attained).

Part 2.  `E x = x h'(x)/h(x)` is strictly decreasing on `(0, 1/2]` (`E_anti`), with
`E(1/5) > 1/2 > E(1/4)` (these are `4⁶ > 5⁵` and `3⁵ < 4⁴`).  `gam m` is the switch point
between candidates `m` and `m+1`: `m/5 < gam m < (m+1)/4`, `gam m < gam (m+1)`,
`tie_iff`/`tie_phi` (the two candidates are equal exactly at `γ = gam m`), and
`switch_iff_phi`: for `γ > 0`, `m` is the unique maximizer over `[1,k]` iff
`γ_{m-1} < γ < γ_m` (no lower condition for `m = 1`, no upper one for `m = k`).
`plateau_phi`: `Φ_k(γ) = √k` for `γ ≥ k/2` and `Φ_k(γ) < √k` for `γ < k/2`.
-/

open Real Set

noncomputable section

namespace ModularWalshOpt

/-- `L x = log (1 - x) - log x`, the derivative of the binary entropy. -/
def L (x : ℝ) : ℝ := log (1 - x) - log x

/-- `P x = x (1 - x)`. -/
def P (x : ℝ) : ℝ := x * (1 - x)

/-- One coordinate of the objective: squared natural-log binary entropy. -/
def f (x : ℝ) : ℝ := binEntropy x ^ 2

def F1 (x : ℝ) : ℝ := 2 * binEntropy x * L x
def F2 (x : ℝ) : ℝ := 2 * L x ^ 2 - 2 * binEntropy x / P x
def F3 (x : ℝ) : ℝ := -6 * L x / P x + 2 * binEntropy x * (1 - 2 * x) / P x ^ 2

/-- The bracket: `(1/2) P^2 f'''' = B`. -/
def B (x : ℝ) : ℝ :=
  3 - 2 * binEntropy x + 4 * (1 - 2 * x) * L x - 2 * binEntropy x * (1 - 2 * x) ^ 2 / P x

def F4 (x : ℝ) : ℝ := 2 * B x / P x ^ 2

lemma binEntropy_eq (x : ℝ) : binEntropy x = -x * log x - (1 - x) * log (1 - x) := by
  simp only [binEntropy, log_inv]; ring

section derivs

variable {x : ℝ}

lemma hasDerivAt_L (h0 : 0 < x) (h1 : x < 1) : HasDerivAt L (-1 / P x) x := by
  have hx0 : x ≠ 0 := h0.ne'
  have hx1 : 1 - x ≠ 0 := by intro h; linarith
  have hA : HasDerivAt (fun y => log (1 - y)) (-1 / (1 - x)) x := by
    have := ((hasDerivAt_id' x).const_sub 1).log hx1
    simpa using this
  have hB : HasDerivAt (fun y => log y) x⁻¹ x := hasDerivAt_log hx0
  have h := hA.sub hB
  have e : -1 / P x = -1 / (1 - x) - x⁻¹ := by
    unfold P; field_simp; ring
  rw [e]
  exact h

lemma hasDerivAt_h (h0 : 0 < x) (h1 : x < 1) : HasDerivAt binEntropy (L x) x :=
  hasDerivAt_binEntropy h0.ne' h1.ne

lemma hasDerivAt_P : HasDerivAt P (1 - 2 * x) x := by
  have h := (hasDerivAt_id' x).mul ((hasDerivAt_id' x).const_sub 1)
  have e : (1 - 2 * x) = 1 * (1 - x) + x * (-1) := by ring
  rw [e]
  exact h

lemma hasDerivAt_f (h0 : 0 < x) (h1 : x < 1) : HasDerivAt f (F1 x) x := by
  have h := (hasDerivAt_h h0 h1).pow 2
  have e : F1 x = ((2 : ℕ) : ℝ) * binEntropy x ^ (2 - 1) * L x := by
    unfold F1; norm_num
  rw [e]
  exact h

lemma hasDerivAt_F1 (h0 : 0 < x) (h1 : x < 1) : HasDerivAt F1 (F2 x) x := by
  have hP : P x ≠ 0 := by unfold P; have : 0 < 1 - x := by linarith
                          positivity
  have h := ((hasDerivAt_h h0 h1).const_mul 2).mul (hasDerivAt_L h0 h1)
  have e : F2 x = 2 * L x * L x + 2 * binEntropy x * (-1 / P x) := by
    unfold F2; field_simp; ring
  rw [e]
  exact h

lemma hasDerivAt_F2 (h0 : 0 < x) (h1 : x < 1) : HasDerivAt F2 (F3 x) x := by
  have hP : P x ≠ 0 := by unfold P; have : 0 < 1 - x := by linarith
                          positivity
  have hL2 := ((hasDerivAt_L h0 h1).pow 2).const_mul 2
  have hq := ((hasDerivAt_h h0 h1).const_mul 2).div (hasDerivAt_P (x := x)) hP
  have h := hL2.sub hq
  have e : F3 x = 2 * (((2 : ℕ) : ℝ) * L x ^ (2 - 1) * (-1 / P x))
      - (2 * L x * P x - 2 * binEntropy x * (1 - 2 * x)) / P x ^ 2 := by
    unfold F3; field_simp; ring
  rw [e]
  exact h

lemma hasDerivAt_F3 (h0 : 0 < x) (h1 : x < 1) : HasDerivAt F3 (F4 x) x := by
  have hP : P x ≠ 0 := by unfold P; have : 0 < 1 - x := by linarith
                          positivity
  have hP2 : P x ^ 2 ≠ 0 := pow_ne_zero 2 hP
  have hu : HasDerivAt (fun y : ℝ => 1 - 2 * y) (-2) x := by
    have := ((hasDerivAt_id' x).const_mul 2).const_sub 1
    simpa using this
  have hPsq : HasDerivAt (fun y => P y ^ 2) (((2 : ℕ) : ℝ) * P x ^ (2 - 1) * (1 - 2 * x)) x :=
    (hasDerivAt_P (x := x)).pow 2
  have hA := ((hasDerivAt_L h0 h1).const_mul (-6)).div (hasDerivAt_P (x := x)) hP
  have hB := (((hasDerivAt_h h0 h1).const_mul 2).mul hu).div hPsq hP2
  have h := hA.add hB
  have e : F4 x = ((-6) * (-1 / P x) * P x - (-6) * L x * (1 - 2 * x)) / P x ^ 2
      + ((2 * L x * (1 - 2 * x) + 2 * binEntropy x * (-2)) * P x ^ 2
        - 2 * binEntropy x * (1 - 2 * x) * (((2 : ℕ) : ℝ) * P x ^ (2 - 1) * (1 - 2 * x)))
        / (P x ^ 2) ^ 2 := by
    unfold F4 B; field_simp; ring
  rw [e]
  convert h using 1
  funext y
  simp only [Pi.add_apply, Pi.div_apply, Pi.mul_apply]
  unfold F3
  ring

end derivs

/-- Positivity of the bracket, i.e. `f'''' > 0` on `(0, 1/2)`. -/
lemma B_pos {x : ℝ} (h0 : 0 < x) (h1 : x < 1 / 2) : 0 < B x := by
  have hx1 : 0 < 1 - x := by linarith
  have hP : 0 < P x := by unfold P; positivity
  have hL : 0 ≤ L x := by
    unfold L; linarith [log_le_log h0 (by linarith : x ≤ 1 - x)]
  have hh_le : binEntropy x ≤ log 2 := binEntropy_le_log_two
  have hhL : binEntropy x = x * L x - log (1 - x) := by
    rw [binEntropy_eq]; unfold L; ring
  have hlog1 : -log (1 - x) ≤ x / (1 - x) := by
    have h := one_sub_inv_le_log_of_pos hx1
    have e : (1 - x)⁻¹ - 1 = x / (1 - x) := by field_simp; ring
    linarith
  set u := 1 - 2 * x with hu
  have hu0 : 0 ≤ u := by rw [hu]; linarith
  have hux : u ≤ 1 - x := by rw [hu]; linarith
  -- B * P, expanded
  have e1 : B x * P x = 3 * P x - 2 * binEntropy x * P x + 4 * u * L x * P x
      - 2 * binEntropy x * u ^ 2 := by
    unfold B; rw [hu]; field_simp
  have e2 : binEntropy x * P x ≤ log 2 * P x := mul_le_mul_of_nonneg_right hh_le hP.le
  have e3 : binEntropy x * u ^ 2 ≤ (x * L x + x / (1 - x)) * u ^ 2 :=
    mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg u)
  have e4 : 3 * P x - 2 * log 2 * P x + 4 * u * L x * P x - 2 * ((x * L x + x / (1 - x)) * u ^ 2)
      = x * ((3 - 2 * log 2) * (1 - x) + 2 * u * L x - 2 * (u ^ 2 / (1 - x))) := by
    unfold P; rw [hu]; field_simp; ring
  have hl2a : log 2 < 0.6931471808 := log_two_lt_d9
  have hl2b : 0.6931471803 < log 2 := log_two_gt_d9
  -- the bracket Q is positive, two cases
  have hQ : 0 < (3 - 2 * log 2) * (1 - x) + 2 * u * L x - 2 * (u ^ 2 / (1 - x)) := by
    rcases le_or_gt x (1 / 4) with hq | hq
    · -- x ≤ 1/4: u ≥ 1/2, L ≥ log 3, u^2/(1-x) ≤ 1 - x
      have hL3 : log 3 ≤ L x := by
        have h3 : log (3 * x) ≤ log (1 - x) := log_le_log (by positivity) (by linarith)
        rw [log_mul (by norm_num) h0.ne'] at h3
        unfold L; linarith
      have hlog3 : 0 < log 3 := log_pos (by norm_num)
      have h43 : 2 * log 2 - log 3 ≤ 1 / 3 := by
        have h := log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 4 / 3)
        rw [log_div (by norm_num) (by norm_num)] at h
        have h4 : log (4 : ℝ) = 2 * log 2 := by
          rw [show (4 : ℝ) = 2 ^ 2 by norm_num, log_pow]; norm_num
        linarith
      have huh : 1 / 2 ≤ u := by rw [hu]; linarith
      have huL : 1 / 2 * L x ≤ u * L x := mul_le_mul_of_nonneg_right huh hL
      have hu2 : u ^ 2 / (1 - x) ≤ 1 - x := by
        rw [div_le_iff₀ hx1]; nlinarith
      nlinarith
    · -- x > 1/4: u ≤ (2/3)(1-x), so u^2/(1-x) ≤ (4/9)(1-x)
      have hu23 : u ≤ 2 / 3 * (1 - x) := by rw [hu]; linarith
      have hu2 : u ^ 2 / (1 - x) ≤ 4 / 9 * (1 - x) := by
        rw [div_le_iff₀ hx1]; nlinarith
      have huL : 0 ≤ u * L x := mul_nonneg hu0 hL
      nlinarith
  have hBP : 0 < B x * P x := by
    have : 0 < x * ((3 - 2 * log 2) * (1 - x) + 2 * u * L x - 2 * (u ^ 2 / (1 - x))) :=
      mul_pos h0 hQ
    nlinarith
  exact pos_of_mul_pos_left hBP hP.le

lemma F4_pos {x : ℝ} (h0 : 0 < x) (h1 : x < 1 / 2) : 0 < F4 x := by
  have hP : 0 < P x := by unfold P; have : 0 < 1 - x := by linarith
                          positivity
  unfold F4
  have := B_pos h0 h1
  positivity

/-- `f''' = F3` is strictly increasing on `(0, 1/2)`. -/
lemma F3_strictMonoOn : StrictMonoOn F3 (Ioo 0 (1 / 2)) := by
  apply strictMonoOn_of_deriv_pos (convex_Ioo 0 (1 / 2))
  · intro y hy
    exact (hasDerivAt_F3 hy.1 (by linarith [hy.2])).continuousAt.continuousWithinAt
  · intro y hy
    rw [interior_Ioo] at hy
    rw [(hasDerivAt_F3 hy.1 (by linarith [hy.2])).deriv]
    exact F4_pos hy.1 hy.2

/-! ### Two coordinates: moving mass between them -/

/-- the objective restricted to two coordinates with total `s` -/
def g (s t : ℝ) : ℝ := f t + f (s - t)
def G1 (s t : ℝ) : ℝ := F1 t - F1 (s - t)
def G2 (s t : ℝ) : ℝ := F2 t + F2 (s - t)
def G3 (s t : ℝ) : ℝ := F3 t - F3 (s - t)

lemma f_continuous : Continuous f := by unfold f; fun_prop

section pair

variable {s t : ℝ}

lemma hasDerivAt_g (ht0 : 0 < t) (ht1 : t < 1) (hs0 : 0 < s - t) (hs1 : s - t < 1) :
    HasDerivAt (g s) (G1 s t) t := by
  have h := (hasDerivAt_f ht0 ht1).add ((hasDerivAt_f hs0 hs1).comp_const_sub s t)
  have e : G1 s t = F1 t + -F1 (s - t) := by unfold G1; ring
  rw [e]
  exact h

lemma hasDerivAt_G1 (ht0 : 0 < t) (ht1 : t < 1) (hs0 : 0 < s - t) (hs1 : s - t < 1) :
    HasDerivAt (G1 s) (G2 s t) t := by
  have h := (hasDerivAt_F1 ht0 ht1).sub ((hasDerivAt_F1 hs0 hs1).comp_const_sub s t)
  have e : G2 s t = F2 t - -F2 (s - t) := by unfold G2; ring
  rw [e]
  exact h

lemma hasDerivAt_G2 (ht0 : 0 < t) (ht1 : t < 1) (hs0 : 0 < s - t) (hs1 : s - t < 1) :
    HasDerivAt (G2 s) (G3 s t) t := by
  have h := (hasDerivAt_F2 ht0 ht1).add ((hasDerivAt_F2 hs0 hs1).comp_const_sub s t)
  have e : G3 s t = F3 t + -F3 (s - t) := by unfold G3; ring
  rw [e]
  exact h

/-- On `[c, d]` with `0 < c`, `d ≤ s/2`, `s - c ≤ 1/2`, the slope `G1 s = (g s)'` is strictly
concave.  This is where the sign of the fourth derivative of `f` enters. -/
lemma G1_strictConcaveOn {c d : ℝ} (hc : 0 < c) (hcd : c < d) (hds : d ≤ s / 2)
    (hsc : s - c ≤ 1 / 2) : StrictConcaveOn ℝ (Icc c d) (G1 s) := by
  have hpt : ∀ t ∈ Icc c d, 0 < t ∧ t < 1 ∧ 0 < s - t ∧ s - t < 1 := by
    intro t ht
    obtain ⟨h1, h2⟩ := ht
    refine ⟨by linarith, by linarith, by linarith, by linarith⟩
  have hG2anti : StrictAntiOn (G2 s) (Icc c d) := by
    apply strictAntiOn_of_deriv_neg (convex_Icc c d)
    · intro t ht
      obtain ⟨a1, a2, a3, a4⟩ := hpt t ht
      exact (hasDerivAt_G2 a1 a2 a3 a4).continuousAt.continuousWithinAt
    · intro t ht
      rw [interior_Icc] at ht
      obtain ⟨a1, a2, a3, a4⟩ := hpt t (Ioo_subset_Icc_self ht)
      rw [(hasDerivAt_G2 a1 a2 a3 a4).deriv]
      unfold G3
      have hlt : t < s - t := by linarith [ht.2]
      have ht' : t ∈ Ioo (0 : ℝ) (1 / 2) := ⟨a1, by linarith [ht.2]⟩
      have hst' : s - t ∈ Ioo (0 : ℝ) (1 / 2) := ⟨a3, by linarith [ht.1]⟩
      linarith [F3_strictMonoOn ht' hst' hlt]
  apply StrictAntiOn.strictConcaveOn_of_deriv (convex_Icc c d)
  · intro t ht
    obtain ⟨a1, a2, a3, a4⟩ := hpt t ht
    exact (hasDerivAt_G1 a1 a2 a3 a4).continuousAt.continuousWithinAt
  · rw [interior_Icc]
    intro a ha b hb hab
    obtain ⟨a1, a2, a3, a4⟩ := hpt a (Ioo_subset_Icc_self ha)
    obtain ⟨b1, b2, b3, b4⟩ := hpt b (Ioo_subset_Icc_self hb)
    rw [(hasDerivAt_G1 a1 a2 a3 a4).deriv, (hasDerivAt_G1 b1 b2 b3 b4).deriv]
    exact hG2anti (Ioo_subset_Icc_self ha) (Ioo_subset_Icc_self hb) hab

end pair

/-- A strictly concave function that is `≥ 0` at the left end and `= 0` at the right end
is `> 0` strictly inside. -/
lemma concave_pos_of_endpoints {φ : ℝ → ℝ} {c d : ℝ} (hφ : StrictConcaveOn ℝ (Icc c d) φ)
    (hcd : c < d) (hc : 0 ≤ φ c) (hd : φ d = 0) : ∀ t ∈ Ioo c d, 0 < φ t := by
  intro t ht
  have hdc : 0 < d - c := by linarith
  have hθ : 0 < (d - t) / (d - c) := div_pos (by linarith [ht.2]) hdc
  have hμ : 0 < (t - c) / (d - c) := div_pos (by linarith [ht.1]) hdc
  have hsum : (d - t) / (d - c) + (t - c) / (d - c) = 1 := by field_simp; ring
  have hcomb : ((d - t) / (d - c)) • c + ((t - c) / (d - c)) • d = t := by
    simp only [smul_eq_mul]; field_simp; ring
  have h := hφ.2 (left_mem_Icc.2 hcd.le) (right_mem_Icc.2 hcd.le) hcd.ne hθ hμ hsum
  rw [hcomb, smul_eq_mul, smul_eq_mul, hd] at h
  nlinarith [mul_nonneg hθ.le hc]

/-- A strictly concave function on `[c, e]` that is `< 0` at an inner point `d` and `= 0` at `e`
is `< 0` at `c`. -/
lemma concave_neg_left {φ : ℝ → ℝ} {c d e : ℝ} (hφ : StrictConcaveOn ℝ (Icc c e) φ)
    (hcd : c < d) (hde : d < e) (hd : φ d < 0) (he : φ e = 0) : φ c < 0 := by
  have hce : c < e := hcd.trans hde
  have hec : 0 < e - c := by linarith
  have hθ : 0 < (e - d) / (e - c) := div_pos (by linarith) hec
  have hμ : 0 < (d - c) / (e - c) := div_pos (by linarith) hec
  have hsum : (e - d) / (e - c) + (d - c) / (e - c) = 1 := by field_simp; ring
  have hcomb : ((e - d) / (e - c)) • c + ((d - c) / (e - c)) • e = d := by
    simp only [smul_eq_mul]; field_simp; ring
  have h := hφ.2 (left_mem_Icc.2 hce.le) (right_mem_Icc.2 hce.le) hce.ne hθ hμ hsum
  rw [hcomb, smul_eq_mul, smul_eq_mul, he] at h
  by_contra hcon
  rw [not_lt] at hcon
  nlinarith [mul_nonneg hθ.le hcon]

lemma F1_half : F1 (1 / 2) = 0 := by unfold F1 L; norm_num

lemma F1_pos {a : ℝ} (h0 : 0 < a) (h1 : a < 1 / 2) : 0 < F1 a := by
  unfold F1 L
  have hh := binEntropy_pos h0 (by linarith)
  have hl : log a < log (1 - a) := log_lt_log h0 (by linarith)
  have : 0 < log (1 - a) - log a := by linarith
  positivity

/-- **Two-coordinate lemma.**  If `0 < a < b ≤ 1/2`, some feasible pair with the same sum
does strictly better: either the equal split or the most lopsided split. -/
lemma pair_improve {a b : ℝ} (ha : 0 < a) (hab : a < b) (hb : b ≤ 1 / 2) :
    ∃ a' b', 0 ≤ a' ∧ a' ≤ 1 / 2 ∧ 0 ≤ b' ∧ b' ≤ 1 / 2 ∧ a' + b' = a + b ∧
      f a + f b < f a' + f b' := by
  set s := a + b with hs
  have hsa : s - a = b := by rw [hs]; ring
  have hgcont : Continuous (g s) := by
    unfold g; exact f_continuous.add (f_continuous.comp (continuous_const.sub continuous_id))
  have hG1mid : G1 s (s / 2) = 0 := by
    unfold G1; rw [show s - s / 2 = s / 2 by ring]; ring
  by_cases hG : 0 ≤ G1 s a
  · have hconc := G1_strictConcaveOn (s := s) ha (by linarith : a < s / 2) le_rfl
      (by linarith : s - a ≤ 1 / 2)
    have hpos := concave_pos_of_endpoints hconc (by linarith) hG hG1mid
    have hmono : StrictMonoOn (g s) (Icc a (s / 2)) := by
      apply strictMonoOn_of_deriv_pos (convex_Icc _ _) hgcont.continuousOn
      intro t ht
      rw [interior_Icc] at ht
      rw [(hasDerivAt_g (by linarith [ht.1]) (by linarith [ht.2]) (by linarith [ht.2])
        (by linarith [ht.1])).deriv]
      exact hpos t ht
    refine ⟨s / 2, s / 2, by linarith, by linarith, by linarith, by linarith, by ring, ?_⟩
    have h := hmono (left_mem_Icc.2 (by linarith)) (right_mem_Icc.2 (by linarith))
      (by linarith : a < s / 2)
    unfold g at h
    rw [hsa, show s - s / 2 = s / 2 by ring] at h
    exact h
  · rw [not_le] at hG
    have hb' : b < 1 / 2 := by
      rcases lt_or_eq_of_le hb with h | h
      · exact h
      · exfalso
        have e : G1 s a = F1 a - F1 b := by unfold G1; rw [hsa]
        rw [e, h, F1_half] at hG
        linarith [F1_pos ha (by linarith : a < 1 / 2)]
    set ℓ := max 0 (s - 1 / 2) with hℓ
    have hℓ0 : 0 ≤ ℓ := le_max_left _ _
    have hℓs : s - 1 / 2 ≤ ℓ := le_max_right _ _
    have hℓa : ℓ < a := max_lt ha (by linarith)
    have hℓhalf : ℓ ≤ 1 / 2 := max_le (by norm_num) (by linarith)
    have hneg : ∀ t ∈ Ioo ℓ a, G1 s t < 0 := by
      intro t ht
      have ht0 : 0 < t := lt_of_le_of_lt hℓ0 ht.1
      have hconc := G1_strictConcaveOn (s := s) ht0 (by linarith [ht.2] : t < s / 2) le_rfl
        (by linarith [ht.1] : s - t ≤ 1 / 2)
      exact concave_neg_left hconc ht.2 (by linarith : a < s / 2) hG hG1mid
    have hanti : StrictAntiOn (g s) (Icc ℓ a) := by
      apply strictAntiOn_of_deriv_neg (convex_Icc _ _) hgcont.continuousOn
      intro t ht
      rw [interior_Icc] at ht
      rw [(hasDerivAt_g (lt_of_le_of_lt hℓ0 ht.1) (by linarith [ht.2]) (by linarith [ht.2])
        (by linarith [ht.1])).deriv]
      exact hneg t ht
    refine ⟨ℓ, s - ℓ, hℓ0, hℓhalf, by linarith, by linarith, by ring, ?_⟩
    have h := hanti (left_mem_Icc.2 hℓa.le) (right_mem_Icc.2 hℓa.le) hℓa
    unfold g at h
    rw [hsa] at h
    exact h

/-! ### The `k`-coordinate problem -/

/-- the objective `∑ f (x i)` -/
def S {k : ℕ} (x : Fin k → ℝ) : ℝ := ∑ i, f (x i)

/-- the feasible set: every `x i ∈ [0, 1/2]` and `∑ x i ≤ γ` -/
def Feas (k : ℕ) (γ : ℝ) : Set (Fin k → ℝ) :=
  Set.pi univ (fun _ => Icc (0 : ℝ) (1 / 2)) ∩ {x | ∑ i, x i ≤ γ}

/-- the `m`-th candidate value: `m` equal coordinates `min (γ/m) (1/2)`, the rest `0` -/
def cand (γ : ℝ) (m : ℕ) : ℝ := m * f (min (γ / m) (1 / 2))

lemma mem_Feas {k : ℕ} {γ : ℝ} {x : Fin k → ℝ} :
    x ∈ Feas k γ ↔ (∀ i, 0 ≤ x i ∧ x i ≤ 1 / 2) ∧ ∑ i, x i ≤ γ := by
  simp only [Feas, Set.mem_inter_iff, Set.mem_univ_pi, Set.mem_Icc, Set.mem_ofPred_eq]

lemma f_nonneg (x : ℝ) : 0 ≤ f x := by unfold f; positivity

lemma f_zero : f 0 = 0 := by unfold f; simp

lemma f_monotoneOn : MonotoneOn f (Icc 0 (1 / 2)) := by
  intro x hx y hy hxy
  have hmono : MonotoneOn binEntropy (Icc 0 (1 / 2)) := by
    have := binEntropy_strictMonoOn.monotoneOn
    simpa [one_div] using this
  have h1 := hmono hx hy hxy
  have h0 : 0 ≤ binEntropy x := binEntropy_nonneg hx.1 (by linarith [hx.2])
  unfold f
  nlinarith

lemma feas_isCompact (k : ℕ) (γ : ℝ) : IsCompact (Feas k γ) := by
  apply (isCompact_univ_pi (fun _ => isCompact_Icc)).inter_right
  exact isClosed_le (continuous_finsetSum _ (fun i _ => continuous_apply i)) continuous_const

lemma S_continuous (k : ℕ) : Continuous (S (k := k)) := by
  unfold S
  exact continuous_finsetSum _ (fun i _ => f_continuous.comp (continuous_apply i))

lemma sum_two_change {k : ℕ} (u v : Fin k → ℝ) {i j : Fin k} (hij : i ≠ j)
    (h : ∀ l, l ≠ i → l ≠ j → v l = u l) :
    ∑ l, v l = ∑ l, u l - u i - u j + v i + v j := by
  have hju : j ∈ (Finset.univ : Finset (Fin k)).erase i :=
    Finset.mem_erase.2 ⟨Ne.symm hij, Finset.mem_univ j⟩
  have hu := Finset.add_sum_erase Finset.univ u (Finset.mem_univ i)
  have hv := Finset.add_sum_erase Finset.univ v (Finset.mem_univ i)
  have hu2 := Finset.add_sum_erase _ u hju
  have hv2 := Finset.add_sum_erase _ v hju
  have hrest : ∑ l ∈ ((Finset.univ : Finset (Fin k)).erase i).erase j, v l
      = ∑ l ∈ ((Finset.univ : Finset (Fin k)).erase i).erase j, u l := by
    apply Finset.sum_congr rfl
    intro l hl
    simp only [Finset.mem_erase] at hl
    exact h l hl.2.1 hl.1
  linarith

/-- At a maximizer, two positive coordinates cannot differ. -/
lemma no_unequal_pair {k : ℕ} {γ : ℝ} {x : Fin k → ℝ} (hx : x ∈ Feas k γ)
    (hmax : IsMaxOn S (Feas k γ) x) {i j : Fin k} (hi : 0 < x i) (hlt : x i < x j) : False := by
  have hx' := mem_Feas.mp hx
  have hij : i ≠ j := by rintro rfl; exact lt_irrefl _ hlt
  obtain ⟨a', b', ha0, ha1, hb0, hb1, hsum, hgt⟩ := pair_improve hi hlt (hx'.1 j).2
  set y : Fin k → ℝ := Function.update (Function.update x i a') j b' with hy
  have hyi : y i = a' := by rw [hy, Function.update_of_ne hij, Function.update_self]
  have hyj : y j = b' := by rw [hy, Function.update_self]
  have hyo : ∀ l, l ≠ i → l ≠ j → y l = x l := by
    intro l hli hlj; rw [hy, Function.update_of_ne hlj, Function.update_of_ne hli]
  have hyF : y ∈ Feas k γ := by
    rw [mem_Feas]
    refine ⟨fun l => ?_, ?_⟩
    · by_cases hlj : l = j
      · rw [hlj, hyj]; exact ⟨hb0, hb1⟩
      · by_cases hli : l = i
        · rw [hli, hyi]; exact ⟨ha0, ha1⟩
        · rw [hyo l hli hlj]; exact hx'.1 l
    · rw [sum_two_change x y hij hyo, hyi, hyj]; linarith [hx'.2]
  have hS : S y = S x - f (x i) - f (x j) + f a' + f b' := by
    unfold S
    rw [sum_two_change (fun l => f (x l)) (fun l => f (y l)) hij
      (fun l hli hlj => by simp only [hyo l hli hlj]), hyi, hyj]
  have hle := (isMaxOn_iff.mp hmax) y hyF
  linarith

lemma maximizer_equal {k : ℕ} {γ : ℝ} {x : Fin k → ℝ} (hx : x ∈ Feas k γ)
    (hmax : IsMaxOn S (Feas k γ) x) {i j : Fin k} (hi : 0 < x i) (hj : 0 < x j) :
    x i = x j := by
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hlt
  · exact no_unequal_pair hx hmax hi hlt
  · exact no_unequal_pair hx hmax hj hlt

/-- **Upper bound.** Every feasible value is at most one of the `k` candidates. -/
theorem upper_bound {k : ℕ} (hk : 1 ≤ k) {γ : ℝ} (hγ : 0 ≤ γ) {x : Fin k → ℝ}
    (hx : x ∈ Feas k γ) : ∃ m ∈ Finset.Icc 1 k, S x ≤ cand γ m := by
  have hne : (Feas k γ).Nonempty :=
    ⟨0, by rw [mem_Feas]; exact ⟨fun _ => ⟨le_rfl, by norm_num⟩, by simp [hγ]⟩⟩
  obtain ⟨xs, hxs, hmax⟩ := (feas_isCompact k γ).exists_isMaxOn hne (S_continuous k).continuousOn
  have hSx : S x ≤ S xs := (isMaxOn_iff.mp hmax) x hx
  have hxs' := mem_Feas.mp hxs
  set Pos := (Finset.univ : Finset (Fin k)).filter (fun i => 0 < xs i) with hPos
  rcases Finset.eq_empty_or_nonempty Pos with hP | ⟨i0, hi0⟩
  · refine ⟨1, Finset.mem_Icc.2 ⟨le_rfl, hk⟩, ?_⟩
    have hz : ∀ i, xs i = 0 := by
      intro i
      have hnot : ¬ (0 < xs i) := by
        intro h
        have hmem : i ∈ Pos := Finset.mem_filter.2 ⟨Finset.mem_univ i, h⟩
        rw [hP] at hmem
        simp at hmem
      exact le_antisymm (not_lt.mp hnot) (hxs'.1 i).1
    have h0 : S xs = 0 := by unfold S; simp [hz, f_zero]
    have hc : 0 ≤ cand γ 1 := by unfold cand; simpa using f_nonneg _
    linarith
  · have ht : 0 < xs i0 := (Finset.mem_filter.1 hi0).2
    set t := xs i0 with htdef
    have heq : ∀ i, 0 < xs i → xs i = t := fun i hi => maximizer_equal hxs hmax hi ht
    have hval : ∀ i, f (xs i) = if 0 < xs i then f t else 0 := by
      intro i
      split_ifs with h
      · rw [heq i h]
      · have : xs i = 0 := le_antisymm (not_lt.mp h) (hxs'.1 i).1
        rw [this, f_zero]
    have hxval : ∀ i, xs i = if 0 < xs i then t else 0 := by
      intro i
      split_ifs with h
      · exact heq i h
      · exact le_antisymm (not_lt.mp h) (hxs'.1 i).1
    have hSm : S xs = (Pos.card : ℝ) * f t := by
      unfold S
      rw [Finset.sum_congr rfl (fun i _ => hval i), Finset.sum_ite, Finset.sum_const_zero,
        add_zero, Finset.sum_const, nsmul_eq_mul]
    have hsum : ∑ i, xs i = (Pos.card : ℝ) * t := by
      rw [Finset.sum_congr rfl (fun i _ => hxval i), Finset.sum_ite, Finset.sum_const_zero,
        add_zero, Finset.sum_const, nsmul_eq_mul]
    have hm1 : 1 ≤ Pos.card := Finset.card_pos.2 ⟨i0, hi0⟩
    have hmk : Pos.card ≤ k := by
      have := Finset.card_filter_le (Finset.univ : Finset (Fin k)) (fun i => 0 < xs i)
      simpa using this
    have hmpos : (0 : ℝ) < Pos.card := by exact_mod_cast hm1
    have ht_le : t ≤ min (γ / Pos.card) (1 / 2) := by
      apply le_min
      · rw [le_div_iff₀ hmpos]; linarith [hxs'.2]
      · exact (hxs'.1 i0).2
    have hmin_mem : min (γ / Pos.card) (1 / 2) ∈ Icc (0 : ℝ) (1 / 2) :=
      ⟨le_min (div_nonneg hγ hmpos.le) (by norm_num), min_le_right _ _⟩
    have hft : f t ≤ f (min (γ / Pos.card) (1 / 2)) :=
      f_monotoneOn ⟨ht.le, (hxs'.1 i0).2⟩ hmin_mem ht_le
    refine ⟨Pos.card, Finset.mem_Icc.2 ⟨hm1, hmk⟩, ?_⟩
    calc S x ≤ S xs := hSx
      _ = (Pos.card : ℝ) * f t := hSm
      _ ≤ (Pos.card : ℝ) * f (min (γ / Pos.card) (1 / 2)) :=
          mul_le_mul_of_nonneg_left hft hmpos.le
      _ = cand γ Pos.card := rfl

/-- **Attainment.** Every candidate is the value of a feasible point. -/
theorem attained {k : ℕ} {γ : ℝ} (hγ : 0 ≤ γ) {m : ℕ} (hm : m ∈ Finset.Icc 1 k) :
    ∃ x ∈ Feas k γ, S x = cand γ m := by
  obtain ⟨hm1, hmk⟩ := Finset.mem_Icc.1 hm
  obtain ⟨T, -, hT⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset (Fin k)))
    (n := m) (by simpa using hmk)
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm1
  have hτ0 : 0 ≤ min (γ / m) (1 / 2) := le_min (div_nonneg hγ hmpos.le) (by norm_num)
  have hτ1 : min (γ / m) (1 / 2) ≤ 1 / 2 := min_le_right _ _
  have hτγ : (m : ℝ) * min (γ / m) (1 / 2) ≤ γ := by
    have h := min_le_left (γ / m) (1 / 2)
    rw [le_div_iff₀ hmpos] at h
    linarith
  refine ⟨fun i => if i ∈ T then min (γ / m) (1 / 2) else 0, ?_, ?_⟩
  · rw [mem_Feas]
    refine ⟨fun i => ?_, ?_⟩
    · by_cases hiT : i ∈ T
      · simp only [hiT, ite_true]; exact ⟨hτ0, hτ1⟩
      · simp only [hiT, ite_false]; exact ⟨le_rfl, by norm_num⟩
    · rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul, hT]
      exact hτγ
  · unfold S cand
    have hfx : ∀ i, f (if i ∈ T then min (γ / m) (1 / 2) else 0)
        = if i ∈ T then f (min (γ / m) (1 / 2)) else 0 := by
      intro i; split_ifs <;> simp [f_zero]
    rw [Finset.sum_congr rfl (fun i _ => hfx i), Finset.sum_ite_mem, Finset.univ_inter,
      Finset.sum_const, nsmul_eq_mul, hT]

/-! ### The statement in bits, with a square root -/

/-- binary entropy in bits -/
def H2 (x : ℝ) : ℝ := binEntropy x / log 2

lemma sum_H2_sq {k : ℕ} (x : Fin k → ℝ) : ∑ i, H2 (x i) ^ 2 = S x / (log 2) ^ 2 := by
  unfold S H2 f
  rw [Finset.sum_div]
  exact Finset.sum_congr rfl (fun i _ => by rw [div_pow])

lemma cand_H2 {γ : ℝ} (hγ : 0 ≤ γ) (m : ℕ) :
    √(m : ℝ) * H2 (min (γ / m) (1 / 2)) = √(cand γ m / (log 2) ^ 2) := by
  have hl : 0 < log 2 := log_pos one_lt_two
  have h0 : 0 ≤ binEntropy (min (γ / m) (1 / 2)) :=
    binEntropy_nonneg (le_min (div_nonneg hγ (Nat.cast_nonneg m)) (by norm_num))
      (by linarith [min_le_right (γ / m) (1 / 2)])
  unfold cand H2 f
  rw [Real.sqrt_div' _ (by positivity), Real.sqrt_mul (Nat.cast_nonneg m), Real.sqrt_sq h0,
    Real.sqrt_sq hl.le]
  ring

/-- **The optimization step.**
For `k ≥ 1` and `γ ≥ 0`:
`max { √(∑ H₂(xᵢ)²) : xᵢ ∈ [0,1/2], ∑ xᵢ ≤ γ } = max_{1 ≤ m ≤ k} √m · H₂(min(γ/m, 1/2))`. -/
theorem optimization_step {k : ℕ} (hk : 1 ≤ k) {γ : ℝ} (hγ : 0 ≤ γ) :
    IsGreatest {v | ∃ x ∈ Feas k γ, v = √(∑ i, H2 (x i) ^ 2)}
      ((Finset.Icc 1 k).sup' ⟨1, Finset.mem_Icc.2 ⟨le_rfl, hk⟩⟩
        (fun m => √(m : ℝ) * H2 (min (γ / m) (1 / 2)))) := by
  have hl : 0 < log 2 := log_pos one_lt_two
  constructor
  · obtain ⟨m, hm, hmeq⟩ := Finset.exists_mem_eq_sup' ⟨1, Finset.mem_Icc.2 ⟨le_rfl, hk⟩⟩
      (fun m => √(m : ℝ) * H2 (min (γ / m) (1 / 2)))
    obtain ⟨x, hx, hSx⟩ := attained hγ hm
    refine ⟨x, hx, ?_⟩
    rw [hmeq, sum_H2_sq, hSx, cand_H2 hγ]
  · rintro v ⟨x, hx, rfl⟩
    obtain ⟨m, hm, hle⟩ := upper_bound hk hγ hx
    calc √(∑ i, H2 (x i) ^ 2) = √(S x / (log 2) ^ 2) := by rw [sum_H2_sq]
      _ ≤ √(cand γ m / (log 2) ^ 2) :=
          Real.sqrt_le_sqrt (div_le_div_of_nonneg_right hle (by positivity))
      _ = √(m : ℝ) * H2 (min (γ / m) (1 / 2)) := (cand_H2 hγ m).symm
      _ ≤ _ := Finset.le_sup' (fun m : ℕ => √(m : ℝ) * H2 (min (γ / m) (1 / 2))) hm

/-! ## Part 2: where the maximizing `m` switches

`E x = x h'(x) / h(x)` is the elasticity of the entropy.  The whole switching structure comes
from `E` being strictly decreasing on `(0, 1/2]` together with `E(1/5) > 1/2 > E(1/4)`. -/

/-- elasticity of the entropy -/
def E (x : ℝ) : ℝ := x * L x / binEntropy x

/-- `g0 x = -log (1 - x) / x` -/
def g0 (x : ℝ) : ℝ := -log (1 - x) / x

lemma L_pos {x : ℝ} (h0 : 0 < x) (h1 : x < 1 / 2) : 0 < L x := by
  unfold L; linarith [log_lt_log h0 (by linarith : x < 1 - x)]

lemma L_half : L (1 / 2) = 0 := by unfold L; norm_num

lemma L_strictAntiOn : StrictAntiOn L (Ioo 0 1) := by
  apply strictAntiOn_of_deriv_neg (convex_Ioo 0 1)
  · intro y hy; exact (hasDerivAt_L hy.1 hy.2).continuousAt.continuousWithinAt
  · intro y hy
    rw [interior_Ioo] at hy
    rw [(hasDerivAt_L hy.1 hy.2).deriv]
    have h1 : 0 < 1 - y := by linarith [hy.2]
    have : 0 < P y := by unfold P; exact mul_pos hy.1 h1
    exact div_neg_of_neg_of_pos (by norm_num) this

lemma hasDerivAt_g0 {x : ℝ} (h0 : 0 < x) (h1 : x < 1) :
    HasDerivAt g0 ((x / (1 - x) + log (1 - x)) / x ^ 2) x := by
  have hx1 : 1 - x ≠ 0 := by intro h; linarith
  have hN : HasDerivAt (fun y => -log (1 - y)) (-(-1 / (1 - x))) x := by
    have := ((hasDerivAt_id' x).const_sub 1).log hx1
    exact this.neg
  have h := hN.div (hasDerivAt_id' x) h0.ne'
  have e : (x / (1 - x) + log (1 - x)) / x ^ 2
      = (-(-1 / (1 - x)) * x - -log (1 - x) * 1) / x ^ 2 := by
    field_simp
    ring
  rw [e]
  exact h

lemma g0_strictMonoOn : StrictMonoOn g0 (Ioo 0 1) := by
  apply strictMonoOn_of_deriv_pos (convex_Ioo 0 1)
  · intro y hy; exact (hasDerivAt_g0 hy.1 hy.2).continuousAt.continuousWithinAt
  · intro y hy
    rw [interior_Ioo] at hy
    rw [(hasDerivAt_g0 hy.1 hy.2).deriv]
    have hy1 : 0 < 1 - y := by linarith [hy.2]
    have hne : (1 - y)⁻¹ ≠ 1 := by
      intro h
      have : 1 - y = 1 := by rw [← inv_inv (1 - y), h, inv_one]
      linarith [hy.1]
    have hlog : -(y / (1 - y)) < log (1 - y) := by
      have h := log_lt_sub_one_of_pos (inv_pos.2 hy1) hne
      rw [log_inv] at h
      have e : (1 - y)⁻¹ - 1 = y / (1 - y) := by field_simp; ring
      linarith
    have hy0 : 0 < y := hy.1
    apply div_pos _ (by positivity)
    linarith

lemma g0_pos {x : ℝ} (h0 : 0 < x) (h1 : x < 1) : 0 < g0 x := by
  unfold g0
  have : log (1 - x) < 0 := log_neg (by linarith) (by linarith)
  exact div_pos (by linarith) h0

lemma h_eq_mul {x : ℝ} (h0 : 0 < x) : binEntropy x = x * (L x + g0 x) := by
  rw [binEntropy_eq]; unfold L g0; field_simp; ring

lemma E_eq {x : ℝ} (h0 : 0 < x) (hpos : 0 < L x + g0 x) :
    E x = L x / (L x + g0 x) := by
  unfold E; rw [h_eq_mul h0]; field_simp

lemma E_pos {x : ℝ} (h0 : 0 < x) (h1 : x < 1 / 2) : 0 < E x := by
  unfold E
  have := L_pos h0 h1
  have := binEntropy_pos h0 (by linarith)
  positivity

lemma E_half : E (1 / 2) = 0 := by unfold E; rw [L_half]; simp

/-- `E` is strictly decreasing on `(0, 1/2]`. -/
lemma E_anti {x y : ℝ} (h0 : 0 < x) (hxy : x < y) (hy : y ≤ 1 / 2) : E y < E x := by
  rcases lt_or_eq_of_le hy with hy' | hy'
  · have hLx := L_pos h0 (by linarith)
    have hLy := L_pos (by linarith) hy'
    have hLxy : L y < L x := L_strictAntiOn ⟨h0, by linarith⟩ ⟨by linarith, by linarith⟩ hxy
    have hgx := g0_pos h0 (by linarith)
    have hgxy : g0 x < g0 y := g0_strictMonoOn ⟨h0, by linarith⟩ ⟨by linarith, by linarith⟩ hxy
    rw [E_eq (by linarith) (by linarith), E_eq h0 (by linarith)]
    rw [div_lt_div_iff₀ (by linarith) (by linarith)]
    nlinarith [mul_lt_mul_of_pos_left hgxy hLx, mul_lt_mul_of_pos_right hLxy hgx]
  · rw [hy', E_half]
    exact E_pos h0 (by linarith)

/-- `E(1/5) > 1/2`: equivalent to `4^6 > 5^5`. -/
lemma E_fifth : 1 / 2 < E (1 / 5) := by
  have hh : 0 < binEntropy (1 / 5) := binEntropy_pos (by norm_num) (by norm_num)
  have hkey : binEntropy (1 / 5) < 2 * ((1 / 5) * L (1 / 5)) := by
    have hL := (h_eq_mul (by norm_num : (0 : ℝ) < 1 / 5))
    rw [hL]
    unfold L g0
    have e1 : (1 : ℝ) - 1 / 5 = 4 / 5 := by norm_num
    rw [e1, log_div (by norm_num) (by norm_num), one_div, log_inv]
    have h45 : 5 * log 5 < 6 * log 4 := by
      have := log_lt_log (by norm_num) (by norm_num : (5 : ℝ) ^ 5 < 4 ^ 6)
      rwa [log_pow, log_pow] at this
    have : (0 : ℝ) < log 5 := log_pos (by norm_num)
    field_simp
    nlinarith
  unfold E
  rw [lt_div_iff₀ hh]
  linarith

/-- `E(1/4) < 1/2`: equivalent to `3^5 < 4^4`. -/
lemma E_quarter : E (1 / 4) < 1 / 2 := by
  have hh : 0 < binEntropy (1 / 4) := binEntropy_pos (by norm_num) (by norm_num)
  have hkey : 2 * ((1 / 4) * L (1 / 4)) < binEntropy (1 / 4) := by
    have hL := (h_eq_mul (by norm_num : (0 : ℝ) < 1 / 4))
    rw [hL]
    unfold L g0
    have e1 : (1 : ℝ) - 1 / 4 = 3 / 4 := by norm_num
    rw [e1, log_div (by norm_num) (by norm_num), one_div, log_inv]
    have h34 : 5 * log 3 < 4 * log 4 := by
      have := log_lt_log (by norm_num) (by norm_num : (3 : ℝ) ^ 5 < 4 ^ 4)
      rwa [log_pow, log_pow] at this
    field_simp
    nlinarith
  unfold E
  rw [div_lt_iff₀ hh]
  linarith

/-- `psi γ μ = log μ + 2 log h(γ/μ)`; it is `log (cand γ μ)` when `γ/μ ≤ 1/2`. -/
def psi (γ μ : ℝ) : ℝ := log μ + 2 * log (binEntropy (γ / μ))

lemma hasDerivAt_psi {γ μ : ℝ} (hγ : 0 < γ) (hμ : 0 < μ) (h1 : γ / μ < 1) :
    HasDerivAt (psi γ) ((1 - 2 * E (γ / μ)) / μ) μ := by
  have hq : HasDerivAt (fun y => γ / y) (γ * -(μ ^ 2)⁻¹) μ := by
    simpa [div_eq_mul_inv] using (hasDerivAt_inv hμ.ne').const_mul γ
  have hh := (hasDerivAt_h (div_pos hγ hμ) h1).comp μ hq
  have hpos : binEntropy (γ / μ) ≠ 0 := (binEntropy_pos (div_pos hγ hμ) h1).ne'
  have hlog := hh.log hpos
  have h := (hasDerivAt_log hμ.ne').add (hlog.const_mul 2)
  have e : (1 - 2 * E (γ / μ)) / μ
      = μ⁻¹ + 2 * (L (γ / μ) * (γ * -(μ ^ 2)⁻¹) / (binEntropy ∘ fun y => γ / y) μ) := by
    simp only [Function.comp]
    unfold E
    field_simp
    ring
  rw [e]
  exact h

lemma hasDerivAt_psi_gamma {γ μ : ℝ} (hγ : 0 < γ) (hμ : 0 < μ) (h1 : γ / μ < 1) :
    HasDerivAt (fun g => psi g μ) (2 * E (γ / μ) / γ) γ := by
  have hq : HasDerivAt (fun g => g / μ) (1 / μ) γ := (hasDerivAt_id' γ).div_const μ
  have hh := (hasDerivAt_h (div_pos hγ hμ) h1).comp γ hq
  have hpos : binEntropy (γ / μ) ≠ 0 := (binEntropy_pos (div_pos hγ hμ) h1).ne'
  have hlog := hh.log hpos
  have h := (hlog.const_mul 2).const_add (log μ)
  have e : 2 * E (γ / μ) / γ
      = 2 * (L (γ / μ) * (1 / μ) / (binEntropy ∘ fun g => g / μ) γ) := by
    simp only [Function.comp]
    unfold E
    field_simp
  rw [e]
  exact h

/-! ### Consecutive candidates -/

lemma cand_pos {γ : ℝ} {m : ℕ} (hγ : 0 < γ) (hm : 1 ≤ m) : 0 < cand γ m := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  unfold cand f
  have h0 : 0 < min (γ / m) (1 / 2) := lt_min (div_pos hγ hmpos) (by norm_num)
  have h1 : min (γ / m) (1 / 2) < 1 := by linarith [min_le_right (γ / m) (1 / 2)]
  have := binEntropy_pos h0 h1
  positivity

lemma log_cand {γ : ℝ} {m : ℕ} (hγ : 0 < γ) (hm : 1 ≤ m) (hsat : γ / m ≤ 1 / 2) :
    log (cand γ m) = psi γ m := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hq : 0 < γ / m := div_pos hγ hmpos
  have hb : 0 < binEntropy (γ / m) := binEntropy_pos hq (by linarith)
  unfold cand psi f
  rw [min_eq_left hsat, log_mul hmpos.ne' (by positivity), log_pow]
  push_cast
  ring

lemma cand_lt_iff_psi {γ : ℝ} {a b : ℕ} (hγ : 0 < γ) (ha : 1 ≤ a) (hb : 1 ≤ b)
    (hsa : γ / a ≤ 1 / 2) (hsb : γ / b ≤ 1 / 2) :
    cand γ a < cand γ b ↔ psi γ a < psi γ b := by
  rw [← log_cand hγ ha hsa, ← log_cand hγ hb hsb]
  exact (log_lt_log_iff (cand_pos hγ ha) (cand_pos hγ hb)).symm

lemma psi_strictAnti {γ a b : ℝ} (hγ : 0 < γ) (ha : 0 < a) (hab : a < b) (hsat : γ / a < 1)
    (hE : ∀ μ ∈ Ioo a b, 1 / 2 < E (γ / μ)) : psi γ b < psi γ a := by
  have hq : ∀ μ, a ≤ μ → γ / μ < 1 := fun μ hμ =>
    lt_of_le_of_lt (div_le_div_of_nonneg_left hγ.le ha hμ) hsat
  have hcont : ContinuousOn (psi γ) (Icc a b) := fun μ hμ =>
    (hasDerivAt_psi hγ (by linarith [hμ.1]) (hq μ hμ.1)).continuousAt.continuousWithinAt
  have hanti : StrictAntiOn (psi γ) (Icc a b) := by
    apply strictAntiOn_of_deriv_neg (convex_Icc a b) hcont
    intro μ hμ
    rw [interior_Icc] at hμ
    have hμ0 : 0 < μ := by linarith [hμ.1]
    rw [(hasDerivAt_psi hγ hμ0 (hq μ hμ.1.le)).deriv]
    apply div_neg_of_neg_of_pos _ hμ0
    linarith [hE μ hμ]
  exact hanti (left_mem_Icc.2 hab.le) (right_mem_Icc.2 hab.le) hab

lemma psi_strictMono {γ a b : ℝ} (hγ : 0 < γ) (ha : 0 < a) (hab : a < b) (hsat : γ / a < 1)
    (hE : ∀ μ ∈ Ioo a b, E (γ / μ) < 1 / 2) : psi γ a < psi γ b := by
  have hq : ∀ μ, a ≤ μ → γ / μ < 1 := fun μ hμ =>
    lt_of_le_of_lt (div_le_div_of_nonneg_left hγ.le ha hμ) hsat
  have hcont : ContinuousOn (psi γ) (Icc a b) := fun μ hμ =>
    (hasDerivAt_psi hγ (by linarith [hμ.1]) (hq μ hμ.1)).continuousAt.continuousWithinAt
  have hmono : StrictMonoOn (psi γ) (Icc a b) := by
    apply strictMonoOn_of_deriv_pos (convex_Icc a b) hcont
    intro μ hμ
    rw [interior_Icc] at hμ
    have hμ0 : 0 < μ := by linarith [hμ.1]
    rw [(hasDerivAt_psi hγ hμ0 (hq μ hμ.1.le)).deriv]
    apply div_pos _ hμ0
    linarith [hE μ hμ]
  exact hmono (left_mem_Icc.2 hab.le) (right_mem_Icc.2 hab.le) hab

/-- At `γ = m/5`, candidate `m` beats candidate `m+1`. -/
lemma bracket_lo {m : ℕ} (hm : 1 ≤ m) : cand ((m : ℝ) / 5) (m + 1) < cand ((m : ℝ) / 5) m := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hγ : (0 : ℝ) < m / 5 := by positivity
  have e1 : (m : ℝ) / 5 / m = 1 / 5 := by field_simp
  have hsat_m : (m : ℝ) / 5 / m ≤ 1 / 2 := by rw [e1]; norm_num
  have hsat_m1 : (m : ℝ) / 5 / ((m + 1 : ℕ) : ℝ) ≤ 1 / 2 := by
    rw [div_le_iff₀ (by positivity)]; push_cast; linarith
  rw [cand_lt_iff_psi hγ (by omega) hm hsat_m1 hsat_m]
  push_cast
  apply psi_strictAnti hγ hmpos (by linarith) (by rw [e1]; norm_num)
  intro μ hμ
  have hμ0 : 0 < μ := by linarith [hμ.1]
  have h0 : 0 < (m : ℝ) / 5 / μ := div_pos hγ hμ0
  have h1 : (m : ℝ) / 5 / μ < 1 / 5 := by
    rw [div_lt_iff₀ hμ0]; linarith [hμ.1]
  exact lt_trans E_fifth (E_anti h0 h1 (by norm_num))

/-- At `γ = (m+1)/4`, candidate `m+1` beats candidate `m`. -/
lemma bracket_hi {m : ℕ} (hm : 1 ≤ m) :
    cand (((m : ℝ) + 1) / 4) m < cand (((m : ℝ) + 1) / 4) (m + 1) := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hγ : (0 : ℝ) < ((m : ℝ) + 1) / 4 := by positivity
  have hsat_m : ((m : ℝ) + 1) / 4 / m ≤ 1 / 2 := by
    rw [div_le_iff₀ hmpos]; linarith
  have hsat_m1 : ((m : ℝ) + 1) / 4 / ((m + 1 : ℕ) : ℝ) ≤ 1 / 2 := by
    rw [div_le_iff₀ (by positivity)]; push_cast; linarith
  rw [cand_lt_iff_psi hγ hm (by omega) hsat_m hsat_m1]
  push_cast
  apply psi_strictMono hγ hmpos (by linarith) (by linarith)
  intro μ hμ
  have hμ0 : 0 < μ := by linarith [hμ.1]
  have h14 : 1 / 4 < ((m : ℝ) + 1) / 4 / μ := by
    rw [lt_div_iff₀ hμ0]; linarith [hμ.2]
  have hhalf : ((m : ℝ) + 1) / 4 / μ ≤ 1 / 2 := by
    rw [div_le_iff₀ hμ0]; linarith [hμ.1]
  exact lt_trans (E_anti (by norm_num) h14 hhalf) E_quarter

/-- `R m γ = log (cand γ (m+1)) - log (cand γ m)` on `(0, m/2]`. -/
def R (m : ℕ) (γ : ℝ) : ℝ := psi γ ((m : ℝ) + 1) - psi γ m

lemma hasDerivAt_R {m : ℕ} (hm : 1 ≤ m) {γ : ℝ} (hγ : γ ∈ Ioc (0 : ℝ) ((m : ℝ) / 2)) :
    HasDerivAt (R m) (2 * E (γ / ((m : ℝ) + 1)) / γ - 2 * E (γ / m) / γ) γ := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have h1 : γ / ((m : ℝ) + 1) < 1 := by rw [div_lt_one (by linarith)]; linarith [hγ.2]
  have h2 : γ / (m : ℝ) < 1 := by rw [div_lt_one hmpos]; linarith [hγ.2]
  exact (hasDerivAt_psi_gamma hγ.1 (by linarith) h1).sub (hasDerivAt_psi_gamma hγ.1 hmpos h2)

lemma R_strictMonoOn {m : ℕ} (hm : 1 ≤ m) : StrictMonoOn (R m) (Ioc 0 ((m : ℝ) / 2)) := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  apply strictMonoOn_of_deriv_pos (convex_Ioc _ _)
  · intro γ hγ; exact (hasDerivAt_R hm hγ).continuousAt.continuousWithinAt
  · intro γ hγ
    rw [interior_Ioc] at hγ
    rw [(hasDerivAt_R hm (Ioo_subset_Ioc_self hγ)).deriv]
    have hq1 : 0 < γ / ((m : ℝ) + 1) := div_pos hγ.1 (by linarith)
    have hlt : γ / ((m : ℝ) + 1) < γ / m := div_lt_div_of_pos_left hγ.1 hmpos (by linarith)
    have hhalf : γ / (m : ℝ) ≤ 1 / 2 := by rw [div_le_iff₀ hmpos]; linarith [hγ.2]
    have hE := E_anti hq1 hlt hhalf
    rw [sub_pos]
    exact div_lt_div_of_pos_right (by linarith) hγ.1

lemma R_iff {m : ℕ} (hm : 1 ≤ m) {γ : ℝ} (hγ : 0 < γ) (hγm : γ ≤ (m : ℝ) / 2) :
    (cand γ (m + 1) < cand γ m ↔ R m γ < 0) ∧ (cand γ m < cand γ (m + 1) ↔ 0 < R m γ) := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hsat_m : γ / m ≤ 1 / 2 := by rw [div_le_iff₀ hmpos]; linarith
  have hsat_m1 : γ / ((m + 1 : ℕ) : ℝ) ≤ 1 / 2 := by
    rw [div_le_iff₀ (by positivity)]; push_cast; linarith
  rw [cand_lt_iff_psi hγ (by omega) hm hsat_m1 hsat_m, cand_lt_iff_psi hγ hm (by omega) hsat_m hsat_m1]
  unfold R
  push_cast
  constructor <;> constructor <;> intro h <;> linarith

lemma exists_switch {m : ℕ} (hm : 1 ≤ m) :
    ∃ c ∈ Ioo ((m : ℝ) / 5) (((m : ℝ) + 1) / 4), R m c = 0 := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hlo : R m ((m : ℝ) / 5) < 0 :=
    (R_iff hm (by positivity) (by linarith)).1.1 (bracket_lo hm)
  have hhi : 0 < R m (((m : ℝ) + 1) / 4) :=
    (R_iff hm (by positivity) (by linarith)).2.1 (bracket_hi hm)
  have hcont : ContinuousOn (R m) (Icc ((m : ℝ) / 5) (((m : ℝ) + 1) / 4)) := by
    intro γ hγ
    have hγ' : γ ∈ Ioc (0 : ℝ) ((m : ℝ) / 2) :=
      ⟨by linarith [hγ.1, show (0 : ℝ) < m / 5 by positivity], by linarith [hγ.2]⟩
    exact (hasDerivAt_R hm hγ').continuousAt.continuousWithinAt
  obtain ⟨c, hc, hRc⟩ := intermediate_value_Ioo (by linarith) hcont
    (show (0 : ℝ) ∈ Ioo (R m ((m : ℝ) / 5)) (R m (((m : ℝ) + 1) / 4)) from ⟨hlo, hhi⟩)
  exact ⟨c, hc, hRc⟩

/-- The switch point `γ_m` between candidates `m` and `m+1`. -/
def gam (m : ℕ) : ℝ := if hm : 1 ≤ m then Classical.choose (exists_switch hm) else 0

lemma gam_spec {m : ℕ} (hm : 1 ≤ m) :
    gam m ∈ Ioo ((m : ℝ) / 5) (((m : ℝ) + 1) / 4) ∧ R m (gam m) = 0 := by
  unfold gam; simp only [hm, ↓reduceDIte]; exact Classical.choose_spec (exists_switch hm)

lemma cand_mono_gamma {m : ℕ} (hm : 1 ≤ m) {γ γ' : ℝ} (hγ : 0 ≤ γ) (h : γ ≤ γ') :
    cand γ m ≤ cand γ' m := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  unfold cand
  apply mul_le_mul_of_nonneg_left _ hmpos.le
  apply f_monotoneOn ⟨le_min (div_nonneg hγ hmpos.le) (by norm_num), min_le_right _ _⟩
    ⟨le_min (div_nonneg (hγ.trans h) hmpos.le) (by norm_num), min_le_right _ _⟩
  exact min_le_min_right _ (div_le_div_of_nonneg_right h hmpos.le)

lemma cand_sat {m : ℕ} (hm : 1 ≤ m) {γ : ℝ} (h : (m : ℝ) / 2 ≤ γ) :
    cand γ m = m * (log 2) ^ 2 := by
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  unfold cand f
  rw [min_eq_right (by rw [le_div_iff₀ hmpos]; linarith), one_div, binEntropy_two_inv]

lemma cand_le_sat {m : ℕ} {γ : ℝ} (hγ : 0 ≤ γ) : cand γ m ≤ m * (log 2) ^ 2 := by
  unfold cand f
  apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg m)
  have h0 : 0 ≤ binEntropy (min (γ / m) (1 / 2)) :=
    binEntropy_nonneg (le_min (div_nonneg hγ (Nat.cast_nonneg m)) (by norm_num))
      (by linarith [min_le_right (γ / m) (1 / 2)])
  have h1 : binEntropy (min (γ / m) (1 / 2)) ≤ log 2 := binEntropy_le_log_two
  nlinarith

/-- **Single crossing.** For `γ > 0`: candidate `m+1` is below candidate `m` exactly when
`γ < γ_m`, and above it exactly when `γ > γ_m`. -/
lemma crossing {m : ℕ} (hm : 1 ≤ m) {γ : ℝ} (hγ : 0 < γ) :
    (cand γ (m + 1) < cand γ m ↔ γ < gam m) ∧ (cand γ m < cand γ (m + 1) ↔ gam m < γ) := by
  obtain ⟨⟨hc1, hc2⟩, hRc⟩ := gam_spec hm
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hcmem : gam m ∈ Ioc (0 : ℝ) ((m : ℝ) / 2) :=
    ⟨by linarith [show (0 : ℝ) < m / 5 by positivity], by linarith⟩
  rcases le_or_gt γ ((m : ℝ) / 2) with hγm | hγm
  · have hγmem : γ ∈ Ioc (0 : ℝ) ((m : ℝ) / 2) := ⟨hγ, hγm⟩
    obtain ⟨i1, i2⟩ := R_iff hm hγ hγm
    rw [i1, i2, ← hRc]
    exact ⟨(R_strictMonoOn hm).lt_iff_lt hγmem hcmem, (R_strictMonoOn hm).lt_iff_lt hcmem hγmem⟩
  · have hgt : gam m < γ := by linarith
    have hmid : cand ((m : ℝ) / 2) m < cand ((m : ℝ) / 2) (m + 1) := by
      have hmem : (m : ℝ) / 2 ∈ Ioc (0 : ℝ) ((m : ℝ) / 2) := ⟨by positivity, le_rfl⟩
      rw [(R_iff hm (by positivity) le_rfl).2, ← hRc]
      exact (R_strictMonoOn hm) hcmem hmem (by linarith)
    have h1 : cand γ m = cand ((m : ℝ) / 2) m := by rw [cand_sat hm hγm.le, cand_sat hm le_rfl]
    have h2 : cand ((m : ℝ) / 2) (m + 1) ≤ cand γ (m + 1) :=
      cand_mono_gamma (by omega) (by positivity) hγm.le
    have hlt : cand γ m < cand γ (m + 1) := by rw [h1]; exact lt_of_lt_of_le hmid h2
    exact ⟨⟨fun h => absurd h (not_lt.2 hlt.le), fun h => absurd h (not_lt.2 hgt.le)⟩,
      ⟨fun _ => hgt, fun _ => hlt⟩⟩

lemma tie_iff {m : ℕ} (hm : 1 ≤ m) {γ : ℝ} (hγ : 0 < γ) :
    cand γ m = cand γ (m + 1) ↔ γ = gam m := by
  obtain ⟨c1, c2⟩ := crossing hm hγ
  constructor
  · intro h
    rcases lt_trichotomy γ (gam m) with hlt | heq | hgt
    · exact absurd h (ne_of_gt (c1.2 hlt))
    · exact heq
    · exact absurd h (ne_of_lt (c2.2 hgt))
  · intro h
    rcases lt_trichotomy (cand γ m) (cand γ (m + 1)) with hlt | heq | hgt
    · exact absurd (c2.1 hlt) (by rw [h]; exact lt_irrefl _)
    · exact heq
    · exact absurd (c1.1 hgt) (by rw [h]; exact lt_irrefl _)

/-- **Ordering.** `γ_m < γ_{m+1}`. -/
lemma gam_lt_succ {m : ℕ} (hm : 1 ≤ m) : gam m < gam (m + 1) := by
  obtain ⟨⟨hc1, hc2⟩, hRc⟩ := gam_spec hm
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  set c := gam m with hcdef
  have hc0 : 0 < c := by linarith [show (0 : ℝ) < m / 5 by positivity]
  have heq : psi c ((m : ℝ) + 1) = psi c m := by unfold R at hRc; linarith
  have hcm : c / m < 1 / 2 := by rw [div_lt_iff₀ hmpos]; linarith
  have hle_half : ∀ μ, (m : ℝ) ≤ μ → c / μ ≤ 1 / 2 := fun μ hμ =>
    le_trans (div_le_div_of_nonneg_left hc0.le hmpos hμ) hcm.le
  have hA : 1 / 2 < E (c / ((m : ℝ) + 1)) := by
    by_contra hA
    rw [not_lt] at hA
    have hlt : psi c m < psi c ((m : ℝ) + 1) := by
      apply psi_strictMono hc0 hmpos (by linarith) (by linarith)
      intro μ hμ
      have h0 : 0 < c / ((m : ℝ) + 1) := div_pos hc0 (by linarith)
      have hlt' : c / ((m : ℝ) + 1) < c / μ :=
        div_lt_div_of_pos_left hc0 (by linarith [hμ.1]) hμ.2
      linarith [E_anti h0 hlt' (hle_half μ hμ.1.le)]
    linarith
  have hB : psi c ((m : ℝ) + 1 + 1) < psi c ((m : ℝ) + 1) := by
    apply psi_strictAnti hc0 (by linarith) (by linarith)
      (lt_of_le_of_lt (hle_half _ (by linarith)) (by norm_num))
    intro μ hμ
    have hμ0 : 0 < μ := by linarith [hμ.1]
    have h0 : 0 < c / μ := div_pos hc0 hμ0
    have hlt' : c / μ < c / ((m : ℝ) + 1) := div_lt_div_of_pos_left hc0 (by linarith) hμ.1
    linarith [E_anti h0 hlt' (hle_half _ (by linarith))]
  have hcand : cand c (m + 1 + 1) < cand c (m + 1) := by
    rw [cand_lt_iff_psi hc0 (by omega) (by omega) (hle_half _ (by push_cast; linarith))
      (hle_half _ (by push_cast; linarith))]
    push_cast
    exact hB
  exact (crossing (by omega : 1 ≤ m + 1) hc0).1.1 hcand

lemma gam_mono {i j : ℕ} (hi : 1 ≤ i) (hij : i ≤ j) : gam i ≤ gam j := by
  induction j, hij using Nat.le_induction with
  | base => exact le_rfl
  | succ n hin ih => exact ih.trans (gam_lt_succ (by omega)).le

lemma chain_lt {c : ℕ → ℝ} {j : ℕ} :
    ∀ d : ℕ, (∀ i, j ≤ i → i < j + 1 + d → c i < c (i + 1)) → c j < c (j + 1 + d)
  | 0, h => by simpa using h j le_rfl (by omega)
  | d + 1, h => by
      have ih := chain_lt d (fun i hi1 hi2 => h i hi1 (by omega))
      have hlast := h (j + 1 + d) (by omega) (by omega)
      have e : j + 1 + (d + 1) = j + 1 + d + 1 := by ring
      rw [e]
      exact ih.trans hlast

lemma chain_gt {c : ℕ → ℝ} {j : ℕ} :
    ∀ d : ℕ, (∀ i, j ≤ i → i < j + 1 + d → c (i + 1) < c i) → c (j + 1 + d) < c j
  | 0, h => by simpa using h j le_rfl (by omega)
  | d + 1, h => by
      have ih := chain_gt d (fun i hi1 hi2 => h i hi1 (by omega))
      have hlast := h (j + 1 + d) (by omega) (by omega)
      have e : j + 1 + (d + 1) = j + 1 + d + 1 := by ring
      rw [e]
      exact hlast.trans ih

/-- **The switches.** For `k ≥ 1` and `γ > 0`, candidate `m ∈ [1, k]` is the unique maximizer
exactly when `γ_{m-1} < γ < γ_m` (no lower condition for `m = 1`, no upper one for `m = k`). -/
theorem switch_iff {k : ℕ} {γ : ℝ} (hγ : 0 < γ) {m : ℕ} (hm : m ∈ Finset.Icc 1 k) :
    (∀ j ∈ Finset.Icc 1 k, j ≠ m → cand γ j < cand γ m) ↔
      ((m = 1 ∨ gam (m - 1) < γ) ∧ (m = k ∨ γ < gam m)) := by
  obtain ⟨hm1, hmk⟩ := Finset.mem_Icc.1 hm
  constructor
  · intro h
    constructor
    · rcases eq_or_ne m 1 with h1 | h1
      · exact Or.inl h1
      · right
        have hm' : 1 ≤ m - 1 := by omega
        have hlt := h (m - 1) (Finset.mem_Icc.2 ⟨hm', by omega⟩) (by omega)
        have e : m - 1 + 1 = m := by omega
        rw [show cand γ m = cand γ (m - 1 + 1) by rw [e]] at hlt
        exact (crossing hm' hγ).2.1 hlt
    · rcases eq_or_ne m k with h1 | h1
      · exact Or.inl h1
      · right
        have hlt := h (m + 1) (Finset.mem_Icc.2 ⟨by omega, by omega⟩) (by omega)
        exact (crossing hm1 hγ).1.1 hlt
  · rintro ⟨hlo, hhi⟩ j hj hjm
    obtain ⟨hj1, hjk⟩ := Finset.mem_Icc.1 hj
    rcases lt_or_gt_of_ne hjm with hlt | hgt
    · have hlo' : gam (m - 1) < γ := hlo.resolve_left (by omega)
      obtain ⟨d, rfl⟩ : ∃ d, m = j + 1 + d := ⟨m - (j + 1), by omega⟩
      apply chain_lt d
      intro i hi1 hi2
      have hgi : gam i ≤ gam (j + 1 + d - 1) := gam_mono (by omega) (by omega)
      exact (crossing (by omega) hγ).2.2 (by linarith)
    · have hhi' : γ < gam m := hhi.resolve_left (by omega)
      obtain ⟨d, rfl⟩ : ∃ d, j = m + 1 + d := ⟨j - (m + 1), by omega⟩
      apply chain_gt d
      intro i hi1 hi2
      have hgi : gam m ≤ gam i := gam_mono hm1 hi1
      exact (crossing (by omega) hγ).1.2 (by linarith)

/-- The switch points are positive and the last one is below `k/2`. -/
lemma gam_bounds {m : ℕ} (hm : 1 ≤ m) : (m : ℝ) / 5 < gam m ∧ gam m < ((m : ℝ) + 1) / 4 :=
  (gam_spec hm).1

/-- **Plateau.** For `γ ≥ k/2` candidate `k` is the unique maximizer, with value `k (log 2)^2`
(that is `√k` in bits); for `0 ≤ γ < k/2` every candidate is below that value. -/
theorem plateau {k : ℕ} (hk : 1 ≤ k) {γ : ℝ} (hγ : 0 ≤ γ) :
    ((k : ℝ) / 2 ≤ γ → cand γ k = k * (log 2) ^ 2 ∧
        ∀ m ∈ Finset.Icc 1 k, m ≠ k → cand γ m < cand γ k) ∧
    (γ < (k : ℝ) / 2 → ∀ m ∈ Finset.Icc 1 k, cand γ m < k * (log 2) ^ 2) := by
  have hl : 0 < log 2 := log_pos one_lt_two
  have hl2 : 0 < (log 2) ^ 2 := by positivity
  have hkpos : (0 : ℝ) < k := by exact_mod_cast hk
  constructor
  · intro h
    refine ⟨cand_sat hk h, fun m hm hmk => ?_⟩
    obtain ⟨hm1, hmk'⟩ := Finset.mem_Icc.1 hm
    have hlt : (m : ℝ) < k := by exact_mod_cast (lt_of_le_of_ne hmk' hmk)
    rw [cand_sat hk h]
    exact lt_of_le_of_lt (cand_le_sat hγ) (by nlinarith)
  · intro h m hm
    obtain ⟨hm1, hmk'⟩ := Finset.mem_Icc.1 hm
    rcases lt_or_eq_of_le hmk' with hlt | heq
    · have hlt' : (m : ℝ) < k := by exact_mod_cast hlt
      exact lt_of_le_of_lt (cand_le_sat hγ) (by nlinarith)
    · subst heq
      unfold cand f
      have hq : m / 2 > γ := h
      have hmin : min (γ / m) (1 / 2) = γ / m := min_eq_left (by rw [div_le_iff₀ hkpos]; linarith)
      rw [hmin]
      have hne : γ / m ≠ 2⁻¹ := by
        intro he; rw [div_eq_iff hkpos.ne'] at he; linarith
      have hlt2 : binEntropy (γ / m) < log 2 := binEntropy_lt_log_two.2 hne
      have h0 : 0 ≤ binEntropy (γ / m) :=
        binEntropy_nonneg (div_nonneg hγ hkpos.le) (by rw [div_le_iff₀ hkpos]; linarith)
      have : binEntropy (γ / m) ^ 2 < (log 2) ^ 2 := by nlinarith
      exact mul_lt_mul_of_pos_left this hkpos

/-! ### The same statements in bits -/

/-- the candidate `√m · H₂(min(γ/m, 1/2))` -/
def phi (γ : ℝ) (m : ℕ) : ℝ := √(m : ℝ) * H2 (min (γ / m) (1 / 2))

lemma phi_lt_iff {γ : ℝ} (hγ : 0 ≤ γ) (a b : ℕ) : phi γ a < phi γ b ↔ cand γ a < cand γ b := by
  have hl : 0 < (log 2) ^ 2 := by have := log_pos one_lt_two; positivity
  unfold phi
  rw [cand_H2 hγ a, cand_H2 hγ b]
  have ha : 0 ≤ cand γ a / (log 2) ^ 2 := div_nonneg (by unfold cand; have := f_nonneg (min (γ / a) (1 / 2)); positivity) hl.le
  rw [Real.sqrt_lt_sqrt_iff ha, div_lt_div_iff_of_pos_right hl]

/-- **Switches, in bits.** For `γ > 0` and `m ∈ [1,k]`, `m` is the unique maximizer of
`√m · H₂(min(γ/m, 1/2))` over `[1,k]` exactly when `γ_{m-1} < γ < γ_m`
(no lower condition for `m = 1`, no upper one for `m = k`).  Together with
`0 < γ_1 < γ_2 < ⋯` and `γ_m < (m+1)/4` this says the maximizing `m` runs through
`1, 2, …, k` in order and changes exactly `k-1` times, all inside `(0, k/2)`. -/
theorem switch_iff_phi {k : ℕ} {γ : ℝ} (hγ : 0 < γ) {m : ℕ} (hm : m ∈ Finset.Icc 1 k) :
    (∀ j ∈ Finset.Icc 1 k, j ≠ m → phi γ j < phi γ m) ↔
      ((m = 1 ∨ gam (m - 1) < γ) ∧ (m = k ∨ γ < gam m)) := by
  rw [← switch_iff hγ hm]
  constructor
  · intro h j hj hjm; exact (phi_lt_iff hγ.le j m).1 (h j hj hjm)
  · intro h j hj hjm; exact (phi_lt_iff hγ.le j m).2 (h j hj hjm)

/-- At `γ = γ_m` the candidates `m` and `m+1` tie (in bits). -/
theorem tie_phi {m : ℕ} (hm : 1 ≤ m) : phi (gam m) m = phi (gam m) (m + 1) := by
  have hc0 : 0 < gam m := by
    have := (gam_bounds hm).1
    have : (0 : ℝ) < m / 5 := by have : (0 : ℝ) < m := by exact_mod_cast hm
                                 positivity
    linarith
  unfold phi
  rw [cand_H2 hc0.le, cand_H2 hc0.le, (tie_iff hm hc0).2 rfl]

/-- **Plateau, in bits.** `Φ_k(γ) = √k` for `γ ≥ k/2`, and `Φ_k(γ) < √k` for `0 ≤ γ < k/2`. -/
theorem plateau_phi {k : ℕ} (hk : 1 ≤ k) {γ : ℝ} (hγ : 0 ≤ γ) :
    ((k : ℝ) / 2 ≤ γ → (Finset.Icc 1 k).sup' ⟨1, Finset.mem_Icc.2 ⟨le_rfl, hk⟩⟩ (phi γ) = √(k : ℝ)) ∧
    (γ < (k : ℝ) / 2 → (Finset.Icc 1 k).sup' ⟨1, Finset.mem_Icc.2 ⟨le_rfl, hk⟩⟩ (phi γ) < √(k : ℝ)) := by
  have hl : 0 < log 2 := log_pos one_lt_two
  have hl2 : 0 < (log 2) ^ 2 := by positivity
  have hsk : √(k : ℝ) = √(k * (log 2) ^ 2 / (log 2) ^ 2) := by
    rw [mul_div_assoc, div_self hl2.ne', mul_one]
  obtain ⟨hA, hB⟩ := plateau hk hγ
  constructor
  · intro h
    obtain ⟨hk2, hlt⟩ := hA h
    apply le_antisymm
    · apply Finset.sup'_le
      intro m hm
      rcases eq_or_ne m k with rfl | hne
      · unfold phi; rw [cand_H2 hγ, hk2, ← hsk]
      · have := (phi_lt_iff hγ m k).2 (hlt m hm hne)
        have hk' : phi γ k = √(k : ℝ) := by unfold phi; rw [cand_H2 hγ, hk2, ← hsk]
        linarith
    · have hk' : phi γ k = √(k : ℝ) := by unfold phi; rw [cand_H2 hγ, hk2, ← hsk]
      rw [← hk']
      exact Finset.le_sup' (phi γ) (Finset.mem_Icc.2 ⟨hk, le_rfl⟩)
  · intro h
    apply (Finset.sup'_lt_iff _).2
    intro m hm
    have hc := hB h m hm
    unfold phi
    rw [cand_H2 hγ, hsk]
    have h0 : 0 ≤ cand γ m / (log 2) ^ 2 :=
      div_nonneg (by unfold cand; have := f_nonneg (min (γ / m) (1 / 2)); positivity) hl2.le
    rw [Real.sqrt_lt_sqrt_iff h0, div_lt_div_iff_of_pos_right hl2]
    exact hc

end ModularWalshOpt

/-! Axiom check: only the standard three (`propext`, `Classical.choice`, `Quot.sound`). -/
#print axioms ModularWalshOpt.B_pos
#print axioms ModularWalshOpt.pair_improve
#print axioms ModularWalshOpt.optimization_step
#print axioms ModularWalshOpt.switch_iff_phi
#print axioms ModularWalshOpt.gam_lt_succ
#print axioms ModularWalshOpt.tie_phi
#print axioms ModularWalshOpt.plateau_phi
