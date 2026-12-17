import Mathlib

/-!
# Elementary steps from the softmax and cache drafts

CrossedScores, BilinearLoss and FrozenAttention each wrap a small amount of
elementary algebra around imported tensor-geometry theorems. This file checks that
elementary part. Nothing here touches the imported results (the correlation theorem
of arithmetic tensor geometry, the shifted crossing, the contact tripod, semidirect
sums); those remain assumptions.
-/

namespace Companions

open Real

/-! ## CrossedScores -/

/-- Theorem 2 (noise), last step: `min_z (1-z)^2 + K z^2 = K/(1+K)`. -/
theorem noise_min (z K : ℝ) (hK : 0 ≤ K) : K / (1 + K) ≤ (1 - z) ^ 2 + K * z ^ 2 := by
  rw [div_le_iff₀ (by linarith)]
  nlinarith [sq_nonneg ((1 + K) * z - 1)]

/-- Equality at the minimizer `z = 1/(1+K)`. -/
theorem noise_min_attained (K : ℝ) (hK : 0 ≤ K) :
    (1 - 1 / (1 + K)) ^ 2 + K * (1 / (1 + K)) ^ 2 = K / (1 + K) := by
  have : (1 + K) ≠ 0 := by linarith
  field_simp
  ring

/-- The quadratic form `xᵀ G x` of `G = (1/8) Σ_s w_s s sᵀ`, summed over the four sign
vectors `(+++), (+--), (-+-), (--+)` that represent the four splits of three fields. -/
noncomputable def quadG (w1 w2 w3 w4 x1 x2 x3 : ℝ) : ℝ :=
  (w1 * (x1 + x2 + x3) ^ 2 + w2 * (x1 - x2 - x3) ^ 2 + w3 * (-x1 + x2 - x3) ^ 2
    + w4 * (-x1 - x2 + x3) ^ 2) / 8

theorem quadG_nonneg {w1 w2 w3 w4 : ℝ} (h1 : 0 ≤ w1) (h2 : 0 ≤ w2) (h3 : 0 ≤ w3)
    (h4 : 0 ≤ w4) (x1 x2 x3 : ℝ) : 0 ≤ quadG w1 w2 w3 w4 x1 x2 x3 := by
  unfold quadG
  positivity

/-- Theorem 1 of CrossedScores, Gram step: if `Σ b_s^2 = 12`, the matrix with weights
`w_s = b_s^2 - 1` has unit diagonal and signed norms `b_s`. With all `b_s ≥ 1` it is
positive semidefinite by `quadG_nonneg`. -/
theorem four_budget_gram (b1 b2 b3 b4 : ℝ) (h : b1 ^ 2 + b2 ^ 2 + b3 ^ 2 + b4 ^ 2 = 12) :
    quadG (b1^2-1) (b2^2-1) (b3^2-1) (b4^2-1) 1 0 0 = 1 ∧
    quadG (b1^2-1) (b2^2-1) (b3^2-1) (b4^2-1) 0 1 0 = 1 ∧
    quadG (b1^2-1) (b2^2-1) (b3^2-1) (b4^2-1) 0 0 1 = 1 ∧
    quadG (b1^2-1) (b2^2-1) (b3^2-1) (b4^2-1) 1 1 1 = b1 ^ 2 ∧
    quadG (b1^2-1) (b2^2-1) (b3^2-1) (b4^2-1) 1 (-1) (-1) = b2 ^ 2 ∧
    quadG (b1^2-1) (b2^2-1) (b3^2-1) (b4^2-1) (-1) 1 (-1) = b3 ^ 2 ∧
    quadG (b1^2-1) (b2^2-1) (b3^2-1) (b4^2-1) (-1) (-1) 1 = b4 ^ 2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> (unfold quadG; linear_combination (1/8 : ℝ) * h)

/-- Sum rule behind Theorem 1: for every symmetric `G`, the four signed norms satisfy
`Σ_s sᵀ G s = 4 tr G`. Written for a general symmetric matrix with entries `g_ij`. -/
theorem sum_rule (g11 g22 g33 g12 g13 g23 : ℝ) :
    let q := fun x1 x2 x3 : ℝ => g11*x1^2 + g22*x2^2 + g33*x3^2
      + 2*g12*x1*x2 + 2*g13*x1*x3 + 2*g23*x2*x3
    q 1 1 1 + q 1 (-1) (-1) + q (-1) 1 (-1) + q (-1) (-1) 1 = 4 * (g11 + g22 + g33) := by
  intro q
  simp only [q]
  ring

/-- The `(α, β)` family: unit diagonal, off-diagonal `(α^2-3)/6`. Signed norms. -/
theorem alpha_beta_norms (α : ℝ) :
    let c := (α ^ 2 - 3) / 6
    let q := fun x1 x2 x3 : ℝ => x1^2 + x2^2 + x3^2 + 2*c*(x1*x2 + x1*x3 + x2*x3)
    q 1 1 1 = α ^ 2 ∧ q 1 (-1) (-1) = 4 - α ^ 2 / 3 ∧ q (-1) 1 (-1) = 4 - α ^ 2 / 3 ∧
      q (-1) (-1) 1 = 4 - α ^ 2 / 3 := by
  intro c q
  simp only [q, c]
  refine ⟨by ring, by ring, by ring, by ring⟩

/-- The same matrix is positive semidefinite for `α^2 ≤ 9`. -/
theorem alpha_beta_psd (α x1 x2 x3 : ℝ) (h : α ^ 2 ≤ 9) :
    0 ≤ x1^2 + x2^2 + x3^2 + 2*((α ^ 2 - 3) / 6)*(x1*x2 + x1*x3 + x2*x3) := by
  have key : x1^2 + x2^2 + x3^2 + 2*((α ^ 2 - 3) / 6)*(x1*x2 + x1*x3 + x2*x3)
      = α ^ 2 / 9 * (x1 + x2 + x3) ^ 2
        + (9 - α ^ 2) / 18 * ((x1 - x2) ^ 2 + (x1 - x3) ^ 2 + (x2 - x3) ^ 2) := by ring
  rw [key]
  have h9 : 0 ≤ (9 - α ^ 2) / 18 := by linarith
  positivity

/-- Unequal fields: `G = diag(a_i^2 - m) + (1/8) Σ_s (b_s^2 - λ) s sᵀ` with
`λ = S - 2m`, `S = Σ a_i^2` and `Σ b_s^2 = 4S` has diagonal `a_i^2` and signed norms `b_s`. -/
theorem unequal_gram (a1 a2 a3 b1 b2 b3 b4 m l : ℝ)
    (h : b1^2 + b2^2 + b3^2 + b4^2 = 4 * (a1^2 + a2^2 + a3^2))
    (hl : l = a1^2 + a2^2 + a3^2 - 2 * m) :
    let qU := fun x1 x2 x3 : ℝ => (a1^2 - m) * x1^2 + (a2^2 - m) * x2^2 + (a3^2 - m) * x3^2
      + quadG (b1^2 - l) (b2^2 - l) (b3^2 - l) (b4^2 - l) x1 x2 x3
    qU 1 0 0 = a1^2 ∧ qU 0 1 0 = a2^2 ∧ qU 0 0 1 = a3^2 ∧
    qU 1 1 1 = b1^2 ∧ qU 1 (-1) (-1) = b2^2 ∧ qU (-1) 1 (-1) = b3^2 ∧ qU (-1) (-1) 1 = b4^2 := by
  intro qU
  simp only [qU, quadG]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · linear_combination (1/8 : ℝ) * h - (1/2 : ℝ) * hl
  · linear_combination (1/8 : ℝ) * h - (1/2 : ℝ) * hl
  · linear_combination (1/8 : ℝ) * h - (1/2 : ℝ) * hl
  · linear_combination (1/8 : ℝ) * h - (3/2 : ℝ) * hl
  · linear_combination (1/8 : ℝ) * h - (3/2 : ℝ) * hl
  · linear_combination (1/8 : ℝ) * h - (3/2 : ℝ) * hl
  · linear_combination (1/8 : ℝ) * h - (3/2 : ℝ) * hl

/-! ## BilinearLoss -/

/-- Section 1: minimizing `(e^x-1-x)+(e^y-1-y)` at fixed `x-y = 2d` gives `2 log cosh d`. -/
theorem pair_min (m d : ℝ) :
    2 * log (cosh d) ≤ (exp (m + d) - 1 - (m + d)) + (exp (m - d) - 1 - (m - d)) := by
  have hc : 0 < cosh d := cosh_pos d
  have key := add_one_le_exp (m + log (cosh d))
  rw [exp_add, exp_log hc] at key
  have h1 : exp (m + d) + exp (m - d) = 2 * (exp m * cosh d) := by
    rw [cosh_eq, exp_add, exp_sub, exp_neg]
    have := (exp_pos d).ne'
    field_simp
  linarith [key, h1]

/-- Section 2, last line: `A Z - B Z^2 ≤ A^2/(4B)`. -/
theorem quad_max (A B Z : ℝ) (hB : 0 < B) : A * Z - B * Z ^ 2 ≤ A ^ 2 / (4 * B) := by
  rw [le_div_iff₀ (by positivity)]
  nlinarith [sq_nonneg (2 * B * Z - A)]

/-- Section 2: the decomposition `Σ_j K_j = λ Σ_{j∈G} K_j + |G|⁻¹ Σ_{j∈G, q∉G} (K_j + K_q)`
with `λ = 1 - |Gᶜ|/|G|`, i.e. `λ = 1 - η/(1-η)` for `η = 1 - |G|/c`. -/
theorem K_split {ι : Type*} [Fintype ι] [DecidableEq ι] (K : ι → ℝ) (G : Finset ι)
    (hG : G.Nonempty) :
    ∑ j, K j = (1 - (Gᶜ.card : ℝ) / G.card) * ∑ j ∈ G, K j
      + (1 / (G.card : ℝ)) * ∑ j ∈ G, ∑ q ∈ Gᶜ, (K j + K q) := by
  have hc : (G.card : ℝ) ≠ 0 := by exact_mod_cast (Finset.card_pos.mpr hG).ne'
  have h1 : ∑ j ∈ G, ∑ q ∈ Gᶜ, (K j + K q)
      = (Gᶜ.card : ℝ) * ∑ j ∈ G, K j + (G.card : ℝ) * ∑ q ∈ Gᶜ, K q := by
    simp only [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, Finset.mul_sum]
  have h2 : ∑ j, K j = ∑ j ∈ G, K j + ∑ j ∈ Gᶜ, K j := (Finset.sum_add_sum_compl G K).symm
  rw [h2, h1]
  field_simp
  ring

/-- Section 6: completing the square, `⟨Π, N⟩ - ‖N‖²/2 = ‖Π‖²/2 - ‖N - Π‖²/2`. -/
theorem complete_square {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] (P N : F) :
    inner ℝ P N - ‖N‖ ^ 2 / 2 = ‖P‖ ^ 2 / 2 - ‖N - P‖ ^ 2 / 2 := by
  rw [norm_sub_sq_real, real_inner_comm]
  ring

/-! ## FrozenAttention -/

/-- Section 7: `e^λ - 1 ≤ 2λ` on `[0,1]`, and the lower side `1 - e^{-λ} ≤ e^λ - 1`. -/
theorem exp_window (l : ℝ) (h0 : 0 ≤ l) (h1 : l ≤ 1) :
    exp l - 1 ≤ 2 * l ∧ 1 - exp (-l) ≤ exp l - 1 := by
  constructor
  · have h := abs_exp_sub_one_le (x := l) (by rw [abs_of_nonneg h0]; exact h1)
    rw [abs_of_nonneg h0] at h
    exact le_trans (le_abs_self _) h
  · linarith [add_one_le_exp l, add_one_le_exp (-l)]

/-- The closed form quoted for `ω` on sorted arguments `u ≥ v ≥ w`. -/
def omegaSorted (u v w : ℚ) : ℚ :=
  if w * (u + v) ≤ u * v then u + v else (u * v + u * w + v * w) ^ 2 / (4 * u * v * w)

theorem omega_square : omegaSorted 1 1 1 = 9 / 4 := by norm_num [omegaSorted]
/-- Unit charge, `m = n`, `M = √n`: `s = t = 1/4`, `E = 1/2 + ω(3/4,3/4,3/4)`. -/
theorem unit_charge : (1 / 2 : ℚ) + omegaSorted (3/4) (3/4) (3/4) = 35 / 16 := by
  norm_num [omegaSorted]
/-- Free coefficients: `s = 1/2`, `t = 0`, `E = 1/2 + ω(1, 1/2, 1/2)`. -/
theorem free_coefficients : (1 / 2 : ℚ) + omegaSorted 1 (1/2) (1/2) = 33 / 16 := by
  norm_num [omegaSorted]
theorem gqa_separate_gates : (1 : ℚ) + omegaSorted 1 1 1 = 13 / 4 := by norm_num [omegaSorted]
theorem gqa_separate_transfers : (1 : ℚ) + 1/2 + omegaSorted 1 (1/2) (1/2) = 49 / 16 := by
  norm_num [omegaSorted]
theorem gqa_shared_gates : omegaSorted 2 1 1 = 25 / 8 := by norm_num [omegaSorted]
theorem gqa_shared_transfers : (1 / 2 : ℚ) + omegaSorted (3/2) 1 (1/2) = 3 := by
  norm_num [omegaSorted]

/-- Section 5, square values: `β + ω(1-s, 1-s, 1-t)` with `β = s + t`, in the branch
`w(u+v) > uv`, equals `2 + (1-s)^2/(4(1-t))`. -/
theorem square_values (s t : ℝ) (hs : s < 1) (ht : t < 1) :
    (s + t) + ((1 - t) * (1 - s) + (1 - t) * (1 - s) + (1 - s) * (1 - s)) ^ 2
      / (4 * (1 - t) * (1 - s) * (1 - s)) = 2 + (1 - s) ^ 2 / (4 * (1 - t)) := by
  have h1 : (1 - t) ≠ 0 := by linarith
  have h2 : (1 - s) ≠ 0 := by linarith
  field_simp
  ring

end Companions

#print axioms Companions.four_budget_gram
#print axioms Companions.unequal_gram
#print axioms Companions.alpha_beta_psd
#print axioms Companions.noise_min
#print axioms Companions.pair_min
#print axioms Companions.K_split
#print axioms Companions.complete_square
#print axioms Companions.exp_window
#print axioms Companions.unit_charge
#print axioms Companions.free_coefficients
#print axioms Companions.square_values
