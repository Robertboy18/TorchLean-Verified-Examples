import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.Int.ModEq
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Nat.Choose.Sum
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Basic.Real.Basic

/-!
# How many integer features does a Walsh table need modulo `2^q`?

Bits are indexed by a finite type `β` (take `β = Fin N`). Words are `w : β → Bool`, the
weight of a word is its number of `true` entries, and the Walsh table is

  `walsh x y = (-1) ^ #{i | x i ∧ y i}`.

One split (the ordinary query/key dot product):

* `one_bit`: `H₁ = P₁ * diag(1,2) * Q₁` with `det P₁ = -1`, `det Q₁ = 1`.
* `diagonalize`, `smith_form`: `P * walsh * Q' = diag(2 ^ weight w)` and
  `walsh = P * diag(2 ^ weight w) * Q` with `P = P₁^{⊗β}`, `Q = Q₁^{⊗β}`, `Q' = Q⁻¹`, all of
  determinant `±1`.
* `rank_ge`: if `Z` is an integer matrix with `Z x y ≡ walsh x y [ZMOD 2^q]` for all `x y`, then
  over every field of characteristic zero `#{w | weight w < q} ≤ rank Z`.
* `Zopt_modEq`, `rank_Zopt`, `Zopt_monomials`: an explicit `Z` (monomial features) attains it.
* `card_surv`: `#{w | weight w < q} = ∑ j < q, (card β).choose j`.
* `min_rank`, `min_features`, `rank_ge_fin`, `exists_rank_eq_fin`: the minimum is exactly
  `∑ j < q, (card β).choose j`, as a rank and as a number of integer feature pairs;
  `card_le_of_real_features` allows real features whose sum differs from the table by integer
  multiples of `2^q`.
* `rank_walsh`, `min_features_mod_four`, `example_real_rank`, `example_mod_four`: exact real
  rank `2^N`; `N + 1` features modulo `4`; `512` and `10` for `k = 3` fields of `n = 3` bits.

Several fields, one split per term (`splitEval`):

* `fixed_split`: if all terms use one split, the minimum is `∑ j < q, (k n).choose j`.
* `width_ge`, `width_le`: with any splits, `∑ j < q, n.choose j ≤ width ≤ ∑ j < q, (k n).choose j`.
* `two_fields_mod_four`, `two_fields_one_bit`: for `k = 2` the lower bound is attained,
  `n + 1` terms modulo `4`, and two terms exactly over `ℤ` when `n = 1`.
-/

open Matrix Finset

namespace WalshModular

section Bits

variable {β : Type*} [Fintype β]

/-- Hamming weight of a word. -/
def weight (w : β → Bool) : ℕ := (univ.filter fun i => w i = true).card

/-- The Walsh table on the bit set `β`: `(-1)` to the number of shared one-bits. -/
def walsh : Matrix (β → Bool) (β → Bool) ℤ :=
  Matrix.of fun x y => (-1) ^ (univ.filter fun i => x i = true ∧ y i = true).card

end Bits

/-! ## One bit (rows and columns in the order `false, true`) -/

/-- `H₁ = [[1, 1], [1, -1]]`. -/
def H1 : Matrix Bool Bool ℤ := Matrix.of fun a b => if a = true ∧ b = true then -1 else 1

/-- `diag(1, 2)`. -/
def D1 : Matrix Bool Bool ℤ := diagonal fun b => if b = true then 2 else 1

/-- `P₁ = [[1, 0], [1, -1]]`, an involution. -/
def P1 : Matrix Bool Bool ℤ :=
  Matrix.of fun a b => if b = true then (if a = true then -1 else 0) else 1

/-- `Q₁ = [[1, 1], [0, 1]]`. -/
def Q1 : Matrix Bool Bool ℤ :=
  Matrix.of fun a b => if a = true then (if b = true then 1 else 0) else 1

/-- `Q₁⁻¹ = [[1, -1], [0, 1]]`. -/
def Q1' : Matrix Bool Bool ℤ :=
  Matrix.of fun a b =>
    if a = true then (if b = true then 1 else 0) else (if b = true then -1 else 1)

theorem H1_eq : H1 = P1 * D1 * Q1 := by
  ext a b; cases a <;> cases b <;> simp [H1, D1, P1, Q1, Matrix.mul_apply]

theorem P1_H1_Q1' : P1 * H1 * Q1' = D1 := by
  ext a b; cases a <;> cases b <;> simp [H1, D1, P1, Q1', Matrix.mul_apply]

theorem P1_mul_P1 : P1 * P1 = 1 := by
  ext a b; cases a <;> cases b <;> simp [P1, Matrix.mul_apply]

theorem Q1_mul_Q1' : Q1 * Q1' = 1 := by
  ext a b; cases a <;> cases b <;> simp [Q1, Q1', Matrix.mul_apply]

theorem Q1'_mul_Q1 : Q1' * Q1 = 1 := by
  ext a b; cases a <;> cases b <;> simp [Q1, Q1', Matrix.mul_apply]

/-- Determinant of a `Bool`-indexed `2 × 2` matrix. -/
theorem det_bool {R : Type*} [CommRing R] (A : Matrix Bool Bool R) :
    A.det = A false false * A true true - A false true * A true false := by
  rw [← Matrix.det_reindex_self finTwoEquiv.symm A, Matrix.det_fin_two]
  rfl

/-- Part (a): `H₁ = P₁ diag(1,2) Q₁` with integer `P₁, Q₁` of determinant `-1` and `1`. -/
theorem one_bit : H1 = P1 * D1 * Q1 ∧ P1.det = -1 ∧ Q1.det = 1 := by
  refine ⟨H1_eq, ?_, ?_⟩ <;> rw [det_bool] <;> simp [P1, Q1]

/-! ## Tensor powers over the bit set -/

section Tensor

variable {β : Type*} [Fintype β]

/-- The `β`-fold Kronecker power of a one-bit matrix. -/
def tpow (A : Matrix Bool Bool ℤ) : Matrix (β → Bool) (β → Bool) ℤ :=
  Matrix.of fun x y => ∏ i, A (x i) (y i)

theorem tpow_mul [DecidableEq β] (A B : Matrix Bool Bool ℤ) :
    (tpow A : Matrix (β → Bool) (β → Bool) ℤ) * tpow B = tpow (A * B) := by
  ext x z
  simp only [tpow, Matrix.mul_apply, Matrix.of_apply]
  rw [Fintype.prod_sum (fun i b => A (x i) b * B b (z i))]
  simp only [Finset.prod_mul_distrib]

theorem tpow_one : (tpow 1 : Matrix (β → Bool) (β → Bool) ℤ) = 1 := by
  ext x y
  simp only [tpow, Matrix.of_apply, Matrix.one_apply]
  rw [Finset.prod_boole]
  by_cases h : x = y
  · subst h; simp
  · have h' : ¬ ∀ i ∈ (univ : Finset β), x i = y i := fun h'' =>
      h (funext fun i => h'' i (mem_univ i))
    simp only [h, h', ite_false]

theorem tpow_diagonal (d : Bool → ℤ) :
    (tpow (diagonal d) : Matrix (β → Bool) (β → Bool) ℤ) = diagonal fun x => ∏ i, d (x i) := by
  ext x y
  by_cases h : x = y
  · subst h; simp [tpow]
  · obtain ⟨i, hi⟩ : ∃ i, x i ≠ y i := Function.ne_iff.mp h
    rw [diagonal_apply_ne _ h]
    simp only [tpow, Matrix.of_apply]
    exact Finset.prod_eq_zero (mem_univ i) (diagonal_apply_ne _ hi)

theorem walsh_eq_tpow : (walsh : Matrix (β → Bool) (β → Bool) ℤ) = tpow H1 := by
  ext x y
  simp only [walsh, tpow, H1, Matrix.of_apply]
  rw [Finset.prod_ite]
  simp only [Finset.prod_const, one_pow, mul_one]

theorem tpow_D1 :
    (tpow D1 : Matrix (β → Bool) (β → Bool) ℤ) = diagonal fun w => 2 ^ weight w := by
  rw [D1, tpow_diagonal]
  congr 1
  funext w
  rw [Finset.prod_ite]
  simp only [Finset.prod_const, one_pow, mul_one, weight]

/-- The Walsh table is diagonalized by integer operations on each bit. -/
theorem diagonalize [DecidableEq β] :
    (tpow P1 : Matrix (β → Bool) (β → Bool) ℤ) * walsh * tpow Q1' =
      diagonal fun w => 2 ^ weight w := by
  rw [walsh_eq_tpow, tpow_mul, tpow_mul, P1_H1_Q1', tpow_D1]

theorem walsh_factor [DecidableEq β] :
    (walsh : Matrix (β → Bool) (β → Bool) ℤ) =
      tpow P1 * diagonal (fun w => 2 ^ weight w) * tpow Q1 := by
  rw [walsh_eq_tpow, ← tpow_D1, tpow_mul, tpow_mul, ← H1_eq]

theorem tpow_P1_mul_self [DecidableEq β] :
    (tpow P1 : Matrix (β → Bool) (β → Bool) ℤ) * tpow P1 = 1 := by
  rw [tpow_mul, P1_mul_P1, tpow_one]

theorem tpow_Q1_mul_Q1' [DecidableEq β] :
    (tpow Q1 : Matrix (β → Bool) (β → Bool) ℤ) * tpow Q1' = 1 := by
  rw [tpow_mul, Q1_mul_Q1', tpow_one]

theorem tpow_Q1'_mul_Q1 [DecidableEq β] :
    (tpow Q1' : Matrix (β → Bool) (β → Bool) ℤ) * tpow Q1 = 1 := by
  rw [tpow_mul, Q1'_mul_Q1, tpow_one]

theorem det_tpow_P1 [DecidableEq β] :
    (tpow P1 : Matrix (β → Bool) (β → Bool) ℤ).det = 1 ∨
      (tpow P1 : Matrix (β → Bool) (β → Bool) ℤ).det = -1 := by
  apply Int.isUnit_iff.mp
  exact IsUnit.of_mul_eq_one (tpow P1 : Matrix (β → Bool) (β → Bool) ℤ).det
    (by rw [← det_mul, tpow_P1_mul_self, det_one])

theorem det_tpow_Q1 [DecidableEq β] :
    (tpow Q1 : Matrix (β → Bool) (β → Bool) ℤ).det = 1 ∨
      (tpow Q1 : Matrix (β → Bool) (β → Bool) ℤ).det = -1 := by
  apply Int.isUnit_iff.mp
  exact IsUnit.of_mul_eq_one (tpow Q1' : Matrix (β → Bool) (β → Bool) ℤ).det
    (by rw [← det_mul, tpow_Q1_mul_Q1', det_one])

theorem det_tpow_Q1' [DecidableEq β] :
    (tpow Q1' : Matrix (β → Bool) (β → Bool) ℤ).det = 1 ∨
      (tpow Q1' : Matrix (β → Bool) (β → Bool) ℤ).det = -1 := by
  apply Int.isUnit_iff.mp
  exact IsUnit.of_mul_eq_one (tpow Q1 : Matrix (β → Bool) (β → Bool) ℤ).det
    (by rw [← det_mul, tpow_Q1'_mul_Q1, det_one])

/-- Part (a) for every number of bits: `walsh = P D Q` with `P, Q` of determinant `±1`. -/
theorem smith_form [DecidableEq β] :
    (walsh : Matrix (β → Bool) (β → Bool) ℤ) =
        tpow P1 * diagonal (fun w => 2 ^ weight w) * tpow Q1 ∧
      ((tpow P1 : Matrix (β → Bool) (β → Bool) ℤ).det = 1 ∨
        (tpow P1 : Matrix (β → Bool) (β → Bool) ℤ).det = -1) ∧
      ((tpow Q1 : Matrix (β → Bool) (β → Bool) ℤ).det = 1 ∨
        (tpow Q1 : Matrix (β → Bool) (β → Bool) ℤ).det = -1) :=
  ⟨walsh_factor, det_tpow_P1, det_tpow_Q1⟩

end Tensor

/-! ## The lower bound -/

section Lower

variable {β : Type*} [Fintype β] [DecidableEq β]

/-- Part (b). Any integer matrix congruent to the Walsh table modulo `2^q` has rank at least
the number of words of weight `< q`, over any field of characteristic zero. -/
theorem rank_ge (K : Type*) [Field K] [CharZero K] (q : ℕ)
    (Z : Matrix (β → Bool) (β → Bool) ℤ) (hZ : ∀ x y, Z x y ≡ walsh x y [ZMOD 2 ^ q]) :
    Fintype.card {w : β → Bool // weight w < q} ≤ (Z.map (Int.cast : ℤ → K)).rank := by
  classical
  have hdvd : ∀ x y, ∃ e : ℤ, walsh x y - Z x y = 2 ^ q * e := fun x y =>
    Int.modEq_iff_dvd.mp (hZ x y)
  choose E hE using hdvd
  have hZeq : Z = walsh - (2 : ℤ) ^ q • Matrix.of E := by
    ext x y
    simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.of_apply, smul_eq_mul]
    linarith [hE x y]
  set S := {w : β → Bool // weight w < q}
  set G : Matrix (β → Bool) (β → Bool) ℤ := tpow P1 * Matrix.of E * tpow Q1'
  have key : tpow P1 * Z * tpow Q1' =
      diagonal (fun w => (2 : ℤ) ^ weight w) - (2 : ℤ) ^ q • G := by
    rw [hZeq, Matrix.mul_sub, Matrix.sub_mul, diagonalize, Matrix.mul_smul, Matrix.smul_mul]
  let A : Matrix S (β → Bool) ℤ := (tpow P1).submatrix Subtype.val id
  let B : Matrix (β → Bool) S ℤ := (tpow Q1').submatrix id Subtype.val
  let M : Matrix S S ℤ := A * Z * B
  have hMentry : ∀ u v : S, M u v =
      ((tpow P1 * Z * tpow Q1' : Matrix (β → Bool) (β → Bool) ℤ)) u.1 v.1 := fun u v => rfl
  let M' : Matrix S S ℤ :=
    Matrix.of fun u v => (if u = v then 1 else 0) - 2 ^ (q - weight u.1) * G u.1 v.1
  have hfac : M = diagonal (fun u : S => (2 : ℤ) ^ weight u.1) * M' := by
    ext u v
    rw [hMentry, key, diagonal_mul]
    have hu : weight u.1 < q := u.2
    simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul, M', Matrix.of_apply, mul_sub]
    rw [← mul_assoc, ← pow_add, Nat.add_sub_of_le hu.le]
    congr 1
    by_cases h : u = v
    · subst h; simp
    · have h' : u.1 ≠ v.1 := fun h'' => h (Subtype.ext h'')
      simp [diagonal_apply_ne _ h', h]
  have hdet' : M'.det ≠ 0 := by
    intro h0
    have h1 : (Int.castRingHom (ZMod 2)).mapMatrix M' = 1 := by
      ext u v
      have hpos : q - weight u.1 ≠ 0 := Nat.sub_ne_zero_of_lt u.2
      have h2 : (2 : ZMod 2) = 0 := by decide
      simp only [RingHom.mapMatrix_apply, Matrix.map_apply, M', Matrix.of_apply, Matrix.one_apply,
        eq_intCast, Int.cast_sub, Int.cast_mul, Int.cast_pow, Int.cast_ofNat, h2, zero_pow hpos,
        zero_mul, sub_zero]
      split_ifs <;> simp
    have h2 := RingHom.map_det (Int.castRingHom (ZMod 2)) M'
    rw [h1, det_one, h0, map_zero] at h2
    exact zero_ne_one h2
  have hdetM : M.det ≠ 0 := by
    rw [hfac, det_mul, det_diagonal]
    exact mul_ne_zero (Finset.prod_ne_zero_iff.mpr fun u _ => pow_ne_zero _ two_ne_zero) hdet'
  have hcast : (Int.cast : ℤ → K) = ⇑(Int.castRingHom K) := rfl
  have hrankM : (M.map (Int.cast : ℤ → K)).rank = Fintype.card S := by
    apply rank_of_det_ne_zero
    have hdetK : (M.map (Int.cast : ℤ → K)).det = ((M.det : ℤ) : K) := by
      rw [hcast, ← RingHom.mapMatrix_apply, ← RingHom.map_det]
    rw [hdetK]
    exact_mod_cast hdetM
  have hle : (M.map (Int.cast : ℤ → K)).rank ≤ (Z.map (Int.cast : ℤ → K)).rank := by
    have hmap : M.map (Int.cast : ℤ → K) =
        A.map (Int.cast : ℤ → K) * Z.map (Int.cast : ℤ → K) * B.map (Int.cast : ℤ → K) := by
      rw [hcast, Matrix.map_mul, Matrix.map_mul]
    rw [hmap]
    exact (rank_mul_le_left _ _).trans (rank_mul_le_right _ _)
  rw [← hrankM]
  exact hle

omit [DecidableEq β] in
/-- A table with `r` integer feature pairs has rank at most `r`, over any field. -/
theorem rank_le_card_of_features (K : Type*) [Field K] {ι : Type*} [Fintype ι]
    (f g : ι → (β → Bool) → ℤ) :
    ((Matrix.of fun x y => ∑ j, f j x * g j y : Matrix (β → Bool) (β → Bool) ℤ).map
      (Int.cast : ℤ → K)).rank ≤ Fintype.card ι := by
  have h : (Matrix.of fun x y => ∑ j, f j x * g j y : Matrix (β → Bool) (β → Bool) ℤ).map
      (Int.cast : ℤ → K) =
      (Matrix.of fun x j => (f j x : K)) * (Matrix.of fun j y => (g j y : K)) := by
    ext x y
    simp [Matrix.mul_apply]
  rw [h]
  exact (rank_mul_le_left _ _).trans (rank_le_card_width _)

/-- The lower bound in feature form: integer features `f j, g j` whose sum is congruent to the
Walsh table modulo `2^q` number at least `#{w | weight w < q}`. -/
theorem card_le_of_features {ι : Type*} [Fintype ι] (q : ℕ) (f g : ι → (β → Bool) → ℤ)
    (h : ∀ x y, (∑ j, f j x * g j y) ≡ walsh x y [ZMOD 2 ^ q]) :
    Fintype.card {w : β → Bool // weight w < q} ≤ Fintype.card ι :=
  (rank_ge ℚ q _ (fun x y => by simpa using h x y)).trans (rank_le_card_of_features ℚ f g)

/-- Real features are allowed too, as long as the sum differs from the Walsh table by integer
multiples of `2^q` (the sum is then an integer table). -/
theorem card_le_of_real_features {ι : Type*} [Fintype ι] (q : ℕ) (f g : ι → (β → Bool) → ℝ)
    (h : ∀ x y, ∃ m : ℤ, ∑ j, f j x * g j y = (walsh x y : ℝ) + 2 ^ q * m) :
    Fintype.card {w : β → Bool // weight w < q} ≤ Fintype.card ι := by
  choose m hm using h
  let Z : Matrix (β → Bool) (β → Bool) ℤ := Matrix.of fun x y => walsh x y + 2 ^ q * m x y
  have hZ : ∀ x y, Z x y ≡ walsh x y [ZMOD 2 ^ q] := by
    intro x y
    refine Int.modEq_iff_dvd.mpr ⟨-m x y, ?_⟩
    simp only [Z, Matrix.of_apply]
    ring
  have h1 := rank_ge ℝ q Z hZ
  have h2 : Z.map (Int.cast : ℤ → ℝ) =
      (Matrix.of fun x j => f j x) * (Matrix.of fun j y => g j y) := by
    ext x y
    simp [Z, Matrix.mul_apply, hm]
  rw [h2] at h1
  exact h1.trans ((rank_mul_le_left _ _).trans (rank_le_card_width _))

end Lower

/-! ## The matching upper bound -/

section Upper

variable {β : Type*} [Fintype β] [DecidableEq β]

/-- The diagonal entries that survive modulo `2^q`. -/
def survDiag (q : ℕ) (w : β → Bool) : ℤ := if weight w < q then 2 ^ weight w else 0

/-- Part (c): drop the diagonal entries `2^{weight w}` with `weight w ≥ q` and undo the
basis change. -/
def Zopt (q : ℕ) : Matrix (β → Bool) (β → Bool) ℤ := tpow P1 * diagonal (survDiag q) * tpow Q1

theorem Zopt_modEq (q : ℕ) (x y : β → Bool) : Zopt q x y ≡ walsh x y [ZMOD 2 ^ q] := by
  have hd : (diagonal fun w : β → Bool => (2 : ℤ) ^ weight w) - diagonal (survDiag q) =
      (2 : ℤ) ^ q • diagonal
        (fun w : β → Bool => if weight w < q then (0 : ℤ) else 2 ^ (weight w - q)) := by
    ext u v
    by_cases h : u = v
    · subst h
      simp only [Matrix.sub_apply, Matrix.smul_apply, diagonal_apply_eq, survDiag, smul_eq_mul]
      split_ifs with hw
      · simp
      · rw [← pow_add, Nat.add_sub_of_le (not_lt.mp hw)]
        simp
    · simp [diagonal_apply_ne _ h]
  have h : walsh - Zopt q = (2 : ℤ) ^ q • ((tpow P1 : Matrix (β → Bool) (β → Bool) ℤ) *
      diagonal (fun w : β → Bool => if weight w < q then (0 : ℤ) else 2 ^ (weight w - q)) *
        tpow Q1) := by
    rw [walsh_factor, Zopt, ← Matrix.sub_mul, ← Matrix.mul_sub, hd, Matrix.mul_smul,
      Matrix.smul_mul]
  have h' := congrFun (congrFun h x) y
  simp only [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul] at h'
  exact Int.modEq_iff_dvd.mpr ⟨_, h'⟩

/-- The optimal table as a sum of `#{w | weight w < q}` feature products. -/
theorem Zopt_apply (q : ℕ) (x y : β → Bool) :
    Zopt q x y = ∑ u : {w : β → Bool // weight w < q},
      (tpow P1 x u.1 * 2 ^ weight u.1) * tpow Q1 u.1 y := by
  rw [← Finset.sum_subtype (univ.filter fun w : β → Bool => weight w < q) (by simp)
    (fun w => tpow P1 x w * 2 ^ weight w * tpow Q1 w y), Finset.sum_filter, Zopt,
    Matrix.mul_apply]
  simp only [Matrix.mul_diagonal, survDiag]
  apply Finset.sum_congr rfl
  intro w _
  split_ifs <;> simp

theorem rank_Zopt_le (K : Type*) [Field K] (q : ℕ) :
    ((Zopt q : Matrix (β → Bool) (β → Bool) ℤ).map (Int.cast : ℤ → K)).rank ≤
      Fintype.card {w : β → Bool // weight w < q} := by
  have h : (Zopt q : Matrix (β → Bool) (β → Bool) ℤ) = Matrix.of fun x y =>
      ∑ u : {w : β → Bool // weight w < q}, (tpow P1 x u.1 * 2 ^ weight u.1) * tpow Q1 u.1 y := by
    ext x y
    exact Zopt_apply q x y
  rw [h]
  exact rank_le_card_of_features (ι := {w : β → Bool // weight w < q}) K
    (fun u x => tpow P1 x u.1 * 2 ^ weight u.1) (fun u y => tpow Q1 u.1 y)

theorem rank_Zopt (K : Type*) [Field K] [CharZero K] (q : ℕ) :
    ((Zopt q : Matrix (β → Bool) (β → Bool) ℤ).map (Int.cast : ℤ → K)).rank =
      Fintype.card {w : β → Bool // weight w < q} :=
  le_antisymm (rank_Zopt_le K q) (rank_ge K q _ (Zopt_modEq q))

omit [DecidableEq β] in
theorem tpow_P1_apply (x w : β → Bool) :
    tpow P1 x w = if (∀ i, w i = true → x i = true) then (-1) ^ weight w else 0 := by
  simp only [tpow, P1, Matrix.of_apply]
  split_ifs with h
  · rw [weight, ← Finset.prod_const, Finset.prod_filter]
    apply Finset.prod_congr rfl
    intro i _
    by_cases hw : w i = true
    · simp [hw, h i hw]
    · simp [hw]
  · obtain ⟨i, hw, hx⟩ : ∃ i, w i = true ∧ ¬ x i = true := by
      by_contra hc
      exact h fun i hi => by_contra fun hx => hc ⟨i, hi, hx⟩
    exact Finset.prod_eq_zero (mem_univ i) (by simp [hw, hx])

omit [DecidableEq β] in
theorem tpow_Q1_apply (w y : β → Bool) :
    tpow Q1 w y = if (∀ i, w i = true → y i = true) then 1 else 0 := by
  simp only [tpow, Q1, Matrix.of_apply]
  split_ifs with h
  · apply Finset.prod_eq_one
    intro i _
    by_cases hw : w i = true
    · simp [hw, h i hw]
    · simp [hw]
  · obtain ⟨i, hw, hy⟩ : ∃ i, w i = true ∧ ¬ y i = true := by
      by_contra hc
      exact h fun i hi => by_contra fun hy => hc ⟨i, hi, hy⟩
    exact Finset.prod_eq_zero (mem_univ i) (by simp [hw, hy])

/-- The optimal features are monomials: `f_w(x) = (-2)^{|w|} ∏_{i ∈ w} xᵢ`,
`g_w(y) = ∏_{i ∈ w} yᵢ`, one pair for each word `w` of weight `< q`. For `q = 2` this is
`1 - 2 ∑ᵢ xᵢ yᵢ`. -/
theorem Zopt_monomials (q : ℕ) (x y : β → Bool) :
    Zopt q x y = ∑ u : {w : β → Bool // weight w < q},
      ((-2) ^ weight u.1 * if (∀ i, u.1 i = true → x i = true) then 1 else 0) *
        (if (∀ i, u.1 i = true → y i = true) then 1 else 0) := by
  rw [Zopt_apply]
  apply Finset.sum_congr rfl
  intro u _
  rw [tpow_P1_apply, tpow_Q1_apply]
  split_ifs <;> simp [← mul_pow]

end Upper

/-! ## Counting the surviving words -/

section Count

variable {β : Type*} [Fintype β] [DecidableEq β]

theorem card_weight_eq (j : ℕ) :
    (univ.filter fun w : β → Bool => weight w = j).card = (Fintype.card β).choose j := by
  rw [← Finset.card_univ (α := β), ← Finset.card_powersetCard]
  refine Finset.card_nbij' (fun w => univ.filter fun i => w i = true)
    (fun T i => decide (i ∈ T)) ?_ ?_ ?_ ?_
  · intro w hw
    have hw' : weight w = j := (Finset.mem_filter.mp (Finset.mem_coe.mp hw)).2
    exact Finset.mem_coe.mpr (Finset.mem_powersetCard.mpr ⟨Finset.subset_univ _, hw'⟩)
  · intro T hT
    have hT2 : T.card = j := (Finset.mem_powersetCard.mp (Finset.mem_coe.mp hT)).2
    have hT' : (univ.filter fun i => decide (i ∈ T) = true) = T := by
      ext i
      simp
    have hw : weight (fun i => decide (i ∈ T)) = j := by
      show (univ.filter fun i => decide (i ∈ T) = true).card = j
      rw [hT']
      exact hT2
    exact Finset.mem_coe.mpr (Finset.mem_filter.mpr ⟨Finset.mem_univ _, hw⟩)
  · intro w _
    funext i
    simp
  · intro T _
    ext i
    simp

/-- The counting identity: `#{w | weight w < q} = ∑_{j<q} C(|β|, j)`. -/
theorem card_surv (q : ℕ) :
    Fintype.card {w : β → Bool // weight w < q} = ∑ j ∈ range q, (Fintype.card β).choose j := by
  rw [Fintype.card_subtype, Finset.card_eq_sum_card_fiberwise (f := weight) (t := range q)]
  · refine Finset.sum_congr rfl fun j hj => ?_
    rw [← card_weight_eq j]
    congr 1
    ext w
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_range] at hj ⊢
    constructor
    · exact fun h => h.2
    · intro h
      exact ⟨by omega, h⟩
  · intro w hw
    simp only [Finset.mem_coe, Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_range] at hw ⊢
    exact hw

end Count

/-! ## The single-split theorem -/

section Main

variable {β : Type*} [Fintype β] [DecidableEq β]

/-- **Single split, rank form.** Over any field of characteristic zero, the least rank of an
integer matrix congruent to the Walsh table on `β` modulo `2^q` is `∑_{j<q} C(|β|, j)`. -/
theorem min_rank (K : Type*) [Field K] [CharZero K] (q : ℕ) :
    IsLeast {r | ∃ Z : Matrix (β → Bool) (β → Bool) ℤ,
        (∀ x y, Z x y ≡ walsh x y [ZMOD 2 ^ q]) ∧ (Z.map (Int.cast : ℤ → K)).rank = r}
      (∑ j ∈ range q, (Fintype.card β).choose j) := by
  rw [← card_surv]
  refine ⟨⟨Zopt q, Zopt_modEq q, rank_Zopt K q⟩, ?_⟩
  rintro r ⟨Z, hZ, rfl⟩
  exact rank_ge K q Z hZ

/-- **Single split, feature form.** The least number `r` of integer feature pairs
`f j, g j : (β → Bool) → ℤ` with `∑_{j<r} f j x * g j y ≡ walsh x y [ZMOD 2^q]` for all
`x, y` is `∑_{j<q} C(|β|, j)`. -/
theorem min_features (q : ℕ) :
    IsLeast {r | ∃ f g : Fin r → (β → Bool) → ℤ,
        ∀ x y, (∑ j, f j x * g j y) ≡ walsh x y [ZMOD 2 ^ q]}
      (∑ j ∈ range q, (Fintype.card β).choose j) := by
  rw [← card_surv]
  set S := {w : β → Bool // weight w < q}
  refine ⟨⟨fun j x => tpow P1 x ((Fintype.equivFin S).symm j).1 *
      2 ^ weight ((Fintype.equivFin S).symm j).1,
    fun j y => tpow Q1 ((Fintype.equivFin S).symm j).1 y, fun x y => ?_⟩, ?_⟩
  · have h := Zopt_modEq q x y
    rw [Zopt_apply, ← (Fintype.equivFin S).symm.sum_comp] at h
    exact h
  · rintro r ⟨f, g, h⟩
    simpa using card_le_of_features q f g h

/-- Exact real representations (`q` large) need full rank `2^|β|`. -/
theorem rank_walsh (K : Type*) [Field K] [CharZero K] :
    ((walsh : Matrix (β → Bool) (β → Bool) ℤ).map (Int.cast : ℤ → K)).rank =
      2 ^ Fintype.card β := by
  apply le_antisymm
  · refine (rank_le_card_width _).trans_eq ?_
    simp
  · have h := rank_ge K (Fintype.card β + 1) (walsh : Matrix (β → Bool) (β → Bool) ℤ)
      (fun x y => Int.ModEq.refl _)
    rwa [card_surv, Nat.sum_range_choose] at h

/-- The sign identity behind the two-bit shortcut. -/
theorem neg_one_pow_modEq_four (t : ℕ) : (-1 : ℤ) ^ t ≡ 1 - 2 * t [ZMOD 4] := by
  induction t with
  | zero => rfl
  | succ t ih =>
    obtain ⟨c, hc⟩ := Int.modEq_iff_dvd.mp ih
    refine Int.modEq_iff_dvd.mpr ⟨-c - t, ?_⟩
    rw [pow_succ]
    push_cast
    linarith

omit [DecidableEq β] in
/-- Modulo `4` the `|β| + 1` features `1` and `(-2 x_i) * y_i` suffice:
`1 - 2 ∑ᵢ xᵢ yᵢ ≡ walsh x y`. -/
theorem one_sub_two_dot_modEq (x y : β → Bool) :
    (1 + ∑ i, (-2 * (if x i = true then 1 else 0)) * (if y i = true then 1 else 0) : ℤ) ≡
      walsh x y [ZMOD 2 ^ 2] := by
  have hsum : (∑ i, (-2 * (if x i = true then 1 else 0)) * (if y i = true then 1 else 0) : ℤ) =
      -2 * ((univ.filter fun i => x i = true ∧ y i = true).card : ℤ) := by
    rw [Finset.card_filter, Nat.cast_sum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    by_cases hx : x i = true <;> by_cases hy : y i = true <;> simp [hx, hy]
  rw [hsum]
  have h4 := (neg_one_pow_modEq_four (univ.filter fun i => x i = true ∧ y i = true).card).symm
  have e : (1 + -2 * ((univ.filter fun i => x i = true ∧ y i = true).card : ℤ)) =
      1 - 2 * ((univ.filter fun i => x i = true ∧ y i = true).card : ℤ) := by ring
  rw [e]
  exact h4

/-- Modulo `4` exactly `|β| + 1` integer features are needed and suffice. -/
theorem min_features_mod_four :
    IsLeast {r | ∃ f g : Fin r → (β → Bool) → ℤ,
        ∀ x y, (∑ j, f j x * g j y) ≡ walsh x y [ZMOD 2 ^ 2]} (Fintype.card β + 1) := by
  have h := min_features (β := β) 2
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.choose_zero_right,
    Nat.choose_one_right, zero_add] at h
  rwa [add_comm] at h

/-- The lower bound: `N` bits, rank over `ℚ`. -/
theorem rank_ge_fin (N q : ℕ) (Z : Matrix (Fin N → Bool) (Fin N → Bool) ℤ)
    (hZ : ∀ x y, Z x y ≡ walsh x y [ZMOD 2 ^ q]) :
    ∑ j ∈ range q, N.choose j ≤ (Z.map (Int.cast : ℤ → ℚ)).rank := by
  have h := rank_ge ℚ q Z hZ
  rwa [card_surv, Fintype.card_fin] at h

/-- The matching construction: an explicit `Z` of exactly that rank. -/
theorem exists_rank_eq_fin (N q : ℕ) : ∃ Z : Matrix (Fin N → Bool) (Fin N → Bool) ℤ,
    (∀ x y, Z x y ≡ walsh x y [ZMOD 2 ^ q]) ∧
      (Z.map (Int.cast : ℤ → ℚ)).rank = ∑ j ∈ range q, N.choose j :=
  ⟨Zopt q, Zopt_modEq q, by rw [rank_Zopt, card_surv, Fintype.card_fin]⟩

end Main

/-! ## A finite example: `k = 3` fields of `n = 3` bits, `512 × 512` -/

/-- An exact real dot product for the `512 × 512` table needs `512` features. -/
theorem example_real_rank :
    ((walsh : Matrix (Fin 9 → Bool) (Fin 9 → Bool) ℤ).map (Int.cast : ℤ → ℝ)).rank = 512 := by
  rw [rank_walsh]
  simp

/-- Modulo `4` the ordinary split needs exactly `10 = 1 + 9` features. -/
theorem example_mod_four :
    IsLeast {r | ∃ f g : Fin r → (Fin 9 → Bool) → ℤ,
        ∀ x y, (∑ j, f j x * g j y) ≡ walsh x y [ZMOD 2 ^ 2]} 10 := by
  simpa using min_features_mod_four (β := Fin 9)

/-! ## Several fields, one split per term -/

section Splits

variable {k n : ℕ}

/-- Scores with `k` fields of `n` bits: `(-1)^{∑ᵢ xᵢ · yᵢ}`, the Walsh table on `Fin k × Fin n`. -/
def walshK (x y : Fin k → Fin n → Bool) : ℤ :=
  walsh (fun p : Fin k × Fin n => x p.1 p.2) (fun p => y p.1 p.2)

/-- Left argument of a term with split `s`: field `i` of the query if `s i`, of the key
otherwise. -/
def zL (s : Fin k → Bool) (x y : Fin k → Fin n → Bool) : Fin k → Fin n → Bool :=
  fun i => if s i = true then x i else y i

/-- Right argument: the complementary fields. -/
def zR (s : Fin k → Bool) (x y : Fin k → Fin n → Bool) : Fin k → Fin n → Bool :=
  fun i => if s i = true then y i else x i

/-- `∑ₜ fₜ(z_{sₜ}) gₜ(z_{-sₜ})`: every term `t` has its own split `s t`; the width is the
number of terms. One could normalize `s t 0 = true`; allowing every split only enlarges the
model, which makes the lower bound `width_ge` stronger, and `width_le` uses the ordinary split. -/
def splitEval {ι : Type*} [Fintype ι] (s : ι → Fin k → Bool)
    (f g : ι → (Fin k → Fin n → Bool) → ℤ) (x y : Fin k → Fin n → Bool) : ℤ :=
  ∑ t, f t (zL (s t) x y) * g t (zR (s t) x y)

/-- `u` in field `i₀`, zeros in the other fields. -/
def embed (i₀ : Fin k) (u : Fin n → Bool) : Fin k → Fin n → Bool :=
  fun i => if i = i₀ then u else fun _ => false

theorem walshK_embed (i₀ : Fin k) (u v : Fin n → Bool) :
    walshK (embed i₀ u) (embed i₀ v) = walsh u v := by
  simp only [walshK, walsh, Matrix.of_apply]
  congr 1
  refine Finset.card_nbij' (fun p => p.2) (fun j => (i₀, j)) ?_ ?_ ?_ ?_
  · intro p hp
    have hp' := (Finset.mem_filter.mp (Finset.mem_coe.mp hp)).2
    refine Finset.mem_coe.mpr (Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩)
    by_cases h : p.1 = i₀
    · simpa [embed, h] using hp'
    · simp [embed, h] at hp'
  · intro j hj
    have hj' := (Finset.mem_filter.mp (Finset.mem_coe.mp hj)).2
    exact Finset.mem_coe.mpr
      (Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simpa [embed] using hj'⟩)
  · intro p hp
    have hp' := (Finset.mem_filter.mp (Finset.mem_coe.mp hp)).2
    by_cases h : p.1 = i₀
    · exact Prod.ext h.symm rfl
    · simp [embed, h] at hp'
  · intro j _
    rfl

theorem zL_embed (s : Fin k → Bool) (i₀ : Fin k) (u v : Fin n → Bool) :
    zL s (embed i₀ u) (embed i₀ v) = embed i₀ (if s i₀ = true then u else v) := by
  funext i
  by_cases h : i = i₀
  · subst h; simp [zL, embed]
  · simp [zL, embed, h]

theorem zR_embed (s : Fin k → Bool) (i₀ : Fin k) (u v : Fin n → Bool) :
    zR s (embed i₀ u) (embed i₀ v) = embed i₀ (if s i₀ = true then v else u) := by
  funext i
  by_cases h : i = i₀
  · subst h; simp [zR, embed]
  · simp [zR, embed, h]

/-- **Several fields, lower bound.** However the terms choose their splits, a model congruent to
the score modulo `2^q` has at least `∑_{j<q} C(n, j)` terms: fix every field except `i₀` at
zero, and each term becomes a product of a function of `x_{i₀}` and a function of `y_{i₀}`. -/
theorem width_ge (i₀ : Fin k) (q : ℕ) {ι : Type*} [Fintype ι] (s : ι → Fin k → Bool)
    (f g : ι → (Fin k → Fin n → Bool) → ℤ)
    (h : ∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ q]) :
    ∑ j ∈ range q, n.choose j ≤ Fintype.card ι := by
  let a : ι → (Fin n → Bool) → ℤ := fun t u =>
    if s t i₀ = true then f t (embed i₀ u) else g t (embed i₀ u)
  let b : ι → (Fin n → Bool) → ℤ := fun t v =>
    if s t i₀ = true then g t (embed i₀ v) else f t (embed i₀ v)
  have hab : ∀ u v, (∑ t, a t u * b t v) ≡ walsh u v [ZMOD 2 ^ q] := by
    intro u v
    have h' := h (embed i₀ u) (embed i₀ v)
    rw [walshK_embed] at h'
    have e : splitEval s f g (embed i₀ u) (embed i₀ v) = ∑ t, a t u * b t v := by
      simp only [splitEval]
      apply Finset.sum_congr rfl
      intro t _
      rw [zL_embed, zR_embed]
      simp only [a, b]
      split_ifs <;> ring
    rw [← e]
    exact h'
  have hc := card_le_of_features (β := Fin n) q a b hab
  rwa [card_surv, Fintype.card_fin] at hc

/-- **Several fields, upper bound.** The ordinary split alone, with the single-split optimum on
`k * n` bits, uses `∑_{j<q} C(k n, j)` terms. -/
theorem width_le (q : ℕ) :
    ∃ (ι : Type) (_ : Fintype ι) (s : ι → Fin k → Bool)
      (f g : ι → (Fin k → Fin n → Bool) → ℤ),
      Fintype.card ι = ∑ j ∈ range q, (k * n).choose j ∧ (∀ t, s t = fun _ => true) ∧
      ∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ q] := by
  refine ⟨{w : Fin k × Fin n → Bool // weight w < q}, inferInstance, fun _ _ => true,
    fun u x => tpow P1 (fun p : Fin k × Fin n => x p.1 p.2) u.1 * 2 ^ weight u.1,
    fun u y => tpow Q1 u.1 (fun p : Fin k × Fin n => y p.1 p.2), ?_, fun _ => rfl, ?_⟩
  · rw [card_surv, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]
  · intro x y
    have h := Zopt_modEq (β := Fin k × Fin n) q (fun p => x p.1 p.2) (fun p => y p.1 p.2)
    rw [Zopt_apply] at h
    have hL : zL (fun _ => true) x y = x := by funext i; simp [zL]
    have hR : zR (fun _ => true) x y = y := by funext i; simp [zR]
    simp only [splitEval, hL, hR, walshK]
    exact h

theorem zL_inv (s : Fin k → Bool) (x y : Fin k → Fin n → Bool) :
    zL s (zL s x y) (zR s x y) = x := by
  funext i
  by_cases h : s i = true <;> simp [zL, zR, h]

theorem zR_inv (s : Fin k → Bool) (x y : Fin k → Fin n → Bool) :
    zR s (zL s x y) (zR s x y) = y := by
  funext i
  by_cases h : s i = true <;> simp [zL, zR, h]

/-- Swapping fields between the two sides does not change the score. -/
theorem walshK_split (s : Fin k → Bool) (x y : Fin k → Fin n → Bool) :
    walshK (zL s x y) (zR s x y) = walshK x y := by
  simp only [walshK, walsh, Matrix.of_apply]
  congr 1
  apply congrArg Finset.card
  apply Finset.filter_congr
  intro p _
  by_cases h : s p.1 = true <;> simp [zL, zR, h, and_comm]

/-- **One fixed split.** If every term uses the same split `s`, the least number of integer
feature pairs is `∑_{j<q} C(k n, j)`, for every `s`. -/
theorem fixed_split (s : Fin k → Bool) (q : ℕ) :
    IsLeast {r | ∃ f g : Fin r → (Fin k → Fin n → Bool) → ℤ,
        ∀ x y, splitEval (fun _ => s) f g x y ≡ walshK x y [ZMOD 2 ^ q]}
      (∑ j ∈ range q, (k * n).choose j) := by
  have hmin := min_features (β := Fin k × Fin n) q
  rw [Fintype.card_prod, Fintype.card_fin, Fintype.card_fin] at hmin
  obtain ⟨⟨F, G, hFG⟩, hlow⟩ := hmin
  refine ⟨⟨fun j x => F j (fun p => x p.1 p.2), fun j y => G j (fun p => y p.1 p.2),
    fun x y => ?_⟩, ?_⟩
  · rw [← walshK_split s x y]
    exact hFG (fun p => zL s x y p.1 p.2) (fun p => zR s x y p.1 p.2)
  · rintro r ⟨f, g, h⟩
    refine hlow ⟨fun j w => f j (fun i l => w (i, l)), fun j w => g j (fun i l => w (i, l)),
      fun w w' => ?_⟩
    have h' := h (zL s (fun i l => w (i, l)) (fun i l => w' (i, l)))
      (zR s (fun i l => w (i, l)) (fun i l => w' (i, l)))
    rw [walshK_split] at h'
    simp only [splitEval, zL_inv, zR_inv] at h'
    exact h'

end Splits

/-! ## Two fields: mixing the splits already helps at `q = 2` -/

section TwoFields

variable {n : ℕ}

/-- `0/1` value of a bit. -/
def bz (b : Bool) : ℤ := if b = true then 1 else 0

/-- Number of shared one-bits of two words. -/
def dot (a b : Fin n → Bool) : ℕ := (univ.filter fun l => a l = true ∧ b l = true).card

theorem dot_comm (a b : Fin n → Bool) : dot a b = dot b a := by
  simp only [dot, and_comm]

theorem sum_bz_mul (a c : Fin n → Bool) : ∑ j, bz (a j) * bz (c j) = (dot a c : ℤ) := by
  rw [dot, Finset.card_filter, Nat.cast_sum]
  apply Finset.sum_congr rfl
  intro j _
  cases a j <;> cases c j <;> simp [bz]

theorem walshK_two (x y : Fin 2 → Fin n → Bool) :
    walshK x y = (-1) ^ (dot (x 0) (y 0) + dot (x 1) (y 1)) := by
  simp only [walshK, walsh, Matrix.of_apply, dot]
  congr 1
  rw [Finset.card_filter, Finset.card_filter, Finset.card_filter, Fintype.sum_prod_type,
    Fin.sum_univ_two]

/-- The splits of the two-field model: `none` swaps field `1`, `some j` is ordinary. -/
def mixS : Option (Fin n) → Fin 2 → Bool
  | none => fun i => decide (i = 0)
  | some _ => fun _ => true

/-- `none`: `(-1)^{z₀·z₁}`, which on the swapped split is `(-1)^{x₀·y₁}`;
`some j`: `x₀ⱼ - x₁ⱼ`. -/
def mixF : Option (Fin n) → (Fin 2 → Fin n → Bool) → ℤ
  | none => fun z => (-1) ^ dot (z 0) (z 1)
  | some j => fun z => bz (z 0 j) - bz (z 1 j)

/-- `none`: `(-1)^{z₀·z₁}`, on the swapped split `(-1)^{y₀·x₁}`;
`some j`: `-2 (y₀ⱼ - y₁ⱼ)`. -/
def mixG : Option (Fin n) → (Fin 2 → Fin n → Bool) → ℤ
  | none => fun z => (-1) ^ dot (z 0) (z 1)
  | some j => fun z => -2 * (bz (z 0 j) - bz (z 1 j))

theorem mix_apply (x y : Fin 2 → Fin n → Bool) :
    splitEval mixS mixF mixG x y =
      (-1) ^ dot (x 0) (y 1) * (-1) ^ dot (y 0) (x 1) +
        ∑ j, (bz (x 0 j) - bz (x 1 j)) * (-2 * (bz (y 0 j) - bz (y 1 j))) := by
  simp [splitEval, Fintype.sum_option, mixS, mixF, mixG, zL, zR]

/-- **Two fields, `q = 2`.** The `n + 1` mixed terms
`(-1)^{x₀·y₁} (-1)^{y₀·x₁} - 2 ∑ⱼ (x₀ⱼ - x₁ⱼ)(y₀ⱼ - y₁ⱼ)` agree with the score modulo `4`. -/
theorem mix_modEq_four (x y : Fin 2 → Fin n → Bool) :
    splitEval mixS mixF mixG x y ≡ walshK x y [ZMOD 2 ^ 2] := by
  have e4 : (2 : ℤ) ^ 2 = 4 := by norm_num
  rw [e4, mix_apply, walshK_two]
  have hsum : ∑ j, (bz (x 0 j) - bz (x 1 j)) * (-2 * (bz (y 0 j) - bz (y 1 j))) =
      -2 * (dot (x 0) (y 0) : ℤ) + 2 * dot (x 0) (y 1) + 2 * dot (x 1) (y 0) -
        2 * dot (x 1) (y 1) := by
    rw [← sum_bz_mul (x 0) (y 0), ← sum_bz_mul (x 0) (y 1), ← sum_bz_mul (x 1) (y 0),
      ← sum_bz_mul (x 1) (y 1), Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum,
      ← Finset.sum_add_distrib, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [hsum]
  have hA := neg_one_pow_modEq_four (dot (x 0) (y 1))
  have hB := neg_one_pow_modEq_four (dot (y 0) (x 1))
  have hCD := neg_one_pow_modEq_four (dot (x 0) (y 0) + dot (x 1) (y 1))
  refine ((hA.mul hB).add_right _).trans (Int.ModEq.trans ?_ hCD.symm)
  rw [dot_comm (y 0) (x 1)]
  refine Int.modEq_iff_dvd.mpr ⟨-((dot (x 0) (y 1) : ℤ) * dot (x 1) (y 0)), ?_⟩
  push_cast
  ring

/-- **Two fields, `q = 2`: the restriction bound is attained.** With both splits allowed,
`n + 1` terms are necessary and suffice modulo `4`; the ordinary split alone needs `2 n + 1`. -/
theorem two_fields_mod_four :
    (∀ x y : Fin 2 → Fin n → Bool, splitEval mixS mixF mixG x y ≡ walshK x y [ZMOD 2 ^ 2]) ∧
      Fintype.card (Option (Fin n)) = n + 1 ∧
      (∀ {ι : Type} [Fintype ι] (s : ι → Fin 2 → Bool) (f g : ι → (Fin 2 → Fin n → Bool) → ℤ),
        (∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ 2]) → n + 1 ≤ Fintype.card ι) := by
  refine ⟨mix_modEq_four, by simp, ?_⟩
  intro ι _ s f g h
  have := width_ge (0 : Fin 2) 2 s f g h
  simpa [Finset.sum_range_succ, add_comm] using this

theorem dot_fin_one (a b : Fin 1 → Bool) :
    dot a b = if a 0 = true ∧ b 0 = true then 1 else 0 := by
  rw [dot, Finset.card_filter, Fin.sum_univ_one]

/-- For one bit per field the two mixed terms are exact over `ℤ`:
`(-1)^{x₀y₀ + x₁y₁} = (-1)^{x₀y₁} (-1)^{y₀x₁} - 2 (x₀ - x₁)(y₀ - y₁)`. -/
theorem mix_exact_one_bit (x y : Fin 2 → Fin 1 → Bool) :
    splitEval mixS mixF mixG x y = walshK x y := by
  rw [mix_apply, walshK_two, Fin.sum_univ_one, dot_fin_one, dot_fin_one, dot_fin_one,
    dot_fin_one]
  generalize x 0 0 = a
  generalize x 1 0 = b
  generalize y 0 0 = c
  generalize y 1 0 = d
  cases a <;> cases b <;> cases c <;> cases d <;> simp [bz]

/-- **Two fields of one bit: two terms for every `q ≥ 2`.** The restriction bound
`C(1,0) + C(1,1) = 2` is attained exactly, while one split needs `1 + 2 = 3` terms modulo `4`
and all `4` modulo `8`. -/
theorem two_fields_one_bit (q : ℕ) (hq : 2 ≤ q) :
    (∀ x y : Fin 2 → Fin 1 → Bool, splitEval mixS mixF mixG x y ≡ walshK x y [ZMOD 2 ^ q]) ∧
      Fintype.card (Option (Fin 1)) = 2 ∧
      (∀ {ι : Type} [Fintype ι] (s : ι → Fin 2 → Bool) (f g : ι → (Fin 2 → Fin 1 → Bool) → ℤ),
        (∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ q]) → 2 ≤ Fintype.card ι) := by
  refine ⟨fun x y => by rw [mix_exact_one_bit], by simp, ?_⟩
  intro ι _ s f g h
  have h1 := width_ge (0 : Fin 2) q s f g h
  have h2 : ∑ j ∈ range 2, (1 : ℕ).choose j ≤ ∑ j ∈ range q, (1 : ℕ).choose j :=
    Finset.sum_le_sum_of_subset (Finset.range_mono hq)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.choose_zero_right,
    Nat.choose_one_right, zero_add] at h2
  omega

end TwoFields

end WalshModular

open WalshModular in
#print axioms one_bit
open WalshModular in
#print axioms diagonalize
open WalshModular in
#print axioms smith_form
open WalshModular in
#print axioms rank_ge
open WalshModular in
#print axioms card_le_of_features
open WalshModular in
#print axioms card_le_of_real_features
open WalshModular in
#print axioms Zopt_modEq
open WalshModular in
#print axioms rank_Zopt
open WalshModular in
#print axioms Zopt_monomials
open WalshModular in
#print axioms card_surv
open WalshModular in
#print axioms min_rank
open WalshModular in
#print axioms min_features
open WalshModular in
#print axioms rank_ge_fin
open WalshModular in
#print axioms exists_rank_eq_fin
open WalshModular in
#print axioms rank_walsh
open WalshModular in
#print axioms min_features_mod_four
open WalshModular in
#print axioms example_real_rank
open WalshModular in
#print axioms example_mod_four
open WalshModular in
#print axioms walshK_split
open WalshModular in
#print axioms fixed_split
open WalshModular in
#print axioms width_ge
open WalshModular in
#print axioms width_le
open WalshModular in
#print axioms mix_modEq_four
open WalshModular in
#print axioms two_fields_mod_four
open WalshModular in
#print axioms mix_exact_one_bit
open WalshModular in
#print axioms two_fields_one_bit
