import Mathlib

/-!
# The elementary part of the ModularWalsh lower bound

Bits are indexed by a finite type `ι` and a word is `ι → Bool`.
`walsh x y = ∏ i, (-1)^(x i && y i)` is the Walsh (Sylvester–Hadamard) matrix.

* `P_walsh_Q`: the integer operations `P = [[1,0],[1,-1]]` on rows and
  `Q = [[1,-1],[0,1]]` on columns, tensored over all bits, turn `walsh` into
  `diagonal (fun u => 2 ^ wt u)` (Ferguson–Iosevich, Section 4.1).
* `low_bits`: if `Z ≡ walsh (mod 2^q)` entrywise, every row `u` with `wt u < q`
  of `P Z Q` is `2^(wt u)` times an integer row congruent to the unit row modulo
  two.  This is a statement about the total `Z` only.  On a Hamming layer all
  rows have the same weight `s₀`, so it says `2^(-s₀) (P Z Q)_layer ≡ I (mod 2)`,
  the input of the modular approximation theorem of arithmetic tensor geometry.
* `rank_ball`: such a `Z` has rational rank at least `#{u | wt u < q}`.
* `width_lower_binom`: a split-feature model on `k ≥ 1` fields of `n` bits that
  is congruent to the Walsh score modulo `2^q` has at least `∑_{j<q} C(n,j)`
  scalar products.  This is the unconditional (m = 1) branch of the lower bound.
-/

open Matrix Finset

namespace ModularWalsh

section bits

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The tensor power over the bits `ι` of a 2×2 integer matrix. -/
def pm (A : Matrix Bool Bool ℤ) : Matrix (ι → Bool) (ι → Bool) ℤ :=
  fun u x => ∏ i, A (u i) (x i)

theorem pm_mul (A B : Matrix Bool Bool ℤ) :
    (pm A : Matrix (ι → Bool) (ι → Bool) ℤ) * pm B = pm (A * B) := by
  ext u y
  simp only [pm, Matrix.mul_apply]
  rw [Fintype.prod_sum (fun i b => A (u i) b * B b (y i))]
  simp [Finset.prod_mul_distrib]

omit [DecidableEq ι] in
theorem pm_diagonal (d : Bool → ℤ) :
    (pm (Matrix.diagonal d) : Matrix (ι → Bool) (ι → Bool) ℤ)
      = Matrix.diagonal (fun u => ∏ i, d (u i)) := by
  ext u y
  by_cases h : u = y
  · subst h
    simp [pm, Matrix.diagonal_apply_eq]
  · obtain ⟨i, hi⟩ : ∃ i, u i ≠ y i := by
      by_contra hc
      push Not at hc
      exact h (funext hc)
    rw [Matrix.diagonal_apply_ne _ h]
    exact Finset.prod_eq_zero (Finset.mem_univ i) (Matrix.diagonal_apply_ne _ hi)

/-- One Walsh bit, index order `false, true`. -/
def H1 : Matrix Bool Bool ℤ := fun a b => if a && b then -1 else 1

/-- Row operation `[[1,0],[1,-1]]`: keep the first row, replace the second row
by the first minus the second. -/
def P1 : Matrix Bool Bool ℤ := fun u x =>
  match u, x with
  | false, false => 1
  | false, true => 0
  | true, false => 1
  | true, true => -1

/-- Column operation `[[1,-1],[0,1]]`. -/
def Q1 : Matrix Bool Bool ℤ := fun y v =>
  match y, v with
  | false, false => 1
  | false, true => -1
  | true, false => 0
  | true, true => 1

theorem one_bit : P1 * H1 * Q1 = Matrix.diagonal (fun b => if b then 2 else 1) := by
  ext a b
  cases a <;> cases b <;>
    simp [P1, H1, Q1, Matrix.mul_apply]

/-- Number of ones of a word. -/
def wt (u : ι → Bool) : ℕ := (Finset.univ.filter (fun i => u i = true)).card

/-- The Walsh matrix `(-1)^(x · y)` on the bits `ι`. -/
def walsh : Matrix (ι → Bool) (ι → Bool) ℤ := pm H1

omit [DecidableEq ι] in
theorem prod_two (u : ι → Bool) : (∏ i, (if u i then (2:ℤ) else 1)) = 2 ^ wt u := by
  rw [Finset.prod_ite]
  simp [wt, Finset.prod_const]

theorem P_walsh_Q :
    (pm P1 : Matrix (ι → Bool) (ι → Bool) ℤ) * walsh * pm Q1
      = Matrix.diagonal (fun u => (2:ℤ) ^ wt u) := by
  rw [walsh, pm_mul, pm_mul, one_bit, pm_diagonal]
  congr 1
  funext u
  exact prod_two u

/-- The transformed matrix `P Z Q`, with `P` on query bits and `Q` on key bits. -/
def tr (Z : Matrix (ι → Bool) (ι → Bool) ℤ) : Matrix (ι → Bool) (ι → Bool) ℤ :=
  pm P1 * Z * pm Q1

/-- The rescaled block equation, for the total. -/
theorem low_bits (Z : Matrix (ι → Bool) (ι → Bool) ℤ) (q : ℕ)
    (hZ : ∀ x y, (2:ℤ) ^ q ∣ Z x y - walsh x y) (u v : ι → Bool) (hu : wt u < q) :
    (2:ℤ) ^ wt u ∣ tr Z u v ∧
      (2:ℤ) ∣ tr Z u v / 2 ^ wt u - (if u = v then 1 else 0) := by
  choose W hW using hZ
  have hZW : Z = walsh + (2:ℤ) ^ q • Matrix.of W := by
    ext x y
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.of_apply, smul_eq_mul]
    linarith [hW x y]
  have key : tr Z u v = (if u = v then (2:ℤ) ^ wt u else 0) + 2 ^ q * tr (Matrix.of W) u v := by
    rw [tr, tr, hZW, Matrix.mul_add, Matrix.add_mul, P_walsh_Q, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.add_apply, Matrix.smul_apply, Matrix.diagonal_apply, smul_eq_mul]
  obtain ⟨e, he⟩ : ∃ e, q = wt u + 1 + e := ⟨q - wt u - 1, by omega⟩
  have hsplit : tr Z u v
      = 2 ^ wt u * ((if u = v then 1 else 0) + 2 * (2 ^ e * tr (Matrix.of W) u v)) := by
    rw [key, he]
    split_ifs <;> ring
  refine ⟨⟨_, hsplit⟩, ?_⟩
  rw [hsplit, Int.mul_ediv_cancel_left _ (pow_ne_zero _ two_ne_zero)]
  exact ⟨2 ^ e * tr (Matrix.of W) u v, by ring⟩

/-- Exact rank lower bound for one fixed split (an ordinary matrix). -/
theorem rank_ball (Z : Matrix (ι → Bool) (ι → Bool) ℤ) (q : ℕ)
    (hZ : ∀ x y, (2:ℤ) ^ q ∣ Z x y - walsh x y) :
    Fintype.card {u : ι → Bool // wt u < q} ≤ (Z.map (Int.castRingHom ℚ)).rank := by
  let S := {u : ι → Bool // wt u < q}
  let e : S → (ι → Bool) := Subtype.val
  let T : Matrix S S ℤ := fun u v => tr Z u.1 v.1 / 2 ^ wt u.1
  have hT : (tr Z).submatrix e e = Matrix.diagonal (fun u : S => (2:ℤ) ^ wt u.1) * T := by
    ext u v
    rw [Matrix.diagonal_mul]
    simp only [Matrix.submatrix_apply, T, e]
    exact (Int.mul_ediv_cancel' (low_bits Z q hZ u.1 v.1 u.2).1).symm
  have hT2 : T.map (Int.castRingHom (ZMod 2)) = 1 := by
    ext u v
    have h := (low_bits Z q hZ u.1 v.1 u.2).2
    have h' : ((T u v : ℤ) : ZMod 2) = (((if u.1 = v.1 then 1 else 0 : ℤ)) : ZMod 2) := by
      rw [← sub_eq_zero, ← Int.cast_sub, ZMod.intCast_zmod_eq_zero_iff_dvd]
      exact_mod_cast h
    rw [Matrix.map_apply, Matrix.one_apply, eq_intCast, h']
    by_cases huv : u = v
    · simp [huv]
    · have : u.1 ≠ v.1 := fun h => huv (Subtype.ext h)
      simp [huv, this]
  have hdet : T.det ≠ 0 := by
    intro h0
    have h1 := RingHom.map_det (Int.castRingHom (ZMod 2)) T
    rw [h0, map_zero, RingHom.mapMatrix_apply, hT2, Matrix.det_one] at h1
    exact zero_ne_one h1
  have hrank : (((tr Z).submatrix e e).map (Int.castRingHom ℚ)).rank = Fintype.card S := by
    apply Matrix.rank_of_isUnit
    rw [Matrix.isUnit_iff_isUnit_det, isUnit_iff_ne_zero, ← RingHom.mapMatrix_apply,
      ← RingHom.map_det, hT, Matrix.det_mul, Matrix.det_diagonal]
    simp [hdet, Finset.prod_eq_zero_iff]
  calc Fintype.card S
      = (((tr Z).submatrix e e).map (Int.castRingHom ℚ)).rank := hrank.symm
    _ ≤ ((tr Z).map (Int.castRingHom ℚ)).rank := by
        rw [← Matrix.submatrix_map]
        exact Matrix.rank_submatrix_le _ _ _
    _ ≤ (Z.map (Int.castRingHom ℚ)).rank := by
        simp only [tr, Matrix.map_mul]
        exact (Matrix.rank_mul_le_left _ _).trans (Matrix.rank_mul_le_right _ _)

/-- Words with a given set of ones. -/
def toFinsetEquiv : (ι → Bool) ≃ Finset ι where
  toFun u := Finset.univ.filter (fun i => u i = true)
  invFun s i := decide (i ∈ s)
  left_inv u := by
    funext i
    by_cases h : u i = true <;> simp [h]
  right_inv s := by
    ext i
    simp

theorem card_ball (q : ℕ) :
    Fintype.card {u : ι → Bool // wt u < q}
      = ∑ j ∈ Finset.range q, (Fintype.card ι).choose j := by
  rw [Fintype.card_subtype]
  have h1 : (Finset.univ.filter (fun u : ι → Bool => wt u < q)).card
      = (Finset.univ.filter (fun s : Finset ι => s.card < q)).card := by
    apply Finset.card_bij (fun u _ => toFinsetEquiv u)
    · intro u hu
      rw [Finset.mem_filter] at hu ⊢
      exact ⟨Finset.mem_univ _, by simpa [wt, toFinsetEquiv] using hu.2⟩
    · intro u _ v _ h
      exact toFinsetEquiv.injective h
    · intro s hs
      refine ⟨toFinsetEquiv.symm s, ?_, by simp⟩
      have : wt (toFinsetEquiv.symm s) = s.card := by
        simp [wt, toFinsetEquiv]
      rw [Finset.mem_filter] at hs ⊢
      exact ⟨Finset.mem_univ _, by rw [this]; exact hs.2⟩
  rw [h1, Finset.card_eq_sum_card_fiberwise (f := Finset.card) (t := Finset.range q)
    (fun s hs => by simpa using hs)]
  refine Finset.sum_congr rfl (fun j hj => ?_)
  have hj' : j < q := Finset.mem_range.mp hj
  have : (Finset.univ.filter (fun s : Finset ι => s.card < q)).filter (fun s => s.card = j)
      = Finset.powersetCard j Finset.univ := by
    ext s
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_powersetCard,
      Finset.subset_univ]
    constructor
    · rintro ⟨-, h⟩; exact h
    · intro h; exact ⟨h ▸ hj', h⟩
  rw [this, Finset.card_powersetCard, Finset.card_univ]

end bits

/-! ## Split-feature models on `k` fields -/

/-- A query or key: `k` fields of `n` bits, bit `(i, b)` is bit `b` of field `i`. -/
abbrev Word (k n : ℕ) := Fin k × Fin n → Bool

/-- One side of a split `s`: field `i` comes from `x` if `s i`, otherwise from `y`.
`side s x y` is `z_s` and `side s y x` is `z_{-s}`. -/
def side {k n : ℕ} (s : Fin k → Bool) (x y : Word k n) : Word k n :=
  fun p => if s p.1 then x p else y p

/-- A split-feature model with integer tables. Term `j` is
`f j (z_s) * g j (z_{-s})` for `s = split j`; the total width is `Fintype.card τ`. -/
structure Model (k n : ℕ) where
  τ : Type
  [instFintype : Fintype τ]
  split : τ → Fin k → Bool
  f : τ → Word k n → ℤ
  g : τ → Word k n → ℤ

attribute [instance] Model.instFintype

def Model.eval {k n : ℕ} (M : Model k n) (x y : Word k n) : ℤ :=
  ∑ j, M.f j (side (M.split j) x y) * M.g j (side (M.split j) y x)

/-- The score `(-1)^(∑ i, x_i · y_i)` is the Walsh matrix on all `k n` bits. -/
abbrev walshK {k n : ℕ} : Matrix (Word k n) (Word k n) ℤ := walsh

/-- For an admissible model, every surviving layer of the transformed total is
`2^(s₀)` times an integer tensor congruent to the identity modulo two. -/
theorem model_low_bits {k n q : ℕ} (M : Model k n)
    (hM : ∀ x y, (2:ℤ) ^ q ∣ M.eval x y - walshK x y) (u v : Word k n) (hu : wt u < q) :
    (2:ℤ) ^ wt u ∣ tr (Matrix.of M.eval) u v ∧
      (2:ℤ) ∣ tr (Matrix.of M.eval) u v / 2 ^ wt u - (if u = v then 1 else 0) :=
  low_bits (Matrix.of M.eval) q hM u v hu

/-! ### The transform acts term by term and keeps every split -/

theorem side_side {k n : ℕ} (s : Fin k → Bool) (z z' : Word k n) :
    side s (side s z z') (side s z' z) = z := by
  funext p
  by_cases h : s p.1 <;> simp [side, h]

/-- Swapping the fields that a split sends to the other side. -/
def swapEquiv {k n : ℕ} (s : Fin k → Bool) : Word k n × Word k n ≃ Word k n × Word k n where
  toFun xy := (side s xy.1 xy.2, side s xy.2 xy.1)
  invFun zz := (side s zz.1 zz.2, side s zz.2 zz.1)
  left_inv xy := by simp [side_side]
  right_inv zz := by simp [side_side]

theorem sum_swap {k n : ℕ} (s : Fin k → Bool) (F : Word k n → Word k n → ℤ) :
    ∑ x, ∑ y, F x y = ∑ z, ∑ z', F (side s z z') (side s z' z) := by
  rw [← Fintype.sum_prod_type', ← Fintype.sum_prod_type']
  exact Fintype.sum_equiv (swapEquiv s) _ _ (fun xy => by simp [swapEquiv, side_side])

/-- The local operation on bit `p` of a side table of split `s`: a query bit gets
`P`, a key bit gets `Qᵀ`.  `left = true` is the side `z_s`, `left = false` is `z_{-s}`. -/
def sideOp {k n : ℕ} (s : Fin k → Bool) (left : Bool) (p : Fin k × Fin n) :
    Matrix Bool Bool ℤ :=
  if s p.1 = left then P1 else Q1ᵀ

/-- The transformed side table. -/
def tabOp {k n : ℕ} (s : Fin k → Bool) (left : Bool) (f : Word k n → ℤ) : Word k n → ℤ :=
  fun w => ∑ z, (∏ p, sideOp s left p (w p) (z p)) * f z

theorem tr_term {k n : ℕ} (s : Fin k → Bool) (f g : Word k n → ℤ) :
    tr (Matrix.of fun x y => f (side s x y) * g (side s y x))
      = Matrix.of fun u v => tabOp s true f (side s u v) * tabOp s false g (side s v u) := by
  ext u v
  have hprod : ∀ x y : Word k n,
      (∏ p, P1 (u p) (x p)) * (∏ p, Q1 (y p) (v p))
        = (∏ p, sideOp s true p (side s u v p) (side s x y p))
          * (∏ p, sideOp s false p (side s v u p) (side s y x p)) := by
    intro x y
    rw [← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl (fun p _ => ?_)
    by_cases h : s p.1 <;> simp [sideOp, side, h, Matrix.transpose_apply, mul_comm]
  simp only [tr, Matrix.mul_apply, Matrix.of_apply, tabOp, pm]
  rw [Finset.sum_mul_sum]
  simp only [Finset.sum_mul]
  conv_lhs => rw [Finset.sum_comm, sum_swap s]
  refine Finset.sum_congr rfl (fun z _ => Finset.sum_congr rfl (fun z' _ => ?_))
  have h := hprod (side s z z') (side s z' z)
  rw [side_side, side_side] at h
  rw [side_side, side_side]
  linear_combination (f z * g z') * h

/-- The transformed model: same index set (so the same width) and the same splits. -/
def Model.transform {k n : ℕ} (M : Model k n) : Model k n where
  τ := M.τ
  split := M.split
  f j := tabOp (M.split j) true (M.f j)
  g j := tabOp (M.split j) false (M.g j)

theorem tr_eval {k n : ℕ} (M : Model k n) : tr (Matrix.of M.eval) = Matrix.of M.transform.eval := by
  have h1 : Matrix.of M.eval
      = ∑ j, Matrix.of (fun x y => M.f j (side (M.split j) x y) * M.g j (side (M.split j) y x)) := by
    ext x y
    simp [Model.eval, Matrix.sum_apply]
  have h2 : tr (Matrix.of M.eval)
      = ∑ j, tr (Matrix.of (fun x y => M.f j (side (M.split j) x y) * M.g j (side (M.split j) y x))) := by
    rw [h1, tr, Finset.mul_sum, Finset.sum_mul]
    rfl
  rw [h2]
  ext u v
  rw [Matrix.sum_apply]
  simp only [tr_term, Matrix.of_apply, Model.eval, Model.transform]

/-- **The page-2 box, formally.**  For an admissible model the transformed model has the
same width and the same splits, and on every row `u` with `wt u < q` its table is
`2^(wt u)` times an integer row congruent to the unit row modulo two.  On a Hamming
layer every row has weight `s₀ = ∑ hᵢ`, so `T = 2^(-s₀) (transformed table)` is an
integer tensor with `T ≡ Y (mod 2)`, while its split terms may have denominators. -/
theorem box {k n q : ℕ} (M : Model k n) (hM : ∀ x y, (2:ℤ) ^ q ∣ M.eval x y - walshK x y) :
    Fintype.card M.transform.τ = Fintype.card M.τ ∧ M.transform.split = M.split ∧
      ∀ u v : Word k n, wt u < q →
        (2:ℤ) ^ wt u ∣ M.transform.eval u v ∧
          (2:ℤ) ∣ M.transform.eval u v / 2 ^ wt u - (if u = v then 1 else 0) := by
  refine ⟨rfl, rfl, fun u v hu => ?_⟩
  have h := model_low_bits M hM u v hu
  rw [tr_eval] at h
  simpa using h

/-- Fixing every field except the first at the zero word turns every split
term into a rank-one matrix, so the width is at least the exact one-split rank. -/
theorem width_lower {k n q : ℕ} (hk : 0 < k) (M : Model k n)
    (hM : ∀ x y, (2:ℤ) ^ q ∣ M.eval x y - walshK x y) :
    Fintype.card {u : Fin n → Bool // wt u < q} ≤ Fintype.card M.τ := by
  classical
  let i0 : Fin k := ⟨0, hk⟩
  let emb : (Fin n → Bool) → Word k n := fun a p => if p.1 = i0 then a p.2 else false
  have hside : ∀ (s : Fin k → Bool) (a b : Fin n → Bool),
      side s (emb a) (emb b) = emb (if s i0 then a else b) := by
    intro s a b
    funext p
    by_cases hp : p.1 = i0
    · by_cases hs : s i0 <;> simp [side, emb, hp, hs]
    · simp [side, emb, hp]
  have hwalsh : ∀ a b, walshK (emb a) (emb b) = walsh a b := by
    intro a b
    simp only [walshK, walsh, pm]
    rw [Fintype.prod_prod_type, Finset.prod_eq_single i0]
    · simp [emb]
    · intro i _ hi
      simp [emb, hi, H1]
    · intro h
      exact absurd (Finset.mem_univ _) h
  let Zr : Matrix (Fin n → Bool) (Fin n → Bool) ℤ := fun a b => M.eval (emb a) (emb b)
  let A : Matrix (Fin n → Bool) M.τ ℤ := fun a j =>
    if M.split j i0 then M.f j (emb a) else M.g j (emb a)
  let B : Matrix M.τ (Fin n → Bool) ℤ := fun j b =>
    if M.split j i0 then M.g j (emb b) else M.f j (emb b)
  have hAB : Zr = A * B := by
    ext a b
    rw [Matrix.mul_apply]
    simp only [Zr, Model.eval, A, B, hside]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    by_cases hs : M.split j i0 <;> simp [hs, mul_comm]
  have h1 := rank_ball Zr q (fun a b => by
    have := hM (emb a) (emb b)
    rwa [hwalsh] at this)
  calc Fintype.card {u : Fin n → Bool // wt u < q}
      ≤ (Zr.map (Int.castRingHom ℚ)).rank := h1
    _ = ((A.map (Int.castRingHom ℚ)) * (B.map (Int.castRingHom ℚ))).rank := by
        rw [hAB, Matrix.map_mul]
    _ ≤ (A.map (Int.castRingHom ℚ)).rank := Matrix.rank_mul_le_left _ _
    _ ≤ Fintype.card M.τ := Matrix.rank_le_card_width _

/-- **Unconditional lower bound.** `R_k(n, q) ≥ ∑_{j<q} C(n, j)` for every `k ≥ 1`. -/
theorem width_lower_binom {k n q : ℕ} (hk : 0 < k) (M : Model k n)
    (hM : ∀ x y, (2:ℤ) ^ q ∣ M.eval x y - walshK x y) :
    ∑ j ∈ Finset.range q, n.choose j ≤ Fintype.card M.τ := by
  have h := width_lower hk M hM
  rwa [card_ball, Fintype.card_fin] at h

#print axioms P_walsh_Q
#print axioms model_low_bits
#print axioms rank_ball
#print axioms width_lower_binom
#print axioms box

end ModularWalsh
