import Mathlib

/-!
# One fixed split of the Walsh score modulo `2^q`

The Walsh matrix on `N` bits is `walsh N x y = ∏ i, H (x i) (y i)` with `H = !![1, 1; 1, -1]`,
that is `(-1)^(x · y)`.  For one fixed split (ordinary query and key features) the least number
of integer product terms whose sum is congruent to `walsh N` modulo `2^q` is the number of
words of weight `< q`, i.e. `∑_{j < q} C(N, j)`:

* `walsh_single_split.1`: every integer `Z ≡ walsh N (mod 2^q)` has rank over `ℚ` at least that
  number, so every factorization `Z = A * B` over `ℚ` (in particular over `ℤ`) has at least that
  many terms (`rank_le_card_width`);
* `walsh_single_split.2`: an explicit integer factorization `A * B` with exactly that many terms.

The proof: the one-bit integer diagonalization
`L1 * H * R1 = diag(1, 2)`, tensored over the bits, then row scaling on the surviving
diagonal block, whose reduction modulo two is the identity.
-/

open Matrix Finset

namespace WalshSplit

/-! ## Congruence to a diagonal of powers of two -/

section Abstract

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The diagonal target `D u u = 2^(w u)`. -/
def twoDiag (w : ι → ℕ) : Matrix ι ι ℤ := diagonal fun u => (2 : ℤ) ^ (w u)

/-- Entrywise congruence modulo `m`. -/
def Cong {κ ρ : Type*} (m : ℤ) (A B : Matrix κ ρ ℤ) : Prop := ∀ u v, m ∣ A u v - B u v

theorem det_ne_zero_of_modTwo {S : Type*} [Fintype S] [DecidableEq S] (M : Matrix S S ℤ)
    (h : (Int.castRingHom (ZMod 2)).mapMatrix M = 1) : M.det ≠ 0 := by
  intro h0
  have h1 := (Int.castRingHom (ZMod 2)).map_det M
  rw [h, det_one, h0, map_zero] at h1
  exact zero_ne_one h1

/-- Lower bound: an integer matrix congruent to `twoDiag w` modulo `2^q` has rank over `ℚ`
at least the number of `u` with `w u < q`. -/
theorem card_le_rank (w : ι → ℕ) (q : ℕ) (Z : Matrix ι ι ℤ) (hZ : Cong (2 ^ q) Z (twoDiag w)) :
    Fintype.card {u // w u < q} ≤ (Z.map (Int.castRingHom ℚ)).rank := by
  classical
  set S := {u // w u < q}
  -- write each surviving row as `2^(w u)` times an integer row
  have key : ∀ u v : S, ∃ t : ℤ,
      Z u.1 v.1 = 2 ^ (w u.1) * ((if u = v then 1 else 0) + 2 ^ (q - w u.1) * t) := by
    intro u v
    obtain ⟨t, ht⟩ := hZ u.1 v.1
    refine ⟨t, ?_⟩
    have h2q : (2 : ℤ) ^ q = 2 ^ (w u.1) * 2 ^ (q - w u.1) := by
      rw [← pow_add, Nat.add_sub_cancel' u.2.le]
    have hZ' : Z u.1 v.1 = twoDiag w u.1 v.1 + 2 ^ q * t := by linarith
    rw [hZ', h2q]
    by_cases huv : u = v
    · subst huv
      rw [twoDiag, diagonal_apply_eq, ite_eq_left rfl]; ring
    · have hne : u.1 ≠ v.1 := fun h => huv (Subtype.ext h)
      rw [twoDiag, diagonal_apply_ne _ hne, ite_eq_right huv]; ring
  choose t ht using key
  let M : Matrix S S ℤ := Matrix.of fun u v => (if u = v then 1 else 0) + 2 ^ (q - w u.1) * t u v
  have hsub : Z.submatrix Subtype.val Subtype.val = diagonal (fun u : S => (2 : ℤ) ^ (w u.1)) * M := by
    ext u v
    simp [Matrix.submatrix_apply, diagonal_mul, M, ht u v]
  have hmod : (Int.castRingHom (ZMod 2)).mapMatrix M = 1 := by
    ext u v
    have hpos : q - w u.1 ≠ 0 := Nat.sub_ne_zero_of_lt u.2
    simp only [RingHom.mapMatrix_apply, Matrix.map_apply, M, Matrix.of_apply,
      map_add, map_mul, map_pow]
    have h2 : (Int.castRingHom (ZMod 2)) 2 = 0 := by rw [map_ofNat]; decide
    rw [h2, zero_pow hpos, zero_mul, add_zero]
    by_cases huv : u = v
    · subst huv; simp
    · simp [huv, Matrix.one_apply_ne huv]
  have hdet : (Z.submatrix (Subtype.val : S → ι) (Subtype.val : S → ι)).det ≠ 0 := by
    rw [hsub, det_mul, det_diagonal]
    refine mul_ne_zero ?_ (det_ne_zero_of_modTwo M hmod)
    exact Finset.prod_ne_zero_iff.mpr fun u _ => pow_ne_zero _ two_ne_zero
  have hdetQ : ((Z.map (Int.castRingHom ℚ)).submatrix (Subtype.val : S → ι)
      (Subtype.val : S → ι)).det ≠ 0 := by
    rw [← RingHom.map_det_submatrix]
    simpa using hdet
  have hrank : ((Z.map (Int.castRingHom ℚ)).submatrix (Subtype.val : S → ι)
      (Subtype.val : S → ι)).rank = Fintype.card S :=
    rank_of_det_mem_nonZeroDivisors (mem_nonZeroDivisors_of_ne_zero hdetQ)
  rw [← hrank]
  exact rank_submatrix_le _ _ _

/-- Upper bound: an explicit integer factorization with one term per `u` with `w u < q`. -/
theorem exists_factor (w : ι → ℕ) (q : ℕ) :
    ∃ (A : Matrix ι {u // w u < q} ℤ) (B : Matrix {u // w u < q} ι ℤ),
      Cong (2 ^ q) (A * B) (twoDiag w) := by
  classical
  refine ⟨Matrix.of fun u s => if u = s.1 then (2 : ℤ) ^ (w u) else 0,
    Matrix.of fun s v => if s.1 = v then 1 else 0, ?_⟩
  intro u v
  simp only [Matrix.mul_apply, Matrix.of_apply, twoDiag, diagonal_apply]
  by_cases huv : u = v
  · subst huv
    by_cases hw : w u < q
    · rw [Finset.sum_eq_single ⟨u, hw⟩]
      · simp
      · intro b _ hb
        have : u ≠ b.1 := fun h => hb (Subtype.ext h.symm)
        simp [this]
      · simp
    · rw [Finset.sum_eq_zero]
      · rw [ite_eq_left rfl, zero_sub, dvd_neg]
        exact pow_dvd_pow 2 (not_lt.mp hw)
      · intro s _
        have : u ≠ s.1 := fun h => hw (h ▸ s.2)
        simp [this]
  · rw [Finset.sum_eq_zero]
    · simp [huv]
    · intro s _
      by_cases h : u = s.1
      · have : s.1 ≠ v := fun h' => huv (h.trans h')
        simp [h, this]
      · simp [h]

/-- Congruence is preserved by integer matrix products on both sides. -/
theorem cong_mul {κ μ ν ρ : Type*} [Fintype μ] [Fintype ν] (m : ℤ) (P : Matrix κ μ ℤ)
    (X Y : Matrix μ ν ℤ) (Q : Matrix ν ρ ℤ) (h : Cong m X Y) : Cong m (P * X * Q) (P * Y * Q) := by
  intro u v
  have : (P * X * Q) u v - (P * Y * Q) u v = (P * (X - Y) * Q) u v := by
    simp [Matrix.mul_sub, Matrix.sub_mul]
  rw [this, Matrix.mul_apply]
  refine Finset.dvd_sum fun j _ => Dvd.dvd.mul_right ?_ _
  rw [Matrix.mul_apply]
  exact Finset.dvd_sum fun i _ => Dvd.dvd.mul_left (by simpa using h i j) _

end Abstract

/-! ## The Walsh matrix on `N` bits -/

/-- Words of `N` bits. -/
abbrev Word (N : ℕ) := Fin N → Fin 2

/-- The tensor power of a one-bit matrix, as a matrix on words. -/
def prodMat {N : ℕ} (a : Matrix (Fin 2) (Fin 2) ℤ) : Matrix (Word N) (Word N) ℤ :=
  Matrix.of fun x y => ∏ i, a (x i) (y i)

theorem prodMat_mul {N : ℕ} (a b : Matrix (Fin 2) (Fin 2) ℤ) :
    prodMat (N := N) a * prodMat b = prodMat (a * b) := by
  ext x y
  simp only [prodMat, Matrix.of_apply, Matrix.mul_apply]
  rw [Fintype.prod_sum]
  simp only [Finset.prod_mul_distrib]

theorem prodMat_diagonal {N : ℕ} (d : Fin 2 → ℤ) :
    prodMat (N := N) (diagonal d) = diagonal fun x => ∏ i, d (x i) := by
  ext x y
  simp only [prodMat, Matrix.of_apply, diagonal_apply]
  by_cases hxy : x = y
  · subst hxy; simp
  · obtain ⟨i, hi⟩ : ∃ i, x i ≠ y i := by
      by_contra hc
      exact hxy (funext fun i => by by_contra h; exact hc ⟨i, h⟩)
    rw [ite_eq_right hxy]
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [hi])

theorem prodMat_one {N : ℕ} : prodMat (N := N) (1 : Matrix (Fin 2) (Fin 2) ℤ) = 1 := by
  have h : (1 : Matrix (Fin 2) (Fin 2) ℤ) = diagonal fun _ => 1 := diagonal_one.symm
  rw [h, prodMat_diagonal]
  simp

def H1 : Matrix (Fin 2) (Fin 2) ℤ := !![1, 1; 1, -1]
def L1 : Matrix (Fin 2) (Fin 2) ℤ := !![1, 0; 1, -1]
def R1 : Matrix (Fin 2) (Fin 2) ℤ := !![1, -1; 0, 1]
def R1inv : Matrix (Fin 2) (Fin 2) ℤ := !![1, 1; 0, 1]

/-- The bit weight `d 0 = 1`, `d 1 = 2`. -/
def bitDiag : Fin 2 → ℤ := fun c => if c = 1 then 2 else 1

theorem one_bit : L1 * H1 * R1 = diagonal bitDiag := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [L1, H1, R1, bitDiag, Matrix.mul_apply, Fin.sum_univ_two]

theorem L1_inv : L1 * L1 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [L1, Matrix.mul_apply, Fin.sum_univ_two]

theorem R1_inv : R1 * R1inv = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [R1, R1inv, Matrix.mul_apply, Fin.sum_univ_two]

theorem R1inv_inv : R1inv * R1 = 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [R1, R1inv, Matrix.mul_apply, Fin.sum_univ_two]

/-- The Walsh matrix on `N` bits. -/
def walsh (N : ℕ) : Matrix (Word N) (Word N) ℤ := prodMat H1

theorem walsh_apply {N : ℕ} (x y : Word N) :
    walsh N x y = ∏ i, (if x i = 1 ∧ y i = 1 then -1 else 1) := by
  simp only [walsh, prodMat, Matrix.of_apply]
  refine Finset.prod_congr rfl fun i _ => ?_
  generalize x i = a
  generalize y i = b
  fin_cases a <;> fin_cases b <;> simp [H1]

/-- Number of one bits. -/
def weight {N : ℕ} (x : Word N) : ℕ := (univ.filter fun i => x i = 1).card

theorem prod_bitDiag {N : ℕ} (x : Word N) : ∏ i, bitDiag (x i) = (2 : ℤ) ^ weight x := by
  simp only [bitDiag, weight]
  rw [Finset.prod_ite, Finset.prod_const, Finset.prod_const_one, mul_one]

theorem diagonalize (N : ℕ) :
    prodMat (N := N) L1 * walsh N * prodMat R1 = twoDiag (weight (N := N)) := by
  rw [walsh, prodMat_mul, prodMat_mul, one_bit, prodMat_diagonal, twoDiag]
  congr 1
  funext x
  exact prod_bitDiag x

theorem rank_transport {N : ℕ} (Z : Matrix (Word N) (Word N) ℤ) :
    ((prodMat (N := N) L1 * Z * prodMat R1).map (Int.castRingHom ℚ)).rank
      = (Z.map (Int.castRingHom ℚ)).rank := by
  have hL : IsUnit ((prodMat (N := N) L1).map (Int.castRingHom ℚ)).det := by
    apply Matrix.isUnit_det_of_left_inverse (B := (prodMat (N := N) L1).map (Int.castRingHom ℚ))
    rw [← Matrix.map_mul, prodMat_mul, L1_inv, prodMat_one, Matrix.map_one] <;> simp
  have hR : IsUnit ((prodMat (N := N) R1).map (Int.castRingHom ℚ)).det := by
    apply Matrix.isUnit_det_of_left_inverse (B := (prodMat (N := N) R1inv).map (Int.castRingHom ℚ))
    rw [← Matrix.map_mul, prodMat_mul, R1inv_inv, prodMat_one, Matrix.map_one] <;> simp
  rw [Matrix.map_mul, Matrix.map_mul, rank_mul_eq_left_of_isUnit_det _ _ hR,
    rank_mul_eq_right_of_isUnit_det _ _ hL]

/-- **Single split, exact count.** For the Walsh matrix on `N` bits and any `q`:
every integer matrix congruent to it modulo `2^q` has rank over `ℚ` at least the number of
words of weight `< q`, and some integer product of that inner width is congruent to it. -/
theorem walsh_single_split (N q : ℕ) :
    (∀ Z : Matrix (Word N) (Word N) ℤ, Cong (2 ^ q) Z (walsh N) →
        Fintype.card {u : Word N // weight u < q} ≤ (Z.map (Int.castRingHom ℚ)).rank) ∧
    (∃ (A : Matrix (Word N) {u : Word N // weight u < q} ℤ)
        (B : Matrix {u : Word N // weight u < q} (Word N) ℤ),
        Cong (2 ^ q) (A * B) (walsh N)) := by
  constructor
  · intro Z hZ
    have h := cong_mul (2 ^ q) (prodMat (N := N) L1) Z (walsh N) (prodMat (N := N) R1) hZ
    rw [diagonalize] at h
    have := card_le_rank (weight (N := N)) q _ h
    rwa [rank_transport] at this
  · obtain ⟨A, B, hAB⟩ := exists_factor (weight (N := N)) q
    refine ⟨prodMat (N := N) L1 * A, B * prodMat (N := N) R1inv, ?_⟩
    have h := cong_mul (2 ^ q) (prodMat (N := N) L1) (A * B) (twoDiag weight)
      (prodMat (N := N) R1inv) hAB
    rw [← diagonalize] at h
    have e1 : prodMat (N := N) L1 * (A * B) * prodMat (N := N) R1inv
        = prodMat (N := N) L1 * A * (B * prodMat (N := N) R1inv) := by
      simp only [Matrix.mul_assoc]
    have e2 : prodMat (N := N) L1 * (prodMat (N := N) L1 * walsh N * prodMat (N := N) R1)
        * prodMat (N := N) R1inv = walsh N := by
      rw [← Matrix.mul_assoc, ← Matrix.mul_assoc, prodMat_mul, L1_inv, prodMat_one,
        Matrix.one_mul, Matrix.mul_assoc, prodMat_mul, R1_inv, prodMat_one, Matrix.mul_one]
    rw [e1, e2] at h
    exact h

/-- Words of `N` bits are subsets of the bit positions. -/
def wordEquiv (N : ℕ) : Word N ≃ Finset (Fin N) where
  toFun x := univ.filter fun i => x i = 1
  invFun s i := if i ∈ s then 1 else 0
  left_inv x := by
    funext i
    by_cases h : x i = 1
    · simp [h]
    · have h0 : x i = 0 := by
        rcases Fin.exists_fin_two.mp ⟨x i, rfl⟩ with h' | h'
        · exact h'
        · exact absurd h' h
      simp [h0]
  right_inv s := by
    ext i
    by_cases h : i ∈ s <;> simp [h]

/-- The count: `#{u : weight u < q} = ∑_{j < q} C(N, j)`. -/
theorem card_weight_lt (N q : ℕ) :
    Fintype.card {u : Word N // weight u < q} = ∑ j ∈ Finset.range q, N.choose j := by
  classical
  have e : {u : Word N // weight u < q} ≃ {s : Finset (Fin N) // s.card < q} :=
    (wordEquiv N).subtypeEquiv fun u => by simp [weight, wordEquiv]
  rw [Fintype.card_congr e, Fintype.card_subtype]
  have hset : (univ.filter fun s : Finset (Fin N) => s.card < q)
      = (Finset.range q).biUnion fun j => Finset.powersetCard j univ := by
    ext s
    simp [Finset.mem_powersetCard]
  rw [hset, Finset.card_biUnion]
  · refine Finset.sum_congr rfl fun j _ => ?_
    rw [Finset.card_powersetCard, Finset.card_univ, Fintype.card_fin]
  · intro i _ j _ hij
    exact Finset.disjoint_left.mpr fun s hs ht =>
      hij ((Finset.mem_powersetCard.mp hs).2.symm.trans (Finset.mem_powersetCard.mp ht).2)

/-- The single-split count as a binomial sum. -/
theorem walsh_single_split_count (N q : ℕ) :
    (∀ Z : Matrix (Word N) (Word N) ℤ, Cong (2 ^ q) Z (walsh N) →
        ∑ j ∈ Finset.range q, N.choose j ≤ (Z.map (Int.castRingHom ℚ)).rank) ∧
    (∃ (A : Matrix (Word N) {u : Word N // weight u < q} ℤ)
        (B : Matrix {u : Word N // weight u < q} (Word N) ℤ),
        Cong (2 ^ q) (A * B) (walsh N)) ∧
    Fintype.card {u : Word N // weight u < q} = ∑ j ∈ Finset.range q, N.choose j := by
  refine ⟨fun Z hZ => ?_, (walsh_single_split N q).2, card_weight_lt N q⟩
  rw [← card_weight_lt]
  exact (walsh_single_split N q).1 Z hZ

/-- Any factorization over `ℚ` through `r` coordinates has `r ≥ rank`. -/
theorem terms_ge_rank {N r : ℕ} (A : Matrix (Word N) (Fin r) ℚ) (B : Matrix (Fin r) (Word N) ℚ) :
    (A * B).rank ≤ r :=
  (rank_mul_le_left A B).trans ((rank_le_card_width A).trans_eq (Fintype.card_fin r))

#print axioms walsh_single_split
#print axioms walsh_single_split_count
#print axioms terms_ge_rank

end WalshSplit
