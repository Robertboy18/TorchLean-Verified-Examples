import ModularWalsh.Finite

/-!
# Concrete bit widths

The general theorems of `WalshModular`, instantiated at sizes one might actually meet: an 8-bit
wraparound accumulator on 16-bit fields, and two 64-bit fields at two bits of precision.
Every number below is checked in the kernel.
-/

namespace WalshModular

open Finset

/-- Three 16-bit fields, an 8-bit wraparound accumulator, one fixed split per term: exactly
87,825,941 integer features, against `2^48` for exact arithmetic. -/
theorem three_fields_int8_one_split (s : Fin 3 → Bool) :
    IsLeast {r | ∃ f g : Fin r → (Fin 3 → Fin 16 → Bool) → ℤ,
        ∀ x y, splitEval (fun _ => s) f g x y ≡ walshK x y [ZMOD 2 ^ 8]} 87825941 := by
  have h := fixed_split (k := 3) (n := 16) s 8
  have hs : (∑ j ∈ range 8, (3 * 16).choose j) = 87825941 := by decide +kernel
  rwa [hs] at h

/-- Any number of 16-bit fields, an 8-bit accumulator, and terms that may swap fields however
they like: still at least 26,333 integer features. -/
theorem int8_swaps_lower {k : ℕ} (i₀ : Fin k) {ι : Type*} [Fintype ι] (s : ι → Fin k → Bool)
    (f g : ι → (Fin k → Fin 16 → Bool) → ℤ)
    (h : ∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ 8]) :
    26333 ≤ Fintype.card ι := by
  have hw := width_ge i₀ 8 s f g h
  have hs : (∑ j ∈ range 8, (16).choose j) = 26333 := by decide +kernel
  omega

/-- Two 64-bit fields at two bits: one fixed split needs exactly 129 features, swapping the second
pair of fields brings it down to exactly 65. -/
theorem two_bits_swaps_halve :
    IsLeast {r | ∃ f g : Fin r → (Fin 2 → Fin 64 → Bool) → ℤ,
        ∀ x y, splitEval (fun _ => fun _ => true) f g x y ≡ walshK x y [ZMOD 2 ^ 2]} 129 ∧
      (∀ x y : Fin 2 → Fin 64 → Bool, splitEval mixS mixF mixG x y ≡ walshK x y [ZMOD 2 ^ 2]) ∧
      Fintype.card (Option (Fin 64)) = 65 ∧
      (∀ {ι : Type} [Fintype ι] (s : ι → Fin 2 → Bool) (f g : ι → (Fin 2 → Fin 64 → Bool) → ℤ),
        (∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ 2]) → 65 ≤ Fintype.card ι) := by
  refine ⟨?_, (two_fields_mod_four (n := 64)).1, (two_fields_mod_four (n := 64)).2.1,
    (two_fields_mod_four (n := 64)).2.2⟩
  have h := fixed_split (k := 2) (n := 64) (fun _ => true) 2
  simpa [sum_range_succ] using h

end WalshModular

#print axioms WalshModular.three_fields_int8_one_split
#print axioms WalshModular.int8_swaps_lower
#print axioms WalshModular.two_bits_swaps_halve
