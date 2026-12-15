/-
Copyright (c) 2026 Robert Joseph George
Released under the MIT license.
-/

module

public import TorchLeanGPT.Model
public import TorchLean.NN.Attention.CausalMask
public import Mathlib.Algebra.BigOperators.Fin
import TorchLean.NN.Softmax

/-!
# Weighted rows and causal attention

Hard causal attention gives every strict-future position zero forward weight and zero backward
score gradient, and rows with zero weight make no direct contribution to a weighted objective. Both
facts are stated here, for the hard-mask attention specification and for weighted sums of row
losses.

The next-token and target-mask theorems sit in `Run.lean`, next to the two batch builders the
trainer calls (`causal_window_target_is_next_token`, `causal_record_target_is_next_token`, and
`causal_window_mask_is_next_target`).
-/

@[expose] public section

open TorchLean
open scoped BigOperators

namespace TorchLeanGPT

/--
Two row-wise quantities that agree wherever the weight is nonzero have the same weighted sum.

For assistant-only training this says that zero-weight rows make no direct contribution to the
objective. It applies to losses, or to derivative values proved equal elsewhere, and does not
differentiate the runtime loss.
-/
theorem weighted_rows_eq_of_eq_on_support
    {n : Nat} (weights left right : Fin n → ℝ)
    (hEqual : ∀ i, weights i ≠ 0 → left i = right i) :
    ∑ i, weights i * left i = ∑ i, weights i * right i := by
  apply Finset.sum_congr rfl
  intro i _
  by_cases hWeight : weights i = 0
  · simp [hWeight]
  · rw [hEqual i hWeight]

/-- Row-wise version for matrices: a zero weight coordinate has zero score derivative. -/
private theorem softmax_backward_get2_zero_at_zero_weight
    {m n : Nat}
    (weights dWeights : Tensor ℝ [m, n])
    (i : Fin m) (j : Fin n)
    (hWeight : Tensor.get2 weights i j = 0) :
    Tensor.get2
      (Softmax.backwardFromWeights weights dWeights) i j = 0 := by
  cases m with
  | zero => exact Fin.elim0 i
  | succ m =>
    have hrow := Softmax.getScalar_backwardFromWeights
      (weights.unstack i) (dWeights.unstack i) j
    have hzero : (weights.unstack i).getScalar j = 0 := by
      rwa [← Tensor.get2_eq_getScalar_unstack]
    rw [hzero, zero_mul] at hrow
    simpa only [Tensor.get2_eq_getScalar_unstack, Softmax.backwardFromWeights,
      Tensor.unstack_stackLeading] using hrow

/--
Strict-future attention coordinates carry neither forward weight nor backward score gradient.

Scores and incoming weight gradients are arbitrary, so the zeros come from the causal hard mask and
not from the values of any trained checkpoint.
-/
theorem causal_attention_blocks_future_forward_and_backward
    {context : Nat}
    (scores dWeights : Tensor ℝ [context, context])
    (i j : Fin context)
    (future : i.val < j.val) :
    let weights :=
      Softmax.innermost scores (some (Attention.causalMask context))
    Tensor.get2 weights i j = 0 ∧
      Tensor.get2
        (Softmax.backwardFromWeights weights dWeights) i j = 0 := by
  dsimp
  have hForward :=
    Softmax.innermost_causalMask_eq_zero (diagonal := 0) scores i j future
  exact ⟨hForward,
    softmax_backward_get2_zero_at_zero_weight
      (Softmax.innermost scores (some (Attention.causalMask context)))
      dWeights i j hForward⟩

end TorchLeanGPT
