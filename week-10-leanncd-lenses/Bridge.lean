import TorchLean.NN.VJPOp
import para.data_structure.Lens
import para.processing.SavedValue
import Mathlib.CategoryTheory.Monoidal.Types.Basic

/-!
# TorchLean's VJP specs as LeanNCD lenses

A `TorchLean.VJPOp α σ τ` is a forward map `Tensor α σ → Tensor α τ` with a backward map that
reads the input and the incoming cotangent. That is a lens of LeanNCD's `Lens (Type)`, with the
backward map uncurried. Composition (`VJPOp.compose`) is lens composition and the identity spec is
the identity lens, both by definition, so every composite of VJP specs is a composite of lenses.
A VJP spec is also LeanNCD's input-saving component (`SavingComponent.inputSaving`).

Scope: the lens and saving theorems hold for every `VJPOp` over every `Storage α`, and `mlp` is one
worked instance. A linear layer's weight and bias are held constant, as in `VJPOp.linear`.
Training needs them as parameters, through LeanNCD's `para`; that is not done here. The theorems
are equalities of lenses, not of saved values or runtime memory.

Checked against TorchLean v2.0 (main `4da8d63b`) and a local copy of LeanNCD (`6aa9079`) moved to
Lean 4.37.0 and Mathlib v4.37.0.
-/

open CategoryTheory LeanNCD TorchLean

namespace TLNCD

universe u

variable (α : Type) [Storage α]

/-- The lens object of a shape: tensors forward and cotangent tensors backward. -/
abbrev obj (σ : Shape) : Lens (Type) := ⟨Tensor α σ, Tensor α σ⟩

/-- A VJP spec as a lens: its forward map, and its backward map on (input, cotangent) pairs. -/
def toLens {σ τ : Shape} (f : VJPOp α σ τ) : obj α σ ⟶ obj α τ :=
  Lens.mk' (C := Type) (TypeCat.ofHom f.forward)
    (TypeCat.ofHom fun p : Tensor α σ × Tensor α τ => f.backward p.1 p.2)

/-- Composition of VJP specs is composition of lenses. -/
theorem toLens_compose {σ τ υ : Shape} (f : VJPOp α σ τ) (g : VJPOp α τ υ) :
    toLens α (f.compose g) = toLens α f ≫ toLens α g := by
  exact Lens.hom_ext rfl rfl

/-- The identity VJP spec is the identity lens. -/
theorem toLens_id (σ : Shape) : toLens α (VJPOp.id α σ) = 𝟙 (obj α σ) := by
  exact Lens.hom_ext rfl rfl

/-- A VJP spec as LeanNCD's input-saving component: it saves its input for the backward map. -/
def toSaving {σ τ : Shape} (f : VJPOp α σ τ) : SavingComponent (C := Type) (Tensor α σ) (Tensor α τ) :=
  SavingComponent.inputSaving (TypeCat.ofHom f.forward)
    (TypeCat.ofHom fun p : Tensor α σ × Tensor α τ => f.backward p.1 p.2)

/-- The input-saving component of a VJP spec has the spec's lens. -/
theorem toSaving_lens {σ τ : Shape} (f : VJPOp α σ τ) : (toSaving α f).lens = toLens α f := by
  exact Lens.hom_ext rfl rfl

/-- So LeanNCD's `lens_comp` gives the lens of composed VJP specs once more: composing the saving
components composes the specs' backward maps. `VJPOp` carries no derivative law, so this is not an
analytic chain rule. -/
theorem toSaving_comp_lens {σ τ υ : Shape} (f : VJPOp α σ τ) (g : VJPOp α τ υ) :
    ((toSaving α f).comp (toSaving α g)).lens = toLens α (f.compose g) := by
  rw [SavingComponent.lens_comp, toSaving_lens, toSaving_lens, toLens_compose]

/-! ## A two-layer network -/

section MLP
variable [Add α] [Mul α] [Zero α] [One α] [Max α] [BEq α] [LT α]
  [DecidableRel ((· > ·) : α → α → Prop)]

/-- `linear 2 3 ; relu ; linear 3 1` as one VJP spec. -/
def mlp (l₁ : Linear α 2 3) (l₂ : Linear α 3 1) : VJPOp α [2] [1] :=
  ((VJPOp.linear l₁).compose VJPOp.relu).compose (VJPOp.linear l₂)

/-- Its lens is the composite of the three layers' lenses. -/
theorem mlp_lens (l₁ : Linear α 2 3) (l₂ : Linear α 3 1) :
    toLens α (mlp α l₁ l₂) =
      toLens α (VJPOp.linear l₁) ≫ toLens α VJPOp.relu ≫ toLens α (VJPOp.linear l₂) := by
  simp only [mlp, toLens_compose, Category.assoc]

omit [One α] [Max α] [BEq α] [LT α] [DecidableRel ((· > ·) : α → α → Prop)] in
/-- A linear layer's backward map ignores the input, so it is also LeanNCD's component that saves
nothing (`SavingComponent.ofNothing`), with the same lens. -/
theorem linear_saves_nothing {m n : Nat} (l : Linear α m n) :
    (SavingComponent.ofNothing (C := Type) (TypeCat.ofHom (VJPOp.linear l).forward)
      (TypeCat.ofHom fun dy => Linear.backwardInput l.weight dy)).lens =
      toLens α (VJPOp.linear l) := by
  exact Lens.hom_ext rfl rfl

end MLP

end TLNCD

/-! ## Where floats leave the algebra

A tensor used twice gets the sum of two cotangents, and with three uses the order of the sums
matters in binary64. Reverse-derivative categories assume that addition is associative. -/

#eval ((0.1 : Float) + 0.2) + 0.3
#eval (0.1 : Float) + (0.2 + 0.3)
#eval (((0.1 : Float) + 0.2) + 0.3) == (0.1 + (0.2 + 0.3))
#eval ((((0.1 : Float) + 0.2) + 0.3).toBits, ((0.1 : Float) + (0.2 + 0.3)).toBits)

#print axioms TLNCD.toLens_compose
#print axioms TLNCD.toLens_id
#print axioms TLNCD.toSaving_lens
#print axioms TLNCD.toSaving_comp_lens
#print axioms TLNCD.mlp_lens
#print axioms TLNCD.linear_saves_nothing
