import TorchLean.NN.VJPOp
import TorchLean.NN.Models.MLP
import TorchLean.NN.FDeriv.MLP
import para.data_structure.Lens
import para.data_structure.LensMonoidal
import para.data_structure.GrabDrop
import para.processing.SavedValue
import Mathlib.CategoryTheory.Monoidal.Types.Basic
import Mathlib.CategoryTheory.PathCategory.Basic

/-!
# TorchLean's VJP specs as LeanNCD lenses

A `TorchLean.VJPOp α σ τ` is a forward map `Tensor α σ → Tensor α τ` with a backward map that
reads the input and the incoming cotangent. That is a lens of LeanNCD's `Lens (Type)`, with the
backward map uncurried (`toLens`).

What this file proves, for every `VJPOp` over every `Storage α`:

* VJP specs form a category `VJPCat α` (objects are shapes, composition is `VJPOp.compose`), and
  `toLens` is a functor `lensFunctor α : VJPCat α ⥤ Lens (Type)` (`toLens_compose`, `toLens_id`).
* So a chain of specs of any length, composed with `VJPOp.compose`, has as its lens the composite
  of the lenses of its links (`toLens_composePath`).
* A VJP spec is LeanNCD's input-saving component (`toSaving_lens`, `toSaving_comp_lens`). A spec
  whose backward map ignores its input is also the component that saves nothing
  (`ofNothing_lens`) and a base lens (`toLens_eq_base`).

Then one family of instances, the two-layer networks `mlp` of any widths: their lens is the
composite of the three layers' lenses (`mlp_lens`, a corollary of the chain theorem), `mlp` is
TorchLean's own `MLP.vjpOp` over a `Context α` (`mlp_eq_vjpOp`), and over `ℝ` the backward map of
its lens is the adjoint of the derivative wherever no hidden pre-activation is zero
(`vjpOp_lens_revMap_eq_fderiv`, from TorchLean's `MLP.vjpOp_backward_eq_fderiv`).

The last section puts the weights on LeanNCD's grab tape. A grab-drop triplet over lenses
(`GBTriplet`, a morphism `P ⊗ X ⟶ Y ⊗ Q` with a tape `P` of named parameter slots; LeanNCD's
grab-drop category `GB`, which plays the role of `Para`, is its quotient by rearranging the
tapes with every slot's name kept)
carries a linear layer with its weight and bias as parameters (`linearGB`), and two of them with a
ReLU between compose, by `GBTriplet.comp`, into the two-layer network (`mlpGB`). Feeding fixed
weights gives back the constant-weight lenses (`linearPara_fixed`, `mlpGB_fixed`), and the
backward maps return TorchLean's weight, bias and input gradients (`linearPara_revMap`,
`mlpGB_revMap`). These are statements about triplets, not about morphisms of `GB`: LeanNCD builds
`GB C` only for a braided `C`, and it has no braiding on `Lens C`. The section covers linear
layers and the two-layer family, not arbitrary chains of parametric layers.

Scope: equalities of lenses, that is of forward and backward maps, not of saved values or
runtime memory. `VJPOp` carries no derivative law, so outside the `ℝ` theorem nothing here says
that a backward map is a derivative.

Checked against TorchLean v2.0 (main `4da8d63b`) and a local copy of LeanNCD (`6aa9079`) moved to
Lean 4.37.0 and Mathlib v4.37.0.
-/

open CategoryTheory MonoidalCategory LeanNCD TorchLean

namespace TLNCD

variable (α : Type) [Storage α]

/-! ## VJP specs as lenses -/

/-- The lens object of a shape: tensors forward and cotangent tensors backward. -/
abbrev obj (σ : Shape) : Lens (Type) := ⟨Tensor α σ, Tensor α σ⟩

/-- A VJP spec as a lens: its forward map, and its backward map on (input, cotangent) pairs. -/
def toLens {σ τ : Shape} (f : VJPOp α σ τ) : obj α σ ⟶ obj α τ :=
  Lens.mk' (C := Type) (TypeCat.ofHom f.forward)
    (TypeCat.ofHom fun p : Tensor α σ × Tensor α τ => f.backward p.1 p.2)

/-- The forward map of `toLens α f` is `f.forward`. -/
@[simp] theorem toLens_fwdMap_apply {σ τ : Shape} (f : VJPOp α σ τ) (x : Tensor α σ) :
    (toLens α f).fwdMap x = f.forward x := rfl

/-- The backward map of `toLens α f` at `(x, dy)` is `f.backward x dy`. -/
@[simp] theorem toLens_revMap_apply {σ τ : Shape} (f : VJPOp α σ τ) (x : Tensor α σ)
    (dy : Tensor α τ) :
    (toLens α f).revMap (show Tensor α σ ⊗ Tensor α τ from (x, dy)) = f.backward x dy := rfl

/-- Composing two VJP specs with `VJPOp.compose` composes their lenses. -/
theorem toLens_compose {σ τ υ : Shape} (f : VJPOp α σ τ) (g : VJPOp α τ υ) :
    toLens α (f.compose g) = toLens α f ≫ toLens α g := by
  exact Lens.hom_ext rfl rfl

/-- The identity VJP spec is the identity lens. -/
theorem toLens_id (σ : Shape) : toLens α (VJPOp.id α σ) = 𝟙 (obj α σ) := by
  exact Lens.hom_ext rfl rfl

/-! ## The category of VJP specs, and chains of any length -/

/-- Shapes, as the objects of the category whose morphisms are the VJP specs over `α`. -/
def VJPCat (α : Type) [Storage α] : Type := Shape

/-- VJP specs form a category under `VJPOp.compose`, with `VJPOp.id` as identities. The three
laws hold by definition. -/
instance : Category (VJPCat α) where
  Hom σ τ := VJPOp α σ τ
  id σ := VJPOp.id α σ
  comp f g := VJPOp.compose f g
  id_comp _ := rfl
  comp_id _ := rfl
  assoc _ _ _ := rfl

/-- A shape as an object of `VJPCat α`. -/
abbrev VJPCat.of (σ : Shape) : VJPCat α := σ

/-- A VJP spec as a morphism of `VJPCat α`. -/
abbrev VJPCat.hom {σ τ : Shape} (f : VJPOp α σ τ) : VJPCat.of α σ ⟶ VJPCat.of α τ := f

/-- `toLens` is a functor from VJP specs to LeanNCD's lenses. -/
@[simps]
def lensFunctor : VJPCat α ⥤ Lens (Type) where
  obj σ := obj α σ
  map f := toLens α f
  map_id σ := toLens_id α σ
  map_comp f g := toLens_compose α f g

/-- A functor sends the composite of a path to the composite of the path of images. Mathlib
states this at the level of functors (`Quiv.pathComposition_naturality`); this is the form for one
path, proved directly by induction. -/
theorem map_composePath {C D : Type*} [Category C] [Category D] (F : C ⥤ D) {X Y : C}
    (p : Quiver.Path X Y) : F.map (composePath p) = composePath (F.toPrefunctor.mapPath p) := by
  induction p with
  | nil => simp
  | cons p e ih => simp [ih]

/-- A chain of VJP specs of any length, composed with `VJPOp.compose` from the left (a path `p`
of `VJPCat α`), has as its lens the composite of the lenses of its links. -/
theorem toLens_composePath {σ τ : VJPCat α} (p : Quiver.Path σ τ) :
    toLens α (composePath p) = composePath ((lensFunctor α).toPrefunctor.mapPath p) :=
  map_composePath (lensFunctor α) p

/-! ## Saving components -/

/-- A VJP spec as LeanNCD's input-saving component: it saves its input for the backward map. -/
def toSaving {σ τ : Shape} (f : VJPOp α σ τ) :
    SavingComponent (C := Type) (Tensor α σ) (Tensor α τ) :=
  SavingComponent.inputSaving (TypeCat.ofHom f.forward)
    (TypeCat.ofHom fun p : Tensor α σ × Tensor α τ => f.backward p.1 p.2)

/-- The input-saving component of a VJP spec has the spec's lens. -/
theorem toSaving_lens {σ τ : Shape} (f : VJPOp α σ τ) : (toSaving α f).lens = toLens α f := by
  exact Lens.hom_ext rfl rfl

/-- Composing the input-saving components of two specs gives the lens of the composed spec, by
LeanNCD's `lens_comp`. `VJPOp` carries no derivative law, so this is not an analytic chain
rule. -/
theorem toSaving_comp_lens {σ τ υ : Shape} (f : VJPOp α σ τ) (g : VJPOp α τ υ) :
    ((toSaving α f).comp (toSaving α g)).lens = toLens α (f.compose g) := by
  rw [SavingComponent.lens_comp, toSaving_lens, toSaving_lens, toLens_compose]

/-- If a spec's backward map ignores its input, `f.backward x dy = r dy` for all `x` and `dy`,
then LeanNCD's component that saves nothing, with forward map `f.forward` and backward map `r`,
has the spec's lens. -/
theorem ofNothing_lens {σ τ : Shape} (f : VJPOp α σ τ) (r : Tensor α τ → Tensor α σ)
    (h : ∀ x dy, f.backward x dy = r dy) :
    (SavingComponent.ofNothing (C := Type) (TypeCat.ofHom f.forward) (TypeCat.ofHom r)).lens =
      toLens α f := by
  exact Lens.hom_ext rfl (TypeCat.homEquiv.injective (funext fun p => (h p.1 p.2).symm))

/-- If a spec's backward map ignores its input, `f.backward x dy = r dy`, its lens is LeanNCD's
base lens of `f.forward` and `r`. -/
theorem toLens_eq_base {σ τ : Shape} (f : VJPOp α σ τ) (r : Tensor α τ → Tensor α σ)
    (h : ∀ x dy, f.backward x dy = r dy) :
    toLens α f = Lens.base (C := Type) (TypeCat.ofHom f.forward) (TypeCat.ofHom r) := by
  exact Lens.hom_ext rfl (TypeCat.homEquiv.injective (funext fun p => h p.1 p.2))

/-! ## Two-layer networks -/

section MLP
variable [Add α] [Mul α] [Zero α] [One α] [Max α] [BEq α] [LT α]
  [DecidableRel ((· > ·) : α → α → Prop)]

/-- `linear m n ; relu ; linear n k` as one VJP spec, composed from the left. -/
def mlp {m n k : Nat} (l₁ : Linear α m n) (l₂ : Linear α n k) : VJPOp α [m] [k] :=
  ((VJPOp.linear l₁).compose VJPOp.relu).compose (VJPOp.linear l₂)

/-- The chain `linear l₁, relu, linear l₂` as a path of `VJPCat α`. -/
abbrev mlpPath {m n k : Nat} (l₁ : Linear α m n) (l₂ : Linear α n k) :
    Quiver.Path (VJPCat.of α [m]) (VJPCat.of α [k]) :=
  ((Quiver.Path.nil.cons (VJPCat.hom α (VJPOp.linear l₁))).cons
    (VJPCat.hom α (VJPOp.relu (s := [n])))).cons (VJPCat.hom α (VJPOp.linear l₂))

/-- The lens of a two-layer network is the composite of its three layers' lenses. -/
theorem mlp_lens {m n k : Nat} (l₁ : Linear α m n) (l₂ : Linear α n k) :
    toLens α (mlp α l₁ l₂) =
      toLens α (VJPOp.linear l₁) ≫ toLens α VJPOp.relu ≫ toLens α (VJPOp.linear l₂) := by
  exact (toLens_composePath α (mlpPath α l₁ l₂)).trans (by simp; rfl)

omit [One α] [Max α] [BEq α] [LT α] [DecidableRel ((· > ·) : α → α → Prop)] in
/-- A linear layer's backward map ignores the input, so it is also LeanNCD's component that saves
nothing (`SavingComponent.ofNothing`), with the same lens. -/
theorem linear_saves_nothing {m n : Nat} (l : Linear α m n) :
    (SavingComponent.ofNothing (C := Type) (TypeCat.ofHom (VJPOp.linear l).forward)
      (TypeCat.ofHom fun dy => Linear.backwardInput l.weight dy)).lens =
      toLens α (VJPOp.linear l) :=
  ofNothing_lens α _ _ fun _ _ => rfl

end MLP

/-! ## TorchLean's own `MLP.vjpOp` -/

section Context
variable [Context α]

/-- Over a TorchLean `Context α`, whose operations fill in the scalar operations `mlp` needs,
`mlp` is TorchLean's `MLP.vjpOp`. The two nest the composition differently,
`(linear ; relu) ; linear` against `linear ; (relu ; linear)`, and `VJPOp.compose` is associative
by definition. -/
theorem mlp_eq_vjpOp {m n k : Nat} (l₁ : Linear α m n) (l₂ : Linear α n k) :
    mlp α l₁ l₂ = MLP.vjpOp l₁ l₂ := rfl

/-- The lens of TorchLean's `MLP.vjpOp` is the composite of its three layers' lenses. -/
theorem vjpOp_lens {m n k : Nat} (l₁ : Linear α m n) (l₂ : Linear α n k) :
    toLens α (MLP.vjpOp l₁ l₂) =
      toLens α (VJPOp.linear l₁) ≫ toLens α VJPOp.relu ≫ toLens α (VJPOp.linear l₂) := by
  rw [← mlp_eq_vjpOp, mlp_lens]

end Context

/-- Over `ℝ`, if no hidden pre-activation `W₁ x + b₁` is zero, the backward map of the lens of
`MLP.vjpOp` at `(x, δ)` is the adjoint of the derivative of the network at `x`, applied to `δ`.
This is TorchLean's `MLP.vjpOp_backward_eq_fderiv` read through `toLens`. -/
theorem vjpOp_lens_revMap_eq_fderiv {m n k : Nat} (l₁ : Linear ℝ m n) (l₂ : Linear ℝ n k)
    (x : Tensor ℝ [m]) (hx : ∀ i : Fin n, Tensor.getScalar (Linear.forward l₁ x) i ≠ 0)
    (δ : Tensor ℝ [k]) :
    Tensor.vectorToVec
        ((toLens ℝ (MLP.vjpOp l₁ l₂)).revMap (show Tensor ℝ [m] ⊗ Tensor ℝ [k] from (x, δ))) =
      (fderiv ℝ (Vec.mlp l₁ l₂) (Tensor.vectorToVec x)).adjoint (Tensor.vectorToVec δ) :=
  MLP.vjpOp_backward_eq_fderiv l₁ l₂ x hx δ

/-! ## Weights as parameters

A grab-drop triplet `X ⟶ Y` of LeanNCD (`GBTriplet`) carries a grab tape `P` of named parameter
slots, a drop tape `Q` and a map `P ⊗ X ⟶ Y ⊗ Q`. For a braided `C`, and up to rearranging the
tapes with every slot's name kept, these are the morphisms of LeanNCD's grab-drop category,
which plays the role of `Para`. Over `C = Lens (Type)`, a linear layer with its weight and bias on
the grab tape is such a triplet. -/

section Params
variable [Add α] [Mul α] [Zero α]

/-- The lens object of a linear layer's parameters: weight and bias forward, their gradients
backward. -/
abbrev paramObj (m n : Nat) : Lens (Type) := ⟨Linear α m n, Linear α m n⟩

/-- A linear layer with its parameters as an input: forward `(l, x) ↦ l.weight x + l.bias`, and
backward TorchLean's one-sample `Linear.backward`, which returns the parameter gradients and the
input gradient. -/
def linearPara (m n : Nat) : paramObj α m n ⊗ obj α [m] ⟶ obj α [n] :=
  Lens.mk' (C := Type)
    (TypeCat.ofHom fun p : Linear α m n × Tensor α [m] => Linear.forward p.1 p.2)
    (TypeCat.ofHom fun q : (Linear α m n × Tensor α [m]) × Tensor α [n] =>
      let g := Linear.backward .scalar q.1.1 q.1.2 q.2
      (g.parameters, g.input))

/-- The backward map of `linearPara` at `((l, x), dy)` is TorchLean's `Linear.backward` at one
sample: the weight gradient `dy ⊗ x`, the bias gradient `dy` and the input gradient `Wᵀ dy`. -/
theorem linearPara_revMap {m n : Nat} (l : Linear α m n) (x : Tensor α [m]) (dy : Tensor α [n]) :
    (linearPara α m n).revMap
        (show (Linear α m n ⊗ Tensor α [m]) ⊗ Tensor α [n] from ((l, x), dy)) =
      ((Linear.backward .scalar l x dy).parameters, Linear.backwardInput l.weight dy) := rfl

/-- The lens `𝟙 ⟶ ⟨P, P⟩` of a fixed parameter value `p`: forward `p`, and the parameter's
gradient is dropped. -/
def point {P : Type} (p : P) : 𝟙_ (Lens (Type)) ⟶ ⟨P, P⟩ :=
  Lens.mk' (C := Type) (TypeCat.ofHom fun _ => p) (TypeCat.ofHom fun _ => PUnit.unit)

/-- Feeding fixed parameters `l` to `linearPara` gives the constant-weight lens of
`VJPOp.linear l`. -/
theorem linearPara_fixed {m n : Nat} (l : Linear α m n) :
    (λ_ (obj α [m])).inv ≫ (point l ▷ obj α [m]) ≫ linearPara α m n =
      toLens α (VJPOp.linear l) := by
  refine Lens.hom_ext rfl ?_
  ext ⟨x, dy⟩
  rfl

/-- A linear layer as a grab-drop triplet over lenses: its parameters sit on the grab tape in the
slot `u`, and nothing is dropped. -/
def linearGB (u : UID) (m n : Nat) : GBTriplet (C := Lens (Type)) (obj α [m]) (obj α [n]) where
  grab := .slot u (paramObj α m n)
  drop := .unit
  underlying := linearPara α m n ≫ (ρ_ _).inv

section MLPGB
variable [One α] [Max α] [BEq α] [LT α] [DecidableRel ((· > ·) : α → α → Prop)]

/-- The two-layer network with both layers' parameters on the grab tape, slots `u₁` and `u₂`,
composed with `GBTriplet.comp`. ReLU enters as LeanNCD's tape-free `GB.baseTriplet` of its
lens. -/
def mlpGB (u₁ u₂ : UID) (m n k : Nat) : GBTriplet (C := Lens (Type)) (obj α [m]) (obj α [k]) :=
  ((linearGB α u₁ m n).comp (GB.baseTriplet (toLens α (VJPOp.relu (s := [n]))))).comp
    (linearGB α u₂ n k)

/-- The drop tape of `mlpGB` is three empty tapes, `𝟙 ⊗ (𝟙 ⊗ 𝟙)`; this lens removes it. -/
def dropUnits (Y : Lens (Type)) : Y ⊗ (𝟙_ _ ⊗ (𝟙_ _ ⊗ 𝟙_ _)) ⟶ Y :=
  Y ◁ ((𝟙_ _ ◁ (λ_ (𝟙_ _)).hom) ≫ (λ_ (𝟙_ _)).hom) ≫ (ρ_ Y).hom

/-- Feeding fixed parameters to `mlpGB` gives the constant-weight lens of `mlp`. The composite's
grab tape holds `l₂`, then the empty tape of ReLU, then `l₁`. -/
theorem mlpGB_fixed (u₁ u₂ : UID) {m n k : Nat} (l₁ : Linear α m n) (l₂ : Linear α n k) :
    (λ_ (obj α [m])).inv ≫ (point (l₂, (PUnit.unit, l₁)) ▷ obj α [m]) ≫
        (mlpGB α u₁ u₂ m n k).underlying ≫ dropUnits (obj α [k]) =
      toLens α (mlp α l₁ l₂) := by
  refine Lens.hom_ext rfl ?_
  exact TypeCat.homEquiv.injective (funext fun _ => rfl)

/-- The backward map of `mlpGB` returns the gradients of both layers' parameters and of the
input. Each layer's parameter gradient is TorchLean's one-sample `Linear.backward` at that layer's
input and incoming cotangent: `x` and `dz = relu'(z) ⊙ W₂ᵀ dy` for the first layer, the hidden
activation `a = relu z` and `dy` for the second, with `z = W₁ x + b₁`. -/
theorem mlpGB_revMap (u₁ u₂ : UID) {m n k : Nat} (l₁ : Linear α m n) (l₂ : Linear α n k)
    (x : Tensor α [m]) (dy : Tensor α [k]) :
    (mlpGB α u₁ u₂ m n k).underlying.revMap
        (show ((Linear α n k ⊗ (PUnit ⊗ Linear α m n)) ⊗ Tensor α [m]) ⊗
            (Tensor α [k] ⊗ (PUnit ⊗ (PUnit ⊗ PUnit))) from
          (((l₂, (PUnit.unit, l₁)), x), (dy, (PUnit.unit, (PUnit.unit, PUnit.unit))))) =
      let z := Linear.forward l₁ x
      let a := (VJPOp.relu (s := [n])).forward z
      let dz := (VJPOp.relu (s := [n])).backward z (Linear.backwardInput l₂.weight dy)
      (((Linear.backward .scalar l₂ a dy).parameters,
          (PUnit.unit, (Linear.backward .scalar l₁ x dz).parameters)),
        Linear.backwardInput l₁.weight dz) := rfl

end MLPGB

end Params

end TLNCD

/-! ## Where floats leave the algebra

A tensor used twice gets the sum of two cotangents, and with three uses the order of the sums
matters in binary64. Reverse-derivative categories assume that addition is associative. -/

#eval ((0.1 : Float) + 0.2) + 0.3
#eval (0.1 : Float) + (0.2 + 0.3)
#eval (((0.1 : Float) + 0.2) + 0.3) == (0.1 + (0.2 + 0.3))
#eval ((((0.1 : Float) + 0.2) + 0.3).toBits, ((0.1 : Float) + (0.2 + 0.3)).toBits)

/-! ## The six statements of the first version, word for word -/

section OldStatements
open TLNCD
variable (α : Type) [Storage α]

example {σ τ υ : Shape} (f : VJPOp α σ τ) (g : VJPOp α τ υ) :
    toLens α (f.compose g) = toLens α f ≫ toLens α g := toLens_compose α f g
example (σ : Shape) : toLens α (VJPOp.id α σ) = 𝟙 (obj α σ) := toLens_id α σ
example {σ τ : Shape} (f : VJPOp α σ τ) : (toSaving α f).lens = toLens α f := toSaving_lens α f
example {σ τ υ : Shape} (f : VJPOp α σ τ) (g : VJPOp α τ υ) :
    ((toSaving α f).comp (toSaving α g)).lens = toLens α (f.compose g) := toSaving_comp_lens α f g
example [Add α] [Mul α] [Zero α] [One α] [Max α] [BEq α] [LT α]
    [DecidableRel ((· > ·) : α → α → Prop)] (l₁ : Linear α 2 3) (l₂ : Linear α 3 1) :
    toLens α (mlp α l₁ l₂) =
      toLens α (VJPOp.linear l₁) ≫ toLens α VJPOp.relu ≫ toLens α (VJPOp.linear l₂) :=
  mlp_lens α l₁ l₂
example [Add α] [Mul α] [Zero α] {m n : Nat} (l : Linear α m n) :
    (SavingComponent.ofNothing (C := Type) (TypeCat.ofHom (VJPOp.linear l).forward)
      (TypeCat.ofHom fun dy => Linear.backwardInput l.weight dy)).lens =
      toLens α (VJPOp.linear l) := linear_saves_nothing α l

end OldStatements

#print axioms TLNCD.toLens_fwdMap_apply
#print axioms TLNCD.toLens_revMap_apply
#print axioms TLNCD.toLens_compose
#print axioms TLNCD.toLens_id
#print axioms TLNCD.lensFunctor
#print axioms TLNCD.map_composePath
#print axioms TLNCD.toLens_composePath
#print axioms TLNCD.toSaving_lens
#print axioms TLNCD.toSaving_comp_lens
#print axioms TLNCD.ofNothing_lens
#print axioms TLNCD.toLens_eq_base
#print axioms TLNCD.mlp_lens
#print axioms TLNCD.linear_saves_nothing
#print axioms TLNCD.mlp_eq_vjpOp
#print axioms TLNCD.vjpOp_lens
#print axioms TLNCD.vjpOp_lens_revMap_eq_fderiv
#print axioms TLNCD.linearPara_revMap
#print axioms TLNCD.linearPara_fixed
#print axioms TLNCD.linearGB
#print axioms TLNCD.mlpGB
#print axioms TLNCD.mlpGB_fixed
#print axioms TLNCD.mlpGB_revMap
