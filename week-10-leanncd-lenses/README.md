# So, is backprop really just composing lenses?

This week is a bit of a detour. Vincent Abbott and Gioele Zardini recently released [LeanNCD](https://github.com/mit-zardini-lab/leanncd), a Lean 4 library that accompanies their paper ["Grab, Drop, Glue"](https://arxiv.org/abs/2612.04311). It formalizes neural circuit diagrams, i.e., the categorical way of drawing and reasoning about deep learning architectures, along with backpropagation as composition of lenses. Very cool work. It's built on Mathlib, like TorchLean, which made it rather tempting to see how the two fit together.

So I wrote a small bridge between them. TorchLean's backward specifications turn out to be LeanNCD's lenses with essentially no work, and every composite of them is a composite of lenses. Then I went looking for the place where the category theory stops telling us what the computer does, and found it in a rather boring spot: the order in which gradients get added.

tl;dr: six theorems connecting TorchLean to LeanNCD, all by definition, with only the three standard axioms. Then two figures. The first marks every place in four open LLMs where the backward pass adds up several cotangents, which is where the bits get decided. The second takes the gradient of a small MNIST network and sums it in three perfectly reasonable orders: 40,647 of its 100,352 entries come out different.

## In plain words

Here's how I think about it. Every layer of a network knows two things: how to compute its output from its input, and, given how the loss changes with its output, how the loss changes with its input. A lens is just that pair of maps. Gluing layers together glues their lenses together, and backpropagation through the whole network falls out of the gluing. That's the categorical picture, and it is the same for an MLP, a transformer or a looped model.

The picture also shows the wiring. When a value is used in two places on the way forward, two gradients come back for it on the way back, and they have to be added. Over the real numbers it doesn't matter in which order. On a computer it does, because floating-point addition isn't associative. So the diagram tells us *where* the numbers can come out differently, and the implementation decides *how*. TorchLean writes that "how" down, as an explicit order for every sum.

## A bit of context

In LeanNCD, a lens from \((A, A')\) to \((B, B')\) is a pair of maps: a forward map \(f : A \to B\), and a backward map \(f^\sharp : A \times B' \to A'\) that takes the input and an incoming cotangent and returns a cotangent for the input. Composing two lenses composes the forward maps and chains the backward maps in the opposite direction. That is reverse-mode differentiation, written as a categorical construction rather than as a tape.

![A VJP specification as a lens](figures/fig1-lens.svg)

*Figure 1. One TorchLean `VJPOp` drawn as a LeanNCD lens: the forward map on top, the backward map below, and the dashed line for the input it saves.*

We already have exactly this object in TorchLean. A `VJPOp α σ τ` is a forward map from tensors of shape `σ` to tensors of shape `τ`, together with a backward map that reads the input and the incoming cotangent. The only difference is that TorchLean's backward map is curried. So the bridge is mostly a matter of uncurrying:

```lean
def toLens {σ τ : Shape} (f : VJPOp α σ τ) : obj α σ ⟶ obj α τ :=
  Lens.mk' (C := Type) (TypeCat.ofHom f.forward)
    (TypeCat.ofHom fun p : Tensor α σ × Tensor α τ => f.backward p.1 p.2)

theorem toLens_compose {σ τ υ : Shape} (f : VJPOp α σ τ) (g : VJPOp α τ υ) :
    toLens α (f.compose g) = toLens α f ≫ toLens α g := by
  exact Lens.hom_ext rfl rfl
```

Both sides agree by `rfl`, which I find quite nice: TorchLean's `VJPOp.compose` and LeanNCD's lens composition are literally the same definition. The identity spec is the identity lens in the same way.

LeanNCD also has a notion of what a layer saves for its backward pass (`SavingComponent`). A `VJPOp` is its input-saving component, and composing the saving components gives the lens of the composed specs once more. A linear layer's backward map doesn't look at its input, so it is also the component that saves nothing, with the same lens. That's the sort of statement that usually lives in a comment about activation memory.

![A two-layer network as lenses](figures/fig2-mlp.svg)

*Figure 2. `linear ; relu ; linear` as one VJP spec. `mlp_lens` says its lens is the composite of the three layers' lenses. ReLU saves its input, and the linear layers save nothing for the input cotangent.*

All six theorems (`toLens_compose`, `toLens_id`, `toSaving_lens`, `toSaving_comp_lens`, `mlp_lens` and `linear_saves_nothing`) hold for every `VJPOp` over every scalar type, and `#print axioms` gives `propext`, `Classical.choice` and `Quot.sound` for each. The network in Figure 2 is just one instance. NB: the weights are held constant here. Training needs them as parameters, which LeanNCD handles through its `para` construction. I haven't connected that part yet.

## Where do the bits get decided?

Here is the thing a lens doesn't see. When a value is used by two layers in the forward pass, its cotangent in the backward pass is the sum of two contributions. With three uses, we're adding three numbers, and over the reals it doesn't matter how. Reverse-derivative categories take this for granted: the cotangents form a commutative monoid. In binary64 they don't:

```lean
#eval ((((0.1 : Float) + 0.2) + 0.3).toBits, ((0.1 : Float) + (0.2 + 0.3)).toBits)
-- (4603579539098121012, 4603579539098121011)
```

![Two orders of the same sum](figures/fig3-sum-order.svg)

*Figure 3. The same three cotangents added in two orders. The lens is the same in both cases, but the binary64 words are 0x3FE3333333333334 and 0x3FE3333333333333.*

So the diagram tells us where a sum happens and how many terms it has. But which order does the hardware actually add them in? That's a choice of the implementation: PyTorch's autograd, a fused kernel, cuBLAS's reduction tree, whatever. This is exactly why we added reduction orders to TorchLean. Every sum can say in which order it combines its entries, as an explicit tree, and our error bounds come in the depth of that tree.

How many such sums are there in a real model, though? I took four open models, Inkling 2 Mini, DeepSeek-V4-Flash, Qwen3-Next-80B-A3B and MiniMax-M2.7, and drew one decoder layer of each in the style of the paper's diagrams, with every backward fan-in marked by its arity. Every count comes from the model's config and a line of its reference modeling code in transformers.

![Inkling 2 Mini's looped core](figures/fig4-inkling2-mini.svg)

*Figure 4. Inkling 2 Mini as lenses. Layers 6 to 17 run three times, each pass restarting from the output of layer 5, so the backward pass adds the three passes' cotangents for `x₀`, and the shared weights of the loop collect three gradients each.*

![Fan-ins in one decoder layer of four open models](figures/fig5-fanin.svg)

*Figure 5. One decoder layer of each model, forward on top, backward below. Every orange sum is a backward fan-in, with its arity beside it: 2 at each residual, 3 for q, k and v, 9 or 14 at the input of a mixture of experts, and N for every weight's sum over the N tokens of a batch. Panels: (a) Inkling 2 Mini, (b) DeepSeek-V4-Flash, (c) Qwen3-Next, (d) MiniMax-M2.7.*

MiniMax-M2.7 is the cleanest one: 62 layers, each with two residual sums of two terms, a three-way sum where the normed input fans out to q, k and v, and a nine-way sum at the input of its mixture of experts (the router plus the 8 selected experts out of 256). Qwen3-Next has 14-way sums there instead (router, 10 experts, and the shared expert's projections and gate). DeepSeek-V4-Flash is the interesting one. Its hyper-connections carry the residual stream as four streams, so the familiar two-way residual sum turns into three- and four-way sums, 86 of each per token. And then every weight of every model gets a sum over all the tokens of the batch, which is by far the largest of them.

None of this is a criticism of the categorical picture, which is exactly right about what we compute. It just isn't a statement about the bits, and it isn't trying to be. I find it rather useful to have both views next to each other: the diagram says where the order matters, and the reduction tree says what the order is.

## Same gradient, three valid orders

OK, but how much does the order actually move the numbers? I took a 784-128-10 ReLU network with cross-entropy, binary32 throughout, and the first 256 MNIST training images. Each entry of the first layer's weight gradient is a sum of 256 per-example terms, which is precisely the per-weight fan-in from Figure 5. I summed it in three orders that real implementations use: a left fold over the examples, a balanced pairwise tree, and blocks of 32 followed by a left fold of the eight block sums. Then I compared all three with the correctly rounded exact sum.

![ULP distances of three summation orders](figures/fig6-ulp-histogram.svg)

*Figure 6. ULP distance from the correctly rounded sum for each of the 64,228 gradient entries with a nonzero term: left fold (blue), pairwise (orange), blocks of 32 (teal). The count axis is logarithmic.*

| | Left fold | Pairwise | Blocks of 32 |
|---|---:|---:|---:|
| Equal to the correctly rounded sum | 29,969 | 39,215 | 36,459 |
| Mean ULP distance | 2.17 | 1.40 | 1.47 |
| More than 16 ULP away | 595 | 463 | 460 |
| Largest ULP distance | 9,664 | 5,568 | 4,800 |

Out of 100,352 entries, 36,124 have 256 zero terms and come out zero in every order (mostly pixels that are black in all 256 images). Of the rest, 40,647 differ between at least two orders, and 13,253 take three different values. None of these answers is wrong. They are three valid binary32 evaluations of the same real number, and a lens can't tell them apart.

The long tail is cancellation. The worst entry has only 15 nonzero terms, whose absolute values add up to 43,237 times the size of their sum, so every order loses a lot there. A typical entry looks more like this one, with 138 nonzero terms:

| | Word | ULP |
|---|---|---:|
| Left fold | 0x3C548538 | 4 |
| Pairwise | 0x3C548534 | 0 |
| Blocks of 32 | 0x3C548535 | 1 |
| Correctly rounded | 0x3C548534 | |

One more thing I didn't quite expect: the classical first-order bounds are very loose here. The largest error, measured in units of \(2^{-24}\sum_i |t_i|\), is 5.8 for the left fold, against a worst-case factor of 255. For the pairwise tree it is 3.0 against 8. So the depth of the tree really does show up in practice, just much more mildly than the bound suggests.

Caveat: this is numpy with every add, multiply and divide rounded once to binary32, not TorchLean itself. TorchLean's CPU path also does a left fold over the examples, but no existing command prints this particular gradient, so I haven't checked the left-fold column bit for bit against TorchLean yet.

## What is this good for?

A few places where I think having both views side by side is genuinely useful:

- **One proof for every architecture.** Statements at the level of lenses, such as "the backward pass of a composite is the composite of the backward passes", are proved once and hold for every model built from VJP specs. That's the kind of generality we keep wanting in TorchLean anyway: prove the family once, and let every model be an instance.
- **Memory.** LeanNCD's saving components say what each layer keeps for its backward pass. ReLU keeps its input, and a linear layer keeps nothing for the input gradient. That's exactly the information activation checkpointing and memory planning work with, stated as theorems rather than as comments.
- **Reproducible training.** Every orange sum in Figure 5 is a place where two correct implementations can disagree in the last bits. If we want training to be bitwise reproducible, or a trainer and a sampler to agree bit for bit (as in Thinking Machines' recent [zero train-inference mismatch](https://thinkingmachines.ai/news/zero-train-inference-mismatch/) work), these are precisely the places where the order has to be fixed.
- **Compilers and kernel fusion.** Rewrites that are equal as lenses, like reassociating a sum or fusing two kernels, are valid over the reals. The fan-in map shows which of them change the bits, and those are the ones that need a reduction order and an error bound, which is what TorchLean's reduction trees provide.

## Some thoughts

What I like about this bridge is how little of it there is. TorchLean and LeanNCD built the same structure independently, and in Lean the two agree by definition. That seems like a good sign for both. The interesting part is what neither does alone. The categorical view gives the shape of backpropagation for any architecture, and it does so at a level where one proof covers every model. On our side, TorchLean gives an executable semantics where the order of every sum is explicit and our error bounds depend on it. Put together, the diagram tells us *where* the numerics can differ, and the reduction tree tells us by how much.

What's left:

- weights as parameters, through LeanNCD's `para`, so that the bridge covers training and not just a fixed network,
- relating `mlp` to TorchLean's own `MLP.vjpOp`, which nests the composition the other way and needs a `Context α`,
- a TorchLean command that prints the gradient of Figure 6, to check the left-fold column bit for bit,
- the diagrams of Figure 5 generated from TorchLean's IR rather than drawn from the reference code, so that every model TorchLean imports gets its fan-in map for free :)

If you're working on categorical deep learning and want to see what your favourite architecture's fan-ins look like in binary32, please send it over!

## Reproducing things

The bridge is one file, [`Bridge.lean`](Bridge.lean), in its own Lake project that requires TorchLean and LeanNCD at their main branches:

```bash
cd week-10-leanncd-lenses
lake build
```

LeanNCD's main is still on Lean 4.36 and TorchLean's on 4.37. I checked the bridge against a local copy of LeanNCD moved to Lean 4.37.0 and Mathlib v4.37.0, which needs three small proof changes on their side: in `para/algebra/CutsTie.lean` (lines 227 and 240) `Prod.ext (by simp; rfl) (by simp; rfl)` becomes `Prod.ext (by simp) (by simp)`, and in `para/algebra/TransferMove.lean` (line 1034) the last `rfl` of `chainProduct_cons_η` goes away, since `simp` now closes those goals. No statement changes.

[`results/fig5-fanin.csv`](results/fig5-fanin.csv) lists all 79 fan-ins of Figure 5 with their counts per token and the line of `modeling_*.py` (transformers v5.27.1) each comes from, and [`results/fig5-summary.csv`](results/fig5-summary.csv) sums them per model. [`results/fig6-summary.json`](results/fig6-summary.json) and [`results/fig6-ulp-histogram-binned.csv`](results/fig6-ulp-histogram-binned.csv) hold every number of Figure 6.
