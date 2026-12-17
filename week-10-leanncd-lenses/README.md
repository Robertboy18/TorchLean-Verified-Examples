# So, is backprop really just composing lenses?

This week is a bit of a detour. I came across these two tweets about [LeanNCD](https://github.com/mit-zardini-lab/leanncd) and figured it'd be fun to see how much of backprop we'd already written in TorchLean without ever calling it category theory :)

> “My hot take is that mathematics should be the universal abstraction layer for DL models, not PyTorch or smth.”
>
> [Vincent Abbott, December 3](https://x.com/vtabbott_/status/2128465713882972315)

> “Frameworks change every few years, while a mathematical description of a model stays.”
>
> [Gioele Zardini, December 3](https://x.com/GioeleZardini/status/2128467794643599547)

Their paper [Grab, Drop, Glue](https://arxiv.org/abs/2612.04311) formalizes how you can draw a neural network as a circuit and do backprop by composing what category theorists call *lenses*. Very cool work. Also, both libraries are built on Mathlib, so naturally I wanted to import both into the same Lean file and see what happens.

tl;dr: TorchLean's backward specifications are exactly LeanNCD's lenses, and the two libraries compose them the same way, by definition. The more interesting part is where the picture stops telling us what the computer does. When a value is used in several places, its gradients get added, and floating-point addition isn't associative. Real models do this everywhere, and on a small MNIST network the order of addition changes 40,647 of its 100,352 weight gradients.

## A bit of context

We all know the chain rule. Say the first layer doubles a number and the second squares it. Feed in 3 and we get 6, then 36. On the way back, the square sends \(2 \cdot 6 = 12\), and the double turns that into \(2 \cdot 12 = 24\). The one thing worth noticing is that the square needed the 6 it saw on the way forward. The final answer, 36, wouldn't tell us whether its derivative was 12 or −12.

That's why a **lens** here has two maps. The forward map \(f(x)\) computes the output. The backward map \(b_f(x,u)\) takes the original input \(x\) and an incoming gradient \(u\), and returns the gradient to pass back. For our two layers these pairs are

| Layer | Forward | Backward |
|---|---|---|
| Double | \(2x\) | \(2u\) |
| Square | \(x^2\) | \(2xu\) |

<object data="figures/fig1-lens.svg" type="image/svg+xml" style="width:100%;height:auto;aspect-ratio:380/396"><img src="figures/fig1-lens.svg" alt="A VJP specification as a lens"></object>

*Figure 1. For tensors, the incoming gradient is often called a cotangent. The backward map computes a vector–Jacobian product (VJP). Click a box or a wire to see what it is in TorchLean.*

## Where the category theory comes in

OK, so where did we use any category theory? So far we've just done calculus.

Now say I have a thousand layers. I'd like to take the first hundred, draw a box around them, and treat that box as a single layer. I should be able to do the same thing again with the next hundred. Does it matter where I draw the boxes?

A **category** gives us a way to make that question precise. We have objects (here, tensor shapes), arrows between them (layers with a forward and a backward map), and a rule for composing arrows whenever the shapes line up. Each object has an identity arrow that passes everything through unchanged. And composition has to be associative, meaning that grouping three layers as \((fg)h\) or \(f(gh)\) gives the same arrow.

For lenses, the rule for putting \(f\) followed by \(g\) inside one box is

\[
  y = g(f(x)), \qquad
  b_{g \circ f}(x,u) = b_f\bigl(x, b_g(f(x),u)\bigr).
\]

Read the second expression from the inside out. We give \(g\) the value it saw on the way forward, \(f(x)\), together with the gradient \(u\). Then we pass its answer back through \(f\). That's exactly the calculation we did with 6 and 12.

In TorchLean the pair of maps lives in `VJPOp`. Here's the relevant part of [the bridge](https://github.com/Robertboy18/TorchLean-Verified-Examples/blob/master/week-10-leanncd-lenses/Bridge.lean).

```lean
def toLens {σ τ : Shape} (f : VJPOp α σ τ) : obj α σ ⟶ obj α τ :=
  Lens.mk' (C := Type) (TypeCat.ofHom f.forward)
    (TypeCat.ofHom fun p : Tensor α σ × Tensor α τ => f.backward p.1 p.2)

theorem toLens_compose {σ τ υ : Shape} (f : VJPOp α σ τ) (g : VJPOp α τ υ) :
    toLens α (f.compose g) = toLens α f ≫ toLens α g := by
  exact Lens.hom_ext rfl rfl
```

The last line asks Lean to compare the forward maps and then the backward maps. Once Lean unfolds the definitions, the expressions on each side are identical. That's what the two `rfl`s are doing.

A translation between categories that preserves identities and composition is called a **functor**. Here that means I can translate each layer into a lens and then compose them, or compose the whole network in TorchLean and translate once at the end. The bridge proves this for any finite chain of compatible layers.

<object data="figures/fig2-mlp.svg" type="image/svg+xml" style="width:100%;height:auto;aspect-ratio:660/396"><img src="figures/fig2-mlp.svg" alt="A two-layer network as lenses"></object>

*Figure 2. A linear layer, a ReLU and another linear layer. The arrows along the bottom run in reverse order. Click a box or a wire to see what it is.*

There's a small detail I like about the doubling example. We could throw away the input to that layer and still compute its backward pass. The same holds for a linear layer \(y=Wx\) with fixed weights, since the input gradient is \(W^\top u\). LeanNCD lets us specify what we save for the backward pass, and we can prove that saving nothing here gives the same lens as saving the input.

As soon as we want to train \(W\), we need \(x\) again. The weight gradient is \(ux^\top\). For the network in Figure 2, I used LeanNCD's grab-drop construction to give each weight and bias a named slot. Fixing those parameters recovers the original lens (`mlpGB_fixed`), and the backward pass gives the same weight and bias gradients as TorchLean at both layers (`mlpGB_revMap`). I've only checked this parameterized version for linear layers and the two-layer example.

## One input, three gradients

Everything so far is about composing layers one after another, and there the grouping doesn't matter. But backprop has a second operation. When one value feeds several layers, say the input to an attention block going into the query, key and value projections, the three gradients coming back have to be added. The categorical picture takes this addition for granted: the gradients form a commutative monoid, so the order of a sum never matters. Over ℝ that's true. In floating point it isn't, since addition isn't associative:

```lean
#eval ((((0.1 : Float) + 0.2) + 0.3).toBits, ((0.1 : Float) + (0.2 + 0.3)).toBits)
-- (4603579539098121012, 4603579539098121011)
```

<object data="figures/fig3-sum-order.svg" type="image/svg+xml" style="width:100%;height:auto;aspect-ratio:660/250"><img src="figures/fig3-sum-order.svg" alt="Two orders of the same sum"></object>

*Figure 3. Changing the parentheses changes the last bit of the sum. Click a + to see its partial sum and its bits.*

So the diagram tells us *where* a sum happens and how many terms it has, but not in which order the computer adds them. That order is exactly what TorchLean's reduction orders write down, and fixing a different one can give a different lens, bit for bit. How often does this come up in a real model?

I went through the reference implementations of four language models to find out. One way to get several contributions is to reuse a layer. In Inkling 2 Mini, for example, the same set of weights participates in three passes through the middle of the model.

<object data="figures/fig4-inkling2-mini.svg" type="image/svg+xml" style="width:100%;height:auto;aspect-ratio:660/396"><img src="figures/fig4-inkling2-mini.svg" alt="Inkling 2 Mini's looped core"></object>

*Figure 4. Inkling 2 Mini as lenses. Layers 6 to 17 run three times, each pass restarting from the output of layer 5, so the backward pass adds the three passes' cotangents for `x₀`, and the shared weights of the loop collect three gradients each. Click a pass or a sum for its lines of code.*

Another way is to send one activation to several places. In MiniMax-M2.7, I counted nine paths back to the input of the mixture of experts. One comes from the router and eight from the selected experts. In Qwen3-Next I counted fourteen, including the shared expert's projections and gate.

<figure>
<object data="figures/fig5-fanin.svg" type="image/svg+xml" style="width:100%;height:auto;aspect-ratio:740/1558"><img src="figures/fig5-fanin.svg" alt="Fan-ins in one decoder layer of four open models"></object>
<figcaption><em>Figure 5. Each orange ⊕ marks a sum in the backward pass. Hover to trace its inputs, or click it to see its terms and a link to the corresponding line in the model implementation. N is the number of tokens in the batch.</em></figcaption>
</figure>

## How often does the addition order change a gradient?

The sums marked \(N\) in Figure 5 are easy to overlook. Every time we use a dense weight across a batch, we get a contribution to its gradient from each token. We can study the same effect with a much smaller network.

I took the first 256 training images from MNIST and ran them through a 784–128–10 ReLU network with cross-entropy loss. Pick a pixel and a hidden unit. The weight connecting them gets one gradient contribution per image. I kept those 256 numbers fixed and added them in three ways, rounding each addition to binary32. Nothing here is special to binary32, though: with FloatLib we can run the same experiment in any IEEE format, bfloat16 and the 8-bit formats included.

- **Left fold** adds one contribution at a time, in dataset order.
- **Pairwise** adds neighboring pairs, then pairs of pairs, and so on.
- **Blocks of 32** sums each block separately, then adds the eight results from left to right.

Across the \(784 \times 128 = 100{,}352\) weights, **40,647 gradients changed in at least one order**. For 13,253 weights I got three different answers. And 36,124 weights had nothing but zeros to add, often because a pixel was black in every image.

How far apart were the answers? I added the same terms exactly and rounded once at the end to get a reference value. The table measures distance in steps between representable floats (ULPs). A distance of one means we landed on the float right next to the reference.

<figure>
<object data="figures/fig6-ulp-histogram.svg" type="image/svg+xml" style="width:100%;height:auto;aspect-ratio:660/300"><img src="figures/fig6-ulp-histogram.svg" alt="ULP distances of three summation orders"></object>
<figcaption><em>Figure 6. ULP distance from the correctly rounded sum for each of the 64,228 gradient entries with a nonzero term: left fold (dark blue), pairwise (orange), blocks of 32 (light teal, hatched). The count axis is logarithmic. Hover over a bar for its count, and the other two orders fade. Click a bar for an example entry and its bits.</em></figcaption>
</figure>

| | Left fold | Pairwise | Blocks of 32 |
|---|---:|---:|---:|
| Equal to the correctly rounded sum | 29,969 | 39,215 | 36,459 |
| Mean ULP distance | 2.17 | 1.40 | 1.47 |
| More than 16 ULP away | 595 | 463 | 460 |
| Largest ULP distance | 9,664 | 5,568 | 4,800 |

The largest errors came from cancellation. The worst entry has only 15 nonzero terms, whose absolute values add up to 43,237 times the size of their sum, so even a small rounding error can be large relative to the final result. A typical entry looks more like this one, with 138 nonzero terms:

| | Word | ULP |
|---|---|---:|
| Left fold | 0x3C548538 | 4 |
| Pairwise | 0x3C548534 | 0 |
| Blocks of 32 | 0x3C548535 | 1 |
| Correctly rounded | 0x3C548534 | |

I ran this experiment in NumPy with binary32 rounding after each operation. TorchLean's CPU implementation also uses a left fold over examples. I haven't compared its output bit for bit with this run.

## Some thoughts

What I like about this bridge is how little of it there is. TorchLean and LeanNCD built the same structure independently, and in Lean the two agree by definition. That seems like a good sign for both.

I keep coming back to the 6 in the first example. Can I throw it away? Well, the squaring layer needs it, but I could also just double 3 again. Now imagine having to make that decision for every activation in a transformer. I'd love to see how far we can get with activation checkpointing using LeanNCD's saving components.

And then there's the question of reproducibility. Say I fuse two kernels and my gradients change slightly. Did I miss a contribution somewhere or did I just add things in a different order? I'd quite like to be able to click on one of those orange sums in Figure 5, see which terms went into it, and compare the two reduction trees in TorchLean. The diagram tells me *where* to look and the error bounds tell me how much of a difference the order could make.

Anyways, a few things I'd still like to try :)

- Generalize the bit about trainable weights to arbitrary chains of layers.
- Print the gradient in Figure 6 from TorchLean and check the left fold bit for bit against NumPy.
- Run Figure 6 in other precisions with FloatLib, from bfloat16 down to 8-bit floats.
- Generate Figure 5 directly from TorchLean's IR so every model we import gets its fan-in map for free.

This was a fun experiment.
