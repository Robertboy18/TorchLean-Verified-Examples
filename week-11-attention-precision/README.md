# So, how many features does a low-precision attention score need?

This week is a follow-up to my post on [arithmetic tensor geometry](https://www.robertj1.com/ai4science/arithmetic-tensor-geometry/), the framework behind OpenAI's recent claimed proofs of abc, Beal and eleven other conjectures. At the end of that post I asked a question that's much closer to what I usually work on. If I change the number of bits my arithmetic keeps, can I say *exactly* how many features I need to compute an attention score? The post has the story and the background. This week is the Lean, the numbers, and what I think it all means.

tl;dr: with two bits of precision, two fields of \(n\) bits need exactly \(n+1\) features once we let a product swap query and key fields, against \(2n+1\) without swaps. An 8-bit wraparound accumulator on three 16-bit fields needs exactly 87,825,941 features with ordinary query-times-key products, against \(2^{48} \approx 2.8 \times 10^{14}\) in exact arithmetic, and no model of this kind, swaps included, can get below 26,333. All of that is proved in Lean, with only the three standard axioms. The general formula for how the count grows with precision is a paper proof, not a Lean one: its upper bound uses one theorem from OpenAI's Euclidean geometry paper, its lower bound uses two from arithmetic tensor geometry, and below about a third of a bit per input bit the lower bound needs nothing at all.

## In plain words

Here's the setup. A query and a key are strings of bits. The score is \(+1\) if they share an even number of ones and \(-1\) if odd. A model computes it as a sum of products, each one an integer-valued feature of the query times one of the key, and the number of products is the model's width, which I'll just call its number of features. If the arithmetic is exact and every product is an ordinary query-times-key one, the answer is boring: the score table has orthogonal rows, so we need as many features as there are possible queries.

Now suppose our accumulator only keeps the last \(q\) bits, like an integer register that wraps around. The model only has to get the score right modulo \(2^q\), lots of integer answers become "correct", and the width can drop enormously. How much, and how does it depend on \(q\)? That's the whole question. The answer turns out to be a rather pretty curve, and finding where it bends is exactly the kind of thing arithmetic tensor geometry is good at.

## A bit of context

Here's the trick from the post. Let \(t\) be the number of shared ones. Instead of \((-1)^t\), compute \(1-2t\):

| Shared ones | Score we want | What we compute | Last two bits |
|---:|---:|---:|---:|
| 0 | +1 | 1 | 01 |
| 1 | −1 | −1 | 11 |
| 2 | +1 | −3 | 01 |
| 3 | −1 | −5 | 11 |

With two-bit wraparound, 01 means \(+1\) and 11 means \(-1\), so this works for every query and key. And \(1 - 2t = 1 - 2\sum_b x_b y_b\) is just one constant plus one product per bit. Nice! Why does it work? Because \((-1)^t = (1-2)^t = \sum_j \binom tj (-2)^j\), and every term with \(j \geq q\) is a multiple of \(2^q\). Keeping more bits means keeping more terms of this expansion, and term \(j\) costs \(\binom Nj\) ordinary features on \(N\) bits.

One thing to be careful about: I'm asking the register to hold exactly \(+1\) or \(-1\) in all \(q\) bits. With three bits the trick already breaks, since two shared ones give \(-3\), which isn't \(+1\) modulo 8. If we only wanted to read the sign off the low two bits, the \(1 - 2t\) trick would do in a register of any width (49 features on 48 input bits). So \(q\) is really the number of bits of the answer we insist on getting right, and I'll write \(R_k(n,q)\) for the fewest features that do it with \(k\) fields of \(n\) bits.

Nothing particularly exciting about this construction by itself. The interesting part is the other direction. Is there a cleverer one? Showing that *no* model does better is where all the work is.

## How much does one split cost?

Start with ordinary attention: every product is a feature of the whole query times a feature of the whole key. There's a classical way to see the answer here. The one-bit score table \(\begin{pmatrix}1&1\\1&-1\end{pmatrix}\) becomes \(\operatorname{diag}(1, 2)\) after one row and one column operation with integer inverses. Repeat on every bit, and the score table becomes a diagonal table whose entry at a word \(u\) is \(2^{|u|}\), where \(|u|\) counts its ones. Modulo \(2^q\), only the words with fewer than \(q\) ones survive, and an odd-determinant argument shows we can't do with fewer. So for \(N\) bits in total the exact minimum is

\[
\sum_{j<q} \binom Nj ,
\]

the number of bit strings with fewer than \(q\) ones. In Lean, `walshK` is the score for `k` fields of `n` bits, `s` says which fields a product swaps, and `splitEval` adds up the products:

```lean
theorem fixed_split (s : Fin k → Bool) (q : ℕ) :
    IsLeast {r | ∃ f g : Fin r → (Fin k → Fin n → Bool) → ℤ,
        ∀ x y, splitEval (fun _ => s) f g x y ≡ walshK x y [ZMOD 2 ^ q]}
      (∑ j ∈ range q, (k * n).choose j)
```

`IsLeast` packs both directions: there is a model of that width, and every model is at least that wide. At sizes you might actually meet, three 16-bit fields with an 8-bit accumulator:

```lean
theorem three_fields_int8_one_split (s : Fin 3 → Bool) :
    IsLeast {r | ∃ f g : Fin r → (Fin 3 → Fin 16 → Bool) → ℤ,
        ∀ x y, splitEval (fun _ => s) f g x y ≡ walshK x y [ZMOD 2 ^ 8]} 87825941
```

87,825,941 features, against \(2^{48} = 281{,}474{,}976{,}710{,}656\) for exact arithmetic. Eight bits of wraparound buy a factor of about three million.

## Swapping fields (things get interesting)

Now split the query and key into fields, and let a product swap them: for two fields we allow \(f(x_1, x_2)\,g(y_1, y_2)\) and also \(f(x_1, y_2)\,g(y_1, x_2)\). A single attention head never does this. Does it help?

Rather a lot. Here's an identity I find quite cute, for one bit per field, exactly over the integers:

\[
(-1)^{x_1y_1 + x_2y_2} = (-1)^{x_1y_2}\,(-1)^{x_2y_1} - 2(x_1 - x_2)(y_1 - y_2).
\]

The first term is a single swapped product, and the second is an ordinary one. Do the same for every bit, work modulo 4, and two fields of \(n\) bits need only \(n+1\) features. And that's optimal: freezing the second field at zero turns any model into an ordinary model of one field, which needs \(n+1\). Both directions are in Lean:

```lean
theorem two_fields_mod_four :
    (∀ x y : Fin 2 → Fin n → Bool, splitEval mixS mixF mixG x y ≡ walshK x y [ZMOD 2 ^ 2]) ∧
      Fintype.card (Option (Fin n)) = n + 1 ∧
      (∀ {ι : Type} [Fintype ι] (s : ι → Fin 2 → Bool) (f g : ι → (Fin 2 → Fin n → Bool) → ℤ),
        (∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ 2]) → n + 1 ≤ Fintype.card ι)
```

For two 64-bit fields that's 65 features instead of 129. With three one-bit fields, the same idea gives three features modulo 4: take the two-field model and add \(-2x_3y_3\). Could two do it? No, and there's a cute reason why. Take the two splits of a two-term model. One of them, or its mirror image (which is the same product with its factors swapped), agrees with the other on at least two of the three fields. Freeze the remaining field at zero, and both products now use the same split on two one-bit fields, where we already know the minimum is \(1 + 2 = 3\). So the answer is exactly 3. I also checked it by brute force: a two-term model modulo 4 becomes a linear system over \(\mathbb F_2\) once the low bits of its factors are fixed, and none of the 20,112 systems is solvable (with controls that do find two-term models for two fields, and recover 40 out of 40 planted targets for three). That takes 4.3 seconds.

## Running the numbers

So what happens in between? For two fields of three bits each, I built explicit integer models for every precision, checked them on all 4,096 query-key pairs with exact integer arithmetic, and compared with the lower bound that holds for every model:

| Bits kept \(q\) | One split (exact minimum) | With swaps (our construction) | Lower bound, any model |
|---:|---:|---:|---:|
| 2 | 7 | 7 (and 4 with the trick above) | 4 |
| 3 | 22 | 17 | 7 |
| 4 | 42 | 26 | 8 |
| 5 | 57 | 26 | 8 |
| 6 | 63 | 26 | 8 |
| 7 | 64 | 26 | 8 |
| exact | 64 | 26 | 8 |

![Feature counts for two 3-bit fields](figures/fig2-counts.svg)

*Figure 1. Features needed for the parity score on two 3-bit fields, by the number of bits kept. Every point on the two upper curves, and the star, is an explicit integer model checked on all 4,096 pairs (the swap curve is capped by the 26-feature exact model). The dashed curve is the lower bound proved in Lean.*

The 26 comes from exact arithmetic: multiplying the one-bit identity over the three bit positions and grouping each of the eight summands by its majority split gives an exact model with 26 features, where one split needs exactly 64. An exact model is right modulo every \(2^q\), so it caps the swap column from four bits on. Swaps save a quarter at three bits, about forty percent at four, and more than half from five bits on. These constructions aren't optimal at such tiny sizes, though. At two bits the little identity above beats the general construction, 4 against 7. There's clearly room for cleverer small constructions, and I'd love to pin down a few more exact values.

## The whole curve

What about large \(n\)? Let the precision grow with the size, \(q \approx \gamma n\), and look at the exponent \(\frac1n \log_2(\text{features})\). The proposed answer for \(k\) fields is

\[
\Phi_k(\gamma) = \max_{1 \le m \le k} \sqrt m \, H_2\!\left(\min\{\gamma/m, 1/2\}\right),
\]

where \(H_2\) is the binary entropy. With one common split for every product, the exponent would instead be \(k H_2(\min\{\gamma/k, 1/2\})\).

![The exponent as a function of precision](figures/fig1-exponent.svg)

*Figure 2. The exponent of the number of features against the precision kept. Solid: swaps allowed, for one to four fields. Dashed: three fields with one split only. The dots mark where the best \(m\) changes for three fields.*

Two things jump out. First, the square root. At full precision, \(k\) fields cost \(k\) times as much as one field (in the exponent) when every product uses the same split. With swaps, they cost only \(\sqrt k\) times as much. That square root comes from the same Euclidean geometry that made a shared bit cost half the perimeter of a triangle in the post. Second, the best \(m\) changes exactly \(k - 1\) times as the precision grows. For three fields the best \(m\) goes from 1 to 2 at \(\gamma_1 = 0.33180967\ldots\), from 2 to 3 at \(\gamma_2 = 0.58569376\ldots\), and the curve stops growing at \(\gamma = 3/2\). Below \(\gamma_1\), three fields cost what *one* field costs, to leading order in the exponent (the lower bound is unconditional there, the matching construction needs the crossing). At two bits and two fields it's exact and in Lean: \(n+1\) either way. That's rather surprising to me.

The calculus behind this is surprisingly delicate. We need the maximum of \(\sum_i H_2(x_i)^2\) subject to \(\sum_i x_i \le \gamma\), and \(H_2^2\) is neither convex nor concave. What saves us is that its fourth derivative is positive, which forces all the nonzero coordinates of a maximizer to be equal. Lean has all of it: the maximum, the \(k-1\) switches in the right order, and the plateau at \(\gamma = k/2\).

## Where does arithmetic tensor geometry come in?

After the change of basis from before, the score table breaks into blocks, one for each choice of how many ones each field has. A block is \(2^s\) times a product of identity matrices, which is exactly a product of the shared labels from the post. Wraparound kills the blocks with \(s \ge q\). For the rest, we divide the whole model by \(2^s\). The individual products may stop being integers, but their sum is an integer table that agrees with the shared labels modulo 2. And that's precisely the situation of the modular approximation theorem of arithmetic tensor geometry (Theorem 8.1). Putting the query and key copies of each field at opposite points of space, and pricing each split through two hubs, then gives the lower bound.

That's the step a rank argument can't do on its own. One swapped product can have full rank across the ordinary cut and vice versa, so a rank across any single cut can't tell how many products we really used. The price keeps track of *which* product pays at each cut.

Here's exactly what's proved, and what's assumed:

| Part | Status |
|---|---|
| Change of basis, blocks, dividing the sum (any split model) | Lean |
| Exact count for one split, at every \(n\), \(q\) and \(k\) | Lean |
| Lower bound \(\sum_{j<q}\binom nj\) for every model | Lean |
| \(n+1\) at two bits for two fields | Lean |
| Optimization, the \(k-1\) switches, the plateau | Lean (the digits of \(\gamma_1, \gamma_2\) come from `identities.py`; Lean proves \(m/5 < \gamma_m < (m+1)/4\)) |
| Two one-bit fields: 2 features, exact over \(\mathbb Z\), at every \(q \ge 2\) | Lean |
| One-split lower bound also for real-valued features | Lean |
| \(R_3(1,2) = 3\) | short proof by freezing a field, and a computer check |
| Upper bound along the whole curve | paper proof, modulo the integral shifted crossing (Theorem 4.1 of OpenAI's [Euclidean geometry paper](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf)) |
| Lower bound for \(\gamma \le 0.3318\) | unconditional: the Lean bound plus a standard binomial estimate |
| Lower bound for larger \(\gamma\) | paper proof, modulo Theorems 8.1 and 5.8 of [arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf) |

The imported theorems are where all the depth sits. The crossing is one explicit integer identity, which `scripts/crossing.py` checks exactly at any finite size. Theorems 8.1 and 5.8 rest on about 3,000 lines of OpenAI's preprint (Part III) that the Lean checks so far don't cover, and I couldn't find an independent check of them, so I'd call the high-precision half of the curve proposed rather than proved.

## So what does this buy us?

I think quite a lot, once we're careful about what "model" means here: a sum of products of integer-valued features, where each feature can be any function of its inputs at all. So none of the lower bounds below care how the features are computed. They hold for a lookup table, a small network or anything else.

**Every bit of the answer has an exact price.** With one split, the \(q\)-th bit we insist on costs exactly \(\binom N{q-1}\) more features, and `fixed_split` proves the total at every precision. On 48 input bits (three 16-bit fields) that's

| Bits of the answer | Features, one split |
|---:|---:|
| 2 | 49 |
| 4 | 18,473 |
| 8 | 87,825,941 |
| 16 | about \(1.87 \times 10^{12}\) |
| 32 | 98.5% of \(2^{48}\) |
| exact | \(2^{48} \approx 2.8 \times 10^{14}\) |

So "how many features does attention need for this score?" has no answer until we say how many bits of the answer have to be right. Low precision isn't just a cheaper way of running the same model. It changes what the model has to represent, and here we can see exactly by how much.

**A single head provably loses to products that swap fields.** At two bits on two 64-bit fields, the best model with one split needs exactly 129 features and the best model with swaps needs exactly 65. Both are minima, both in Lean (`two_bits_swaps_halve`). In exact arithmetic, the exponent for three fields drops from \(3n\) to about \(1.73n\) (given the crossing theorem, and only for very large \(n\)), and at small sizes the checked numbers are 64 against 26 for two 3-bit fields, and 64 against 19 for three 2-bit fields. The closest things I know of are cross-encoders and late-interaction retrieval, where features see both sides. What's new here is an exact count of what a limited amount of that buys. One caveat: a mixed product needs part of the query and part of the key at once, so it can't be precomputed per token like an ordinary feature. This is about what can be represented, not a faster kernel.

**Rank arguments quietly assume one split.** The usual way to lower-bound the width of attention is the rank of the score matrix. The parity table on two one-bit fields has rank 4, yet two integer features compute it exactly once one of them is swapped (that's the identity above, `two_fields_one_bit` in Lean). On two 3-bit fields it's rank 64 against 26 features. Any width bound that goes through the rank of one flattening stops being true the moment features can see both sides, and that's exactly the gap the price from arithmetic tensor geometry is built to close.

**Some lower bounds survive every swap, and we can prove them for quantized models.** This is the part I'm most excited about. Here's a statement no amount of experimenting can give us:

```lean
theorem int8_swaps_lower {k : ℕ} (i₀ : Fin k) {ι : Type*} [Fintype ι] (s : ι → Fin k → Bool)
    (f g : ι → (Fin k → Fin 16 → Bool) → ℤ)
    (h : ∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ 8]) :
    26333 ≤ Fintype.card ι
```

Any positive number of 16-bit fields, an 8-bit accumulator, swaps however you like: at least 26,333 features, checked in Lean's kernel. And 26,333 is exactly what a single 16-bit field costs, so the theorem says that extra fields and swaps can never make the problem cheaper than its smallest field. Since every feature can be reduced modulo \(2^8\) without changing the answer, the same bound holds when the features, the products and the accumulator are all 8-bit. The gap from 26,333 up to 87,825,941 is where the open questions are. Benchmarks can tell us that some model works. A theorem like this tells us that no smaller one can. FloatLib already models rounding and overflow for the formats we use, so the natural next step is to state bounds like this for real formats and real scores, inside the same framework that runs the models.

Before anyone gets the wrong idea: the parity score is a deliberately hard score, not what a trained model computes, we ask for the right answer on every input, and real low-precision inference usually rounds or saturates rather than wrapping around. The asymptotic constructions also only pay off at enormous sizes. At any size anyone would run, the small exact identities above say more than the formula.

None of this comes out of nowhere, either. Pengbin Feng's [exposition of arithmetic tensor geometry](https://arxiv.org/abs/2612.21913) (his Theorem 14.3) already runs the same argument for two fields of a lookup table, the exact-arithmetic end of the curve is Sra's, and the single-split counts are a classical Smith form computation. What I couldn't find anywhere is the precision curve for the parity score with swaps, its switches, or the exact small values.

## Some thoughts

What I find really nice here is how little of this is specific to attention. The definition from the post, a price for sharing information that's robust to two kinds of error, was built to rule out counterexamples to abc. Here the exact same theorem, if it holds, rules out a cleverer model at higher precision, with no change at all. Wraparound is the 2-adic error, rounding is the ordinary one, and the theorem doesn't care which problem it's being used for. I think that's what a good definition looks like. It starts doing work in places nobody designed it for.

It also says something about how we should be studying precision in ML. Most of what we know is empirical: train a model in fp8, see whether the loss curve looks fine. That's useful, but it can't tell us what's *impossible*. Arithmetic tensor geometry promises lower bounds that know about the arithmetic. The elementary ones are in Lean today, and the deep ones are on paper, waiting to be checked the same way. (We're obviously quite far from doing this for a real transformer.)

There's a rather long list of things to try next: exact values for more small cases, a Lean statement of the lower bound with Theorem 8.1 as an explicit hypothesis, scores that look like what trained models compute, rounding instead of wraparound, and the same questions for the KV cache. Plenty to keep us busy :)

If anyone knows an earlier statement of the multi-split formula modulo \(2^q\), or more exact small values with swaps, please send them over!

## Reproducing things

Everything is in this directory. The Lean is its own Lake project on Lean 4.37.0, and it only depends on Mathlib. If you don't have Lean yet, install it with elan:

```bash
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh

git clone https://github.com/Robertboy18/TorchLean-Verified-Examples.git
cd TorchLean-Verified-Examples/week-11-attention-precision

lake exe cache get
lake build
```

The library lives in `ModularWalsh/`: the counts and the exact small cases in `Finite.lean` and `SingleSplit.lean`, the change of basis and the blocks in `LowerBound.lean`, the calculus in `Optimization.lean`, the concrete bit widths in `Applications.lean`, and a few elementary steps from the softmax and cache drafts mentioned in the post in `Companions.lean`. Every file ends with `#print axioms` for its main theorems.

The computations are plain Python with NumPy:

```bash
python3 scripts/pipeline.py 2 3 4 best        # build and check a model: 2 fields, 3 bits, q = 4
python3 scripts/r312_check.py 40              # R_3(1,2) = 3, with controls
python3 scripts/exact26.py                    # 26 features in exact arithmetic for two 3-bit fields
python3 scripts/identities.py                 # the swap identities, and the switch points
python3 scripts/figures.py                    # both figures
```

The outputs are in `results/`. The background, the conjectures and the attention discussion are in the [blog post](https://www.robertj1.com/ai4science/arithmetic-tensor-geometry/), and the drafts and sources it cites are linked from there.

## AI disclosure

I wrote this post myself. I used AI to help with some of the writing and to finish the proofs.
