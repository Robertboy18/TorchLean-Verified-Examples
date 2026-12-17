# So, how small can an attention head get?

This week is a follow-up to my post on [arithmetic tensor geometry](https://www.robertj1.com/ai4science/arithmetic-tensor-geometry/), the framework behind OpenAI's recent claimed proofs of abc, Beal and eleven other conjectures. At the end of that post I asked a question that's much closer to what I usually work on: if the arithmetic only keeps a few bits, how many features does an attention score really need? So this week I tried it on a real model, and then proved what I could about it in Lean.

tl;dr: on Qwen3-8B, every attention head can drop from 128 features to 96 and keep its keys at 6 bits while perplexity moves by less than 1%. That's 3.6 times fewer bits per cached key. Within 5% it's 4.6 times. The surprise is that precision and width don't trade against each other the way I expected: their costs add up. On a toy score we can say exactly why, and there the counts are theorems: exactly \(n+1\) features at two bits once products may mix query and key, against \(2n+1\) for ordinary attention, and at least 26,333 for an 8-bit accumulator on 16-bit fields, whatever the model does.

## In plain words

An attention head scores a query against a key with a dot product, \(q \cdot k = \sum_i q_i k_i\), and each term of the sum is one feature. Qwen3-8B uses 128 features per head. That's the number of numbers we have to cache for every token, so making it smaller, or storing each number in fewer bits, makes long contexts cheaper. Two questions, then. How few features can we get away with? And does storing them in fewer bits change the answer?

## Shrinking the heads of Qwen3-8B

Here's what I did. I ran 16 windows of WikiText-2 through the model and recorded every query and key, after the rotary embedding. For each head I then picked the best \(r\) features, i.e., the rank-\(r\) change of coordinates that keeps \(q \cdot k\) itself as accurate as possible on that data (a small SVD per head). The keys share their features across each group of query heads, exactly as in grouped-query attention, so this really is what the cache would store. Then I quantized the features, queries per token and keys per channel, to 8, 6 or 4 bits, and measured perplexity on 64 held-out windows of 1,024 tokens. The unmodified model gets 11.06.

| Features per head | bf16 | int8 | int6 | int4 |
|---:|---:|---:|---:|---:|
| 128 (all) | 11.06 | 11.06 | 11.08 | 11.56 |
| 112 | 11.06 | 11.05 | 11.08 | 11.53 |
| 96 | 11.08 | 11.09 | 11.10 | 11.64 |
| 80 | 11.29 | 11.29 | 11.32 | 12.05 |
| 64 | 12.15 | 12.15 | 12.21 | 13.23 |
| 32 | 27.3 | 27.3 | 27.2 | 32.0 |

![Perplexity of Qwen3-8B against features per head](figures/fig1-qwen3.svg)

*Figure 1. Perplexity of Qwen3-8B on WikiText-2 as every attention head keeps fewer features, at four precisions. The shaded band is within 1% of the unmodified model.*

So a quarter of each head is essentially free, int8 and int6 are free, and int4 costs about 5%. Nice! The cheapest point within 1% is 96 features at 6 bits: 576 bits per cached key instead of 2,048. Cutting only one of the two does worse. Half the features at full precision already costs 10%, and 4 bits at full width costs 4.5%.

How we pick the features matters a lot, by the way. My first attempt kept the directions in which the keys vary most, which is the obvious thing to try. At 64 features that gave a perplexity of 33. The queries often live exactly in the directions where the keys vary least, so we have to look at the score, not at the keys alone.

Here's what surprised me, though. I expected lower precision to make some of the features unnecessary, since noisier arithmetic can't use fine detail anyway. It doesn't. Halving the features costs 10% at bf16 and 14% at int4, so the two kinds of saving stack rather than cancel. Why? To see what's going on, it helps to look at a score where we can compute everything exactly.

## A score we can solve exactly

Take the toy score from the post. The query and the key are strings of bits, and the score is \(+1\) if they share an even number of ones and \(-1\) if odd. Ordinary attention needs as many features as there are possible queries to compute it exactly. Now suppose we only ask for the last \(q\) bits of the answer to be right, like an integer register that wraps around. Here's the trick from the post, with \(t\) the number of shared ones:

| Shared ones | Score we want | \(1 - 2t\) | Last two bits |
|---:|---:|---:|---:|
| 0 | +1 | 1 | 01 |
| 1 | −1 | −1 | 11 |
| 2 | +1 | −3 | 01 |
| 3 | −1 | −5 | 11 |

Two bits of the answer, and \(1 - 2t\) is one constant plus one feature per bit. Each extra bit we insist on costs more features, and for ordinary attention we can say exactly how many: on \(N\) input bits it's \(\sum_{j<q}\binom Nj\), the number of bit strings with fewer than \(q\) ones. In Lean, for three 16-bit fields and an 8-bit register:

```lean
theorem three_fields_int8_one_split (s : Fin 3 → Bool) :
    IsLeast {r | ∃ f g : Fin r → (Fin 3 → Fin 16 → Bool) → ℤ,
        ∀ x y, splitEval (fun _ => s) f g x y ≡ walshK x y [ZMOD 2 ^ 8]} 87825941
```

`IsLeast` says both things at once: there's a model with 87,825,941 features, and none with fewer. Exact arithmetic needs \(2^{48} \approx 2.8 \times 10^{14}\).

What happens if a feature may take part of the query and part of the key, say \(f(x_1, y_2)\,g(y_1, x_2)\) for two fields? A single attention head never does this. Here's an identity I find quite cute, for one bit per field:

\[
(-1)^{x_1y_1 + x_2y_2} = (-1)^{x_1y_2}\,(-1)^{x_2y_1} - 2(x_1 - x_2)(y_1 - y_2).
\]

One mixed product and one ordinary one. Do it for every bit, and two fields of \(n\) bits need exactly \(n+1\) features at two bits, against \(2n+1\) for ordinary attention. Both numbers are minima, both in Lean (`two_bits_swaps_halve` checks 65 against 129 for 64-bit fields). Three one-bit fields need exactly three features. There's a short reason: any two mixed products agree, up to swapping their factors, on two of the three fields, so freezing the third field leaves two products with the same split, which can't do it. And some lower bounds survive every kind of mixing:

```lean
theorem int8_swaps_lower {k : ℕ} (i₀ : Fin k) {ι : Type*} [Fintype ι] (s : ι → Fin k → Bool)
    (f g : ι → (Fin k → Fin 16 → Bool) → ℤ)
    (h : ∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ 8]) :
    26333 ≤ Fintype.card ι
```

Any positive number of 16-bit fields, any mixing at all: at least 26,333 features for 8 bits of the answer. Features here are arbitrary integer-valued functions, so this holds however they're computed.

## Two kinds of precision

So why does the toy score get cheaper with fewer bits, and Qwen3-8B doesn't? Because they're about different precisions. In the toy score, \(q\) is how many bits of the *answer* we insist on. Asking for less makes the problem genuinely easier, and the number of features drops along an exact curve. In Qwen3-8B, quantization lowers the precision of the *arithmetic*, while the model still needs essentially the same answer to predict the next token. That just adds noise, and noise and missing features both cost accuracy. Read this way, the real experiment tells us how precise the scores of Qwen3-8B actually have to be: about 6 bits on 96 features, and nothing we tried gets far below that without paying for it.

I think that's a useful distinction for anyone quantizing attention. The question isn't "how many bits does the hardware keep", it's "how many bits of the score does the next layer actually use". The toy score shows that once we can lower the second number, the savings in features are real and can be computed exactly.

## Where arithmetic tensor geometry comes in

For the toy score we also have the whole curve. Let the precision grow with the size, \(q \approx \gamma n\). The proposed exponent for \(k\) fields with mixing is

\[
\frac1n \log_2(\text{features}) \;\to\; \Phi_k(\gamma) = \max_{1 \le m \le k} \sqrt m \, H_2\!\left(\min\{\gamma/m, 1/2\}\right),
\]

against \(k H_2(\min\{\gamma/k, 1/2\})\) for ordinary attention.

![The exponent as a function of precision](figures/fig2-exponent.svg)

*Figure 2. The exponent of the number of features for the toy score, against the precision of the answer. Solid: mixing allowed, for one to four fields. Dashed: three fields, ordinary attention. The dots mark where the curve switches branch for three fields.*

At full precision, ordinary attention pays \(k\) for \(k\) fields and mixing pays only \(\sqrt k\), a square root that comes from the same Euclidean geometry that made a shared bit cost half the perimeter of a triangle in the post. The lower bound is where the framework earns its keep. After an integer change of basis, the score table splits into blocks, wraparound kills some of them, and each survivor is exactly the situation of the modular approximation theorem of arithmetic tensor geometry. A single rank argument can't do this step, since one mixed product can have full rank across the ordinary cut.

| Part | Status |
|---|---|
| Exact counts for ordinary attention, at every precision | Lean |
| \(n+1\) at two bits with mixing, and the 26,333 bound | Lean |
| The calculus behind \(\Phi_k\): the switches and the plateau | Lean |
| Lower bound below \(\gamma \approx 0.33\) | unconditional |
| Upper bound along the whole curve | paper proof, modulo Theorem 4.1 of OpenAI's [Euclidean geometry paper](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf) |
| Lower bound above \(\gamma \approx 0.33\) | paper proof, modulo Theorems 8.1 and 5.8 of [arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf) |

Theorems 8.1 and 5.8 rest on about 3,000 lines of OpenAI's preprint that the Lean checks so far don't cover, so I'd call the high-precision half of the curve proposed rather than proved. Pengbin Feng's [exposition](https://arxiv.org/abs/2612.21913) (Theorem 14.3) already runs the same argument for two fields of a lookup table, and the exact-arithmetic end is Sra's.

## Some thoughts

What I find really nice is how little of this is specific to attention. The price from the post was built to rule out counterexamples to abc. Here the same theorem, if it holds, rules out a cleverer low-precision model, with no change at all. Wraparound is the 2-adic error, rounding is the ordinary one, and the theorem doesn't care which problem it's used for. I think that's what a good definition looks like: it starts doing work in places nobody designed it for.

It also changes how I'd like to study precision in ML. Most of what we know is empirical: quantize a model, see whether perplexity looks fine. That's how we got the Qwen3-8B numbers, and they're useful. But they can't tell us what's *impossible*. The toy score shows that once we pin down the arithmetic, we can prove exact lower bounds, check them in Lean's kernel, and see precisely what mixing query and key buys. (We're obviously quite far from doing this for a real transformer.)

There's a rather long list of things to try next: the same experiment on more models and longer contexts, mixed features in a real head, a score that looks more like what trained models compute, rounding instead of wraparound in the theorems, and a Lean statement with Theorem 8.1 as an explicit hypothesis. Plenty to keep us busy :)

If anyone has a model or a score that would be particularly painful for this, please send it over!

## Reproducing things

The Lean is its own Lake project on Lean 4.37.0, and it only depends on Mathlib. If you don't have Lean yet, install it with elan:

```bash
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh

git clone https://github.com/Robertboy18/TorchLean-Verified-Examples.git
cd TorchLean-Verified-Examples/week-11-attention-precision

lake exe cache get
lake build
```

`ModularWalsh/` has the counts and small cases (`Finite.lean`, `SingleSplit.lean`), the change of basis (`LowerBound.lean`), the calculus (`Optimization.lean`), the concrete bit widths (`Applications.lean`), and a few elementary steps from the softmax and cache drafts mentioned in the post (`Companions.lean`). Every file ends with `#print axioms`.

The Qwen3-8B runs take about two minutes per precision on one A100 (PyTorch 2.13, Transformers 4.57):

```bash
SHARE=1 CUDA_VISIBLE_DEVICES=0 python3 scripts/qwen3_heads.py 0 6 128,112,96,80,64,48,32 results/qwen3-b6.json
CUDA_VISIBLE_DEVICES=0 python3 scripts/qwen3_heads_keypca.py 0 16 128,64 out.json     # the naive variant
```

The toy-score computations are plain Python with NumPy: `scripts/pipeline.py` builds and checks explicit models, `scripts/r312_check.py` checks the three-field case by brute force, `scripts/exact26.py` an exact 26-feature model for two 3-bit fields, `scripts/identities.py` the mixing identities, and `scripts/figures.py` both figures. Outputs are in `results/`.

## AI disclosure

I wrote this post myself. I used AI to help with some of the writing and to finish the proofs.
