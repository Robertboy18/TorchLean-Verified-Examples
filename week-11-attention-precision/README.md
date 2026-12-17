# So, how small can an attention head get?

Earlier this week I wrote a rather long post about [arithmetic tensor geometry](https://www.robertj1.com/ai4science/arithmetic-tensor-geometry/), the framework behind OpenAI's recent claimed proofs of abc, Beal and eleven other conjectures. Towards the end I got a bit carried away and started asking what the framework says about attention. In particular, if our arithmetic only keeps a few bits, how many features does an attention score actually need? I'd been meaning to try this on a real model, so this week I did, and then proved what I could about it in Lean.

tl;dr: some pretty useful numbers, one thing I got wrong, and a handful of theorems. On Qwen3-8B, every attention head can drop from 128 features to 96 and store its keys in 6 bits, and perplexity moves by less than 1%. That's 3.6x fewer bits per cached key (4.6x if we allow 5%). What I got wrong: I expected fewer bits to make some of the features unnecessary. They don't, the two savings just stack. On a toy score we can see exactly why, and there the counts are theorems in Lean.

## In plain words

An attention head compares a query with a key through a dot product, \(q \cdot k = \sum_i q_i k_i\). Each term of that sum is one feature, and Qwen3-8B uses 128 of them per head. That's also how many numbers we have to cache for every token, so using fewer features, or storing each one in fewer bits, makes long contexts cheaper. Two questions, then. How few features can we get away with? And does storing them in fewer bits change that answer?

## How much of a head do we actually need?

I ran 16 windows of WikiText-2 through Qwen3-8B and kept every query and key it computed (after the rotary embedding). For each head, I then looked for the \(r\) features that best preserve the score \(q \cdot k\) itself on that data, which comes down to a small SVD per head. The keys share their features across each group of query heads, as in grouped-query attention, so this really is what we'd have to cache. Finally, I quantized the features to 8, 6 or 4 bits (queries per token, keys per channel) and measured perplexity on 64 held-out windows of 1,024 tokens. For reference, the unmodified model gets 11.06.

And, well:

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

A quarter of every head is essentially free, int8 and int6 cost nothing, and int4 costs about 5%. Nice! The cheapest point within 1% is 96 features at 6 bits, i.e., 576 bits per cached key instead of 2,048. Cutting only one of the two does worse: half the features at full precision already costs 10%, and 4 bits at full width costs 4.5%.

My first attempt was rather embarrassing, FWIW. I kept the directions in which the keys vary the most, which seemed like the obvious thing to do, and at 64 features the perplexity went up to 33. Oof. The issue is that the queries often point in exactly the directions where the keys vary the least, so we have to look at the score, not at the keys alone.

None of this is new as an empirical observation, and there's a lot of really nice work here. [KIVI](https://arxiv.org/abs/2402.02750) quantizes keys per channel (that's what I used above), [Loki](https://arxiv.org/abs/2406.02542) and [Palu](https://arxiv.org/abs/2407.21118) show that keys and KV caches are low-rank, and [KVQuant](https://arxiv.org/abs/2401.18079) pushes the cache down to very few bits. As far as I know, though, all of it is measured rather than proved. A method shrinks the cache, the benchmarks look fine, and we move on. Nobody can tell us how small a head could possibly get, or whether a cleverer method would do much better. That's exactly the kind of question a theorem can answer.

Here's the part I didn't expect. I figured that with fewer bits, some of the features would become unnecessary, since noisy arithmetic can't make use of fine detail anyway. That's not what happens. Halving the features costs 10% at bf16 and 14% at int4, so the two savings stack rather than cancel. Why would that be? This is where it helps to have a score we can actually solve.

## A score where we can count everything

Remember the toy score from the post? The query and the key are strings of bits, and the score is \(+1\) if they share an even number of ones and \(-1\) if odd. Getting it exactly right with ordinary attention needs as many features as there are possible queries. But what if we only need the last \(q\) bits of the answer to be right, like in an integer register that wraps around? The post had a fun little trick for this, with \(t\) the number of shared ones:

| Shared ones | Score we want | \(1 - 2t\) | Last two bits |
|---:|---:|---:|---:|
| 0 | +1 | 1 | 01 |
| 1 | −1 | −1 | 11 |
| 2 | +1 | −3 | 01 |
| 3 | −1 | −5 | 11 |

With two bits this works for every query and key, and \(1 - 2t\) is just one constant plus one feature per bit. Each extra bit we ask for costs more features, and for ordinary attention we can say exactly how many: on \(N\) input bits it's \(\sum_{j<q}\binom Nj\), the number of bit strings with fewer than \(q\) ones. For three 16-bit fields and an 8-bit register, in Lean:

```lean
theorem three_fields_int8_one_split (s : Fin 3 → Bool) :
    IsLeast {r | ∃ f g : Fin r → (Fin 3 → Fin 16 → Bool) → ℤ,
        ∀ x y, splitEval (fun _ => s) f g x y ≡ walshK x y [ZMOD 2 ^ 8]} 87825941
```

`IsLeast` says both things at once: there's a model with 87,825,941 features, and there's none with fewer. Exact arithmetic would need \(2^{48} \approx 2.8 \times 10^{14}\).

What if a feature is allowed to look at part of the query and part of the key at the same time, say \(f(x_1, y_2)\,g(y_1, x_2)\) for two fields? A single attention head never does this, but it turns out to help quite a bit. Here's an identity I find rather cute, for one bit per field:

\[
(-1)^{x_1y_1 + x_2y_2} = (-1)^{x_1y_2}\,(-1)^{x_2y_1} - 2(x_1 - x_2)(y_1 - y_2).
\]

That's one mixed product plus one ordinary one. Doing this for every bit, two fields of \(n\) bits need exactly \(n+1\) features at two bits, against \(2n+1\) for ordinary attention. Both are minima, and both are in Lean (`two_bits_swaps_halve` checks 65 against 129 for 64-bit fields). Three one-bit fields need exactly three, for a nice reason: any two mixed products agree, up to swapping their factors, on two of the three fields, so freezing the third field leaves two products with the same split, and those can't do it. Some lower bounds even survive every kind of mixing:

```lean
theorem int8_swaps_lower {k : ℕ} (i₀ : Fin k) {ι : Type*} [Fintype ι] (s : ι → Fin k → Bool)
    (f g : ι → (Fin k → Fin 16 → Bool) → ℤ)
    (h : ∀ x y, splitEval s f g x y ≡ walshK x y [ZMOD 2 ^ 8]) :
    26333 ≤ Fintype.card ι
```

Any number of 16-bit fields (at least one!), any mixing we like, and we still need 26,333 features for 8 bits of the answer. The features can be arbitrary integer-valued functions, so this doesn't care how they're computed.

## So why doesn't Qwen3-8B get cheaper?

I think the answer is that these are really two different kinds of precision. In the toy score, \(q\) is how many bits of the *answer* we insist on. Asking for less genuinely makes the problem easier, and the number of features drops along an exact curve. Quantizing Qwen3-8B is something else. We lower the precision of the *arithmetic*, but the model still needs more or less the same answer to predict the next token. So quantization just adds noise, and both noise and missing features cost us accuracy. Read this way, the experiment is really measuring how precise the scores of Qwen3-8B have to be: roughly 6 bits on 96 features. I'd love to know whether that holds for other models.

This seems like a useful distinction for anyone quantizing attention. The question isn't really how many bits the hardware keeps, but how many bits of the score the next layer actually uses. And once we can lower that second number, the toy score shows that the savings in features are real and can be computed exactly.

## Where does arithmetic tensor geometry come in?

For the toy score we can go a bit further and get the whole curve. If we let the precision grow with the size, \(q \approx \gamma n\), the proposed exponent for \(k\) fields with mixing is

\[
\frac1n \log_2(\text{features}) \;\to\; \Phi_k(\gamma) = \max_{1 \le m \le k} \sqrt m \, H_2\!\left(\min\{\gamma/m, 1/2\}\right),
\]

against \(k H_2(\min\{\gamma/k, 1/2\})\) for ordinary attention.

![The exponent as a function of precision](figures/fig2-exponent.svg)

*Figure 2. The exponent of the number of features for the toy score, against the precision of the answer. Solid: mixing allowed, for one to four fields. Dashed: three fields, ordinary attention. The dots mark where the curve switches branch for three fields.*

At full precision, ordinary attention pays \(k\) for \(k\) fields, while mixing pays only \(\sqrt k\). That square root comes from the same Euclidean geometry that made a shared bit cost half the perimeter of a triangle in the post. The lower bound is where the framework really earns its keep. After an integer change of basis, the score table splits into blocks, the wraparound kills some of them, and each block that survives is exactly the situation of the modular approximation theorem. A single rank argument can't do this step, since one mixed product can have full rank across the ordinary cut.

| Part | Status |
|---|---|
| Exact counts for ordinary attention, at every precision | Lean |
| \(n+1\) at two bits with mixing, and the 26,333 bound | Lean |
| The calculus behind \(\Phi_k\): the switches and the plateau | Lean |
| Lower bound below \(\gamma \approx 0.33\) | unconditional |
| Upper bound along the whole curve | paper proof, modulo Theorem 4.1 of OpenAI's [Euclidean geometry paper](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf) |
| Lower bound above \(\gamma \approx 0.33\) | paper proof, modulo Theorems 8.1 and 5.8 of [arithmetic tensor geometry](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf) |

NB: Theorems 8.1 and 5.8 rest on about 3,000 lines of OpenAI's preprint that the Lean checks don't cover yet, so I'd call the high-precision half of the curve proposed rather than proved. Pengbin Feng's [exposition](https://arxiv.org/abs/2612.21913) (Theorem 14.3) already runs the same argument for two fields of a lookup table, and the exact-arithmetic end is Sra's. Very cool work, both.

## Some thoughts

What I find really nice here is how little of this is specific to attention. The price from the post was built to rule out counterexamples to abc. Here the same theorem, if it holds, rules out a cleverer low-precision model, without changing anything. Wraparound is the 2-adic error, rounding is the ordinary one, and the theorem doesn't care which problem we use it for. I think that's what a good definition looks like: it starts doing work in places nobody designed it for.

It also changes how I'd like to study precision in ML. Most of what we know is empirical: quantize a model, see whether perplexity looks fine. That's exactly how I got the Qwen3-8B numbers, and how essentially all of the KV-cache literature works, and it's useful! But it can't tell us what's *impossible*. With the toy score we pinned down the arithmetic, proved exact lower bounds, checked them in Lean's kernel, and saw precisely what mixing query and key buys. (We're obviously quite far from doing this for a real transformer.)

There's still a rather long list of things to try: the same experiment on more models and longer contexts, mixed features in a real head, a score that looks more like what trained models compute, rounding instead of wraparound in the theorems, and a Lean statement with Theorem 8.1 as an explicit hypothesis. Plenty to keep us busy :)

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
CUDA_VISIBLE_DEVICES=0 python3 scripts/qwen3_heads_keypca.py 0 16 128,64 out.json     # the first attempt
```

The toy-score computations are plain Python with NumPy: `scripts/pipeline.py` builds and checks explicit models, `scripts/r312_check.py` checks the three-field case by brute force, `scripts/exact26.py` an exact 26-feature model for two 3-bit fields, `scripts/identities.py` the mixing identities, and `scripts/figures.py` both figures. Outputs are in `results/`.

## AI disclosure

I wrote this post myself. I used AI to help with some of the writing and to finish the proofs.
