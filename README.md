# TorchLean Verified Examples

Here's [my vision for verification in AI](https://www.robertj1.com/ai4science/vision/).
Some examples I've been working on :)

**[Read the essays →](https://robertboy18.github.io/TorchLean-Verified-Examples/)**

## The examples

- [Thinking Machines Lab’s batch-invariance problem, formalized](week-01-batch-invariant-inference/).
  Start with three binary32 numbers, then prove when a reduction schedule preserves the
  scores and when a numerical error bound preserves the winning token.
- [Checking a small transformer in Lean](week-02-verifiable-transformer-checkpoint/).
  Train Neel Somani's small transformer with his own code, check the exported decisions for
  all 256 task inputs, and separately recompute them from the checkpoint.
- [Training a GPT-2-style model in Lean](week-03-gpt-training/).
  Train a 124.4M-parameter model for 2.319B scheduled tokens, compare its updates with PyTorch,
  try instruction tuning, and prove results about targets, resuming, and cached generation.
- [Writing tensor programs in Lean](torchlean-tensor-programming/).
  Write custom CPU/GPU functions, attention contractions with `einsum`, and composed models.
  Then there are performance measurements, higher derivatives, and configured-precision training.
- [Kimi K3: the paper and proofs side by side](week-04-kimi-k3-specification/site/).
  Work through the architecture, prove sequence/streaming and packed-graph equalities,
  and pin down a slip at one endpoint of the expert-balancing argument.
- [Nemotron 3 Ultra: replaying a rounded state](week-05-nemotron-specification/site/).
  Prove replay and rollback results, then follow checkpoint-rounding errors. Fewer
  rounded writes can leave a larger actual error, even with a smaller worst-case budget!
- [Estimating model behavior from its structure](week-06-heuristic-estimators/).
  Study shared inputs and attention, then use the existing backward pass to bound the
  expected error from averaging away input randomness. Check finite examples and numerical
  error bounds, motivated by MAISI and ARC's research.
- [Programs that read each other's code](week-07-program-equilibrium/).
  Prisoner's dilemmas between programs that prove things about each other's source. Compute the
  outcomes in provability logic and prove the classic matchups. Then ask Inkling to propose
  policies, train with checked feedback, and test what survives a change of opponents.
  A separate bounded-search prototype runs self-play with an explicit certificate budget.
- [Löb's theorem with a budget](week-08-bounded-lob/).
  Prove Critch's parametric bounded Löb theorem, build a proof checker that has every property
  it needs, and run DUPOC on it: two copies find a 3,007-character proof and cooperate. Also
  mutual defection for DUPOC against DIMCID under explicit proof-system assumptions
  (Open Problem 6), and differently written agents that still cooperate.
  `lake exe play_dupoc 500000` plays the tournament.
- [So, how fast is numerical computation in Lean?](week-09-floatlib-benchmarks/).
  FloatLib on eleven benchmarks that weren't written by us: 281 of LLM2Cert's 291 proof
  obligations go through with a single `by interval`, all 39,994 floating-point conformance tests
  in SMT-LIB's Wintersteiger family are proved, and 4,096-bit floats inside Lean's kernel are
  surprisingly cheap.
- [So, is backprop really just composing lenses?](week-10-leanncd-lenses/).
  TorchLean's backward specifications as LeanNCD's lenses, six theorems by definition, and where
  the order of addition decides the bits: the backward fan-ins of four open LLMs, and one MNIST
  gradient summed in three valid orders.
- [So, how many features does a low-precision attention score need?](week-11-attention-precision/).
  The parity score modulo \(2^q\), when products may swap query and key fields: exactly \(n+1\)
  features at two bits, exactly 87,825,941 for three 16-bit fields with an 8-bit accumulator and
  one split, at least 26,333 with any swaps, all in Lean, and the whole precision curve modulo two
  theorems of arithmetic tensor geometry. `lake build` in the week's directory checks it.

For K3 and Nemotron, the proofs cover the equations and state transformations described in the
essays (not complete released checkpoints). Each development links its theorem statements,
assumptions, source, and reproduction commands.

## Python examples

`requirements.txt` pins PyTorch 2.13.0 and Transformers 5.10.4, and you'll want them in a virtual
environment so they don't replace an existing TorchLean SDK installation.

Before installing the remaining requirements, pick a PyTorch wheel that matches your platform and
NVIDIA driver. For a CUDA 12.6 installation:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

For CPU-only Python use, select `https://download.pytorch.org/whl/cpu` instead. The default
PyPI wheel for this PyTorch release uses CUDA 13 but doesn't upgrade your NVIDIA driver when you
install it. (Lean's CPU build doesn't need Python or PyTorch at all.)

If this Python installation also supplies LibTorch, point `TORCHLEAN_LIBTORCH_HOME` at its
`torch` package directory and rebuild the native adapters. Don't reuse adapters linked against
the previous SDK. You'll find the native build in the
[Week 3 instructions](week-03-gpt-training/#build).

## Build the Lean developments

The examples share one Lake project and follow TorchLean's `main` branch.

On a fresh checkout:

```bash
git clone https://github.com/Robertboy18/TorchLean-Verified-Examples.git
cd TorchLean-Verified-Examples

lake build
```

Week 2's executable replay is a separate command:

```bash
lake exe verify_upstream_forward
```

CPU builds need no CUDA installation. For the examples that run real NVIDIA kernels, pass the
CUDA option through Lake when building and running:

```bash
lake -R -Kcuda=true \
  -KverifiedExamplesBuildDir=.lake/build-cuda \
  -KtorchleanBuildDir=.lake/build-cuda build \
  train_torchlean_gpt \
  generate_torchlean_gpt_cached \
  check_torchlean_gpt_cache \
  benchmark_torchlean_gpt_cache
```

Use the same CUDA build-directory options when you run an executable through `lake exe`. The
project targets Lean 4.37, and since `lake-manifest.json` pins the dependencies, a fresh checkout
builds those revisions without running `lake update`. For Elan, CPU-only builds, CUDA discovery,
and supported platforms, see the
[TorchLean installation guide](https://lean-dojo.github.io/TorchLean/installation/).

## Build the example site

The essays and reports are static pages. Build them with:

```bash
python -m pip install -r site/requirements.txt
python3 site/build.py
```

The pages go to `build/site`. Building needs no Lean compiler and starts no server.

Types, proof states, and command output on the pages were recorded from Lean in
`site/assets/lean.json`, and `site/build.py` stops if the Lean sources changed after that
recording. After editing Lean code, build the developments above and refresh the recordings from
the repository root:

```bash
lake build @TorchLean/TorchLean.Tensor @TorchLean/TorchLean.NN
python3 site/lean.py
python3 site/build.py
```

## License

Original code and documentation are released under the [MIT license](LICENSE).
Third-party code, fonts, papers, and other assets retain their own licenses and notices.
