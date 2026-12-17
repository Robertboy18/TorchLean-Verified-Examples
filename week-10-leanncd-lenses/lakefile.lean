import Lake
open Lake DSL

/-!
The bridge of this week between TorchLean and LeanNCD. This Lake project is separate from the
repository's root project: `lake build` here fetches TorchLean's main branch and LeanNCD, and checks
`Bridge.lean` against both. LeanNCD's main is still on Lean 4.36, so until it moves to 4.37 the build
needs the three proof-line changes listed in the README.
-/

package leanncdLenses where
  leanOptions := #[⟨`autoImplicit, false⟩, ⟨`relaxedAutoImplicit, false⟩]

require TorchLean from git "https://github.com/lean-dojo/TorchLean" @ "main"
require leanncd from git "https://github.com/mit-zardini-lab/leanncd" @ "main"

@[default_target]
lean_lib Bridge
