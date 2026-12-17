import Lake
open Lake DSL

/-!
Week 11: how many features a low-precision attention score needs. This Lake project is separate
from the repository's root project and only depends on Mathlib.
-/

package attentionPrecision where
  leanOptions := #[⟨`autoImplicit, false⟩, ⟨`relaxedAutoImplicit, false⟩]

require mathlib from git "https://github.com/leanprover-community/mathlib4" @ "v4.37.0"

@[default_target]
lean_lib ModularWalsh where
  globs := #[.submodules `ModularWalsh]
