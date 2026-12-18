# asdex

## Version `v1.0.0`
First major release, accompanying the asdex paper in the Journal of Open Source Software (JOSS).

* ![Enhancement][badge-enhancement] Stop reporting `io_callback` as a fallback, matching `pure_callback` ([#236])
* ![Documentation][badge-docs] Explain that mutable references are unsupported by design ([#236])
* ![Documentation][badge-docs] Point to manually provided sparsity patterns from the mutable reference error and from `DensePatternWarning` ([#242])
* ![Documentation][badge-docs] Clarify supported input and output shapes and the memory cost of `chunk_size` ([#242])

## Version `v0.6.2`
* ![Feature][badge-feature] Fall back to a conservative pattern, where every output depends on every input, for primitives without a handler, instead of raising `NotImplementedError`.
  Primitives on mutable refs (`jax.new_ref`) still raise, since writes flow into their inputs ([#230])
* ![Feature][badge-feature] Report fallbacks: `SparsityPattern.print_fallbacks` lists the unknown primitives that fell back, and each is logged once per detection run at `INFO` level on the `asdex.detection` logger ([#230])
* ![Feature][badge-feature] Add `DensePatternWarning`, emitted when sparsity detection returns a fully dense pattern.
  It names the unknown primitives whose fallback may have cost sparsity ([#230])
* ![Enhancement][badge-enhancement] Values of integer, boolean, and PRNG key dtype have zero derivative in sparsity detection, as in JAX, whichever primitive produced them, e.g. `x.astype(int)`, `jnp.argsort(x)`, the pivots of `lu`, or the integer outputs of primitives without a handler.
  Integer inputs differentiated with `allow_int=True` no longer get dependencies either, matching the zero Jacobian that `jax.jacobian` and asdex compute for them.
  Integer indices computed from inputs therefore no longer add dependencies to `gather`, `scatter`, and `dynamic_slice`, and an unknown primitive is only blamed by `DensePatternWarning` if one of its floating-point outputs received dependencies ([#235])
* ![Enhancement][badge-enhancement] Detect sparser patterns for Equinox's `nonbatchable`, `nontraceable`, `nondifferentiable_backward`, `unvmap_any`, `unvmap_all`, and `unvmap_max`, and for `jax.lax.mulhi` and `jax.lax.rng_bit_generator`, which used to get dense patterns ([#234])
* ![Enhancement][badge-enhancement] Stop reporting `jax.debug.print`, `jax.debug.callback`, `jax.random.clone`, and the `eq_to` comparator of `jnp.searchsorted` on complex inputs as fallbacks in `print_fallbacks` and `DensePatternWarning` ([#234])
* ![Enhancement][badge-enhancement] Report linear algebra primitives without a precise handler, such as `lu`, `cholesky` and `svd`, as fallbacks in `print_fallbacks` and `DensePatternWarning` ([#232])
* ![Bugfix][badge-bugfix] Raise a `TypeError` for integer outputs in reverse mode even when the sparsity pattern is empty, as `jax.jacrev` does, instead of returning a zero Jacobian ([#235])
* ![Documentation][badge-docs] Explain that dynamic `gather` and `scatter` indices are a source of conservatism, not a fallback ([#232])

## Version `v0.6.1`
* ![Feature][badge-feature] Add `jacfwd` and `jacrev`, the sparse counterparts of `jax.jacfwd` and `jax.jacrev`.
  `jacobian` forwards to them when `mode` is `"fwd"` or `"rev"` ([#225])
* ![Feature][badge-feature] Support `jnp.linalg.eig`, `jnp.linalg.eigvals`, `jax.scipy.linalg.schur`, and the remaining `jax.lax.linalg` primitives (`hessenberg`, `tridiagonal`, `tridiagonal_solve`, `cholesky_update`, `symmetric_product`, `householder_product`, `ormqr`) with conservative patterns, and `lu_pivots_to_permutation` with an empty pattern, since its integer output has zero derivative ([#220])
* ![Feature][badge-feature] Support `jax.lax.cumlogsumexp` and `x.at[idx].subtract(y)`, which emits the `scatter-sub` primitive ([#213])
* ![Feature][badge-feature] Support Hessians of functions containing `jax.lax.cond`, whose derivatives can emit the `empty2` primitive for the residuals of the branches ([#215])
* ![Feature][badge-feature] Support `jax.lax.optimization_barrier` and `jax.device_put` ([#218])
* ![Feature][badge-feature] Support `jax.ad_checkpoint.checkpoint_name`, which previously raised an error for its `name` primitive ([#218])
* ![Maintenance][badge-maintenance] Support `jax.checkpoint`, `jax.custom_remat`, and `checkpoint_name` under JAX's opt-in `jax_remat3` implementation, which emits `call_hi_primitive` ([#218])
* ![Maintenance][badge-maintenance] Support the `triangular_solve` primitive with a conservative pattern, which the Hessian of `jnp.linalg.det` on 2x2 and 3x3 matrices emits since JAX 0.11.1 ([#218])
* ![Maintenance][badge-maintenance] Support the `empty` primitive, which `jnp.empty` and `jnp.empty_like` emit since JAX 0.11.
  Its values are uninitialized, so they are not treated as zeros ([#218])
* ![Maintenance][badge-maintenance] Support the `log2` primitive, which `jnp.log2` emits since JAX 0.11.2 ([#218])
* ![Maintenance][badge-maintenance] Require `jax<0.12` while JAX 0.12 support is worked on ([#216])
* ![Documentation][badge-docs] Document the shape conventions for multi-dimensional inputs and outputs, and how sparsity detection treats non-differentiated arguments and captured constants ([#226])
* ![Documentation][badge-docs] Rework the explanation pages: describe ASD in four steps, add references, and show the jaxpr of the sparsity detection example ([#226])

## Version `v0.6.0`
* ![BREAKING][badge-breaking] Remove star-coloring postprocessing: the `postprocess` keyword is gone from `color_symmetric`, `jacobian_coloring`, `hessian_coloring`, `jacobian_coloring_from_sparsity`, and `hessian_coloring_from_sparsity` ([#186])
* ![BREAKING][badge-breaking] Remove the undocumented `forced_colors` keyword from `color_symmetric` ([#188])
* ![Feature][badge-feature] Support the `one_minus_square` primitive that JAX 0.11.2 emits in the derivatives of `tanh`, `arcsin`, `arccos`, and `arctanh` ([#192])
* ![Enhancement][badge-enhancement] Speed up sparsity detection of `dot_general` by factoring the contraction into row and column unions, and of pass-through primitives by sharing index sets instead of copying them ([#198])
* ![Enhancement][badge-enhancement] Speed up sparsity detection: vectorize `conv_general_dilated` and stop propagating through a `scan` once its carry stops changing ([#202])
* ![Enhancement][badge-enhancement] Only copy closure constants such as network weights to the host during sparsity detection when their values are needed ([#203])
* ![Enhancement][badge-enhancement] Track constant values across nested jaxprs (`jit`, `cond`, `while`, `scan`) and through `sign`, `floor`, `ceil`, `round`, and `not`, and forward value bounds into `cond`, `while`, and `scan` bodies, so index arithmetic such as `jnp.floor_divide` stays static and yields sparser patterns ([#197])
* ![Enhancement][badge-enhancement] Speed up sparsity detection of `cumsum` and `pad`, and trace the function only once in `jacobian_sparsity` ([#200])
* ![Enhancement][badge-enhancement] Propagate value bounds through `max`, `min`, and `clamp`, so clipping a data-dependent index into range (e.g. `jnp.clip(idx, 0, n)`) keeps it bounded.
  Previously `jnp.clip` erased the bounds and downstream `gather`, `scatter`, and `dynamic_slice` fell back to a dense pattern ([#205])
* ![Bugfix][badge-bugfix] Raise an error instead of guessing a default when sparsity detection reads a variable whose dependencies were never recorded, since the guess could have the wrong size ([#196])
* ![Bugfix][badge-bugfix] Fix sparsity patterns that missed nonzeros for `while` loops whose condition and body both capture constants, integer `div` and `rem` of constants, and `scatter` with `mode='clip'` ([#196])
* ![Bugfix][badge-bugfix] Treat every update as a possible writer when replace-mode `scatter` has duplicate indices, since XLA does not define which one wins ([#196])
* ![Bugfix][badge-bugfix] Return a conservative pattern instead of raising for input-dependent indices in `scatter`, `dynamic_slice`, and `dynamic_update_slice` and for input-dependent `conv` kernels ([#197])
* ![Bugfix][badge-bugfix] Fix sparsity patterns that missed nonzeros when a `jit`-wrapped helper is called more than once, for example `jnp.clip` on both a constant and a data-dependent index ([#205])
* ![Bugfix][badge-bugfix] Fix sparsity patterns that missed nonzeros for `scatter` with windows that are partly out of bounds and for `bitcast_convert_type` and `reduce_precision` of constants ([#207])
* ![Bugfix][badge-bugfix] Fix sparsity patterns that missed nonzeros for `dynamic_slice` and `dynamic_update_slice` with out-of-bounds constant starts, for integer `div` of constants above 2**53, and when a bounded integer index is converted to `bool` ([#206])
* ![Bugfix][badge-bugfix] Support zero-length `scan`s over `xs` ([#206])
* ![Bugfix][badge-bugfix] Fix sparsity patterns that missed nonzeros when a bounded integer index overflows its dtype ([#205])
* ![Bugfix][badge-bugfix] Return the correct number of rows for `bitcast_convert_type` between dtypes of different widths, and raise an error instead of returning a misshapen pattern if a primitive handler ever gets this wrong ([#207])
* ![Documentation][badge-docs] Cite the [arXiv preprint](https://arxiv.org/abs/2610.12336) in the README, docs landing page, and `CITATION.cff` ([#212])
* ![Documentation][badge-docs] Correct and clarify the explanation of the coloring algorithms and highlight their references ([#190])
* ![Maintenance][badge-maintenance] Cross-validate the greedy colorings and their validators against [SparseMatrixColorings.jl](https://github.com/JuliaDiff/SparseMatrixColorings.jl), the Julia package they were ported from.
  The new `tests/smc/` suite calls Julia through `juliacall` and runs in its own CI job, so the core test suite never loads Julia ([#187])

## Version `v0.5.2`
* ![Maintenance][badge-maintenance] Update `scan` sparsity propagation for JAX 0.11's new jaxpr representation, which replaces the `num_consts`/`num_carry` parameters with `ft_in`/`ft_out`.
  Following upstream, asdex now requires `jax>=0.11.0` and Python `>=3.12` ([#180])

## Version `v0.5.1`
* ![Feature][badge-feature] Register `ColoredPattern`, `SparsityPattern`, and `StarSet` as JAX pytrees, so they can be passed into `jax.jit`-compiled functions without triggering recompilation ([#176])
* ![Feature][badge-feature] Export `ColoringMode` and annotate the public type aliases with `TypeAlias`, so `ColoredPattern.mode` can be named in downstream code ([#168])
* ![Enhancement][badge-enhancement] Ship a PEP 561 `py.typed` marker so downstream type checkers use asdex's inline annotations instead of treating the package as untyped ([#168])
* ![Documentation][badge-docs] Update the README and docs landing page with a related-work section ([#169])
* ![Documentation][badge-docs] Render shared docstring fragments in the static API reference ([#161])
* ![Documentation][badge-docs] Add a contributing guide and AI policy ([#160])

## Version `v0.5.0`
This is not a breaking release for most users and has been tagged conservatively only for those importing from internal file paths.

* ![Feature][badge-feature] Add compressed-differentiation API (`compressed_jacobian`, `compressed_hessian`, their `value_and_*` and `*_from_coloring` variants) returning the raw compressed matrix `B` ([#155])
* ![Feature][badge-feature] Add `decompress` and `decompress_data` to turn a compressed matrix back into a sparse matrix or its raw values respectively ([#155])
* ![Bugfix][badge-bugfix] Compute the primal value for free in reverse-over-forward Hessians, so `value_and_hessian(mode="rev_over_fwd")` no longer costs an extra function evaluation ([#155])
* ![Bugfix][badge-bugfix] Correct sparse verification for non-leading tuple `argnums` ([#158])
* ![Documentation][badge-docs] Update README and how-to guides with new `v0.3` and `v0.4` features ([#154])
* ![Maintenance][badge-maintenance] Make internal modules private.
  The top-level `asdex` namespace re-exports every public symbol unchanged, so this only affects code importing from internal file paths ([#158]).

```python
coloring = asdex.jacobian_coloring(f, x)
B = asdex.compressed_jacobian_from_coloring(f, coloring)(x)  # compressed matrix
J = asdex.decompress(B, coloring)                            # back to a sparse matrix
data = asdex.decompress_data(B, coloring)                    # raw values
```

## Version `v0.4.0`
* ![BREAKING][badge-breaking] `StarSet` now stores edge keys as arrays; `reconstruct_edge_index` is renamed to `reconstruct_edge_arrays` and `edge_index` becomes a lookup method ([#143])
* ![Feature][badge-feature] Add `numpy_dense`, `scipy_coo`, `scipy_csr`, and `scipy_csc` output formats, with scipy as an optional dependency ([#142])
* ![Feature][badge-feature] Add handler for the `remat2` primitive (`jax.checkpoint` / `jax.remat`) ([#141])
* ![Enhancement][badge-enhancement] Reduce per-call decompression overhead and speed up symmetric coloring ([#143])
* ![Enhancement][badge-enhancement] JIT-compile the numpy and scipy output formats internally, since they cannot be wrapped in `jax.jit` by the caller ([#143])
* ![Bugfix][badge-bugfix] Raise clear `TypeError`s for integer and `allow_int` Hessian inputs and for mixed input dtypes in forward and Hessian modes ([#143])

## Version `v0.3.3`
* ![Feature][badge-feature] Add handlers for bitwise, random, cumulative, and linalg primitives ([#140])

## Version `v0.3.2`
* ![Feature][badge-feature] Add `chunk_size` parameter for bounded memory usage in Jacobian and Hessian computation ([#139])

Example:
```python
# Limit parallelism to 128 colors at a time (reduces peak memory)
J = asdex.jacobian(f, x, chunk_size=128)(x)
```

## Version `v0.3.1`
* ![Feature][badge-feature] Add precise handlers for `stack` and `unstack` primitives ([#137])
* ![Feature][badge-feature] Add handlers for scalar special functions (`erfc`, `erf_inv`, `digamma`, `lgamma`, `bessel_i0e`, `bessel_i1e`, `polygamma`) ([#127])
* ![Bugfix][badge-bugfix] Support keyword arguments at detection and call time ([#134])
* ![Bugfix][badge-bugfix] Reject `allow_int=True` in forward mode ([#133])
* ![Bugfix][badge-bugfix] Handle data-dependent indices in `gather` ([#132])
* ![Bugfix][badge-bugfix] Handle empty `axis=()` as identity in `reduce` ([#130])
* ![Bugfix][badge-bugfix] Handle `clamp` primitive with non-zero derivative ([#129])
* ![Maintenance][badge-maintenance] Add parametrized tests for elementwise handlers ([#128])
* ![Documentation][badge-docs] Add Zenodo citation request and funding acknowledgment ([#135])

## Version `v0.3.0`
* ![BREAKING][badge-breaking] API now requires sample inputs instead of `input_shape` parameter ([#105])
* ![Feature][badge-feature] Support pytree / multi-positional-input functions via `argnums` ([#105])
* ![Feature][badge-feature] Add `has_aux`, `holomorphic`, `allow_int` kwargs matching JAX semantics ([#105])
* ![Feature][badge-feature] Support PyTree outputs in Jacobian/Hessian computation ([#105])
* ![Enhancement][badge-enhancement] Support scalar inputs (0-dimensional arrays) ([#105])

```python
# Before (v0.2)
J = asdex.jacobian(f, input_shape=x.shape)(x)

# After (v0.3) — sample inputs like jax.jacobian
J = asdex.jacobian(f, x)(x)
J = asdex.jacobian(f, x, y, argnums=(0, 1))(x, y)
```

## Version `v0.2.0`
* ![BREAKING][badge-breaking] `color_symmetric` now returns `(colors, num_colors, star_set)` instead of `(colors, num_colors)` ([#104])
* ![Feature][badge-feature] Promote `check_coloring_rows`, `check_coloring_cols`, `check_coloring_symmetric` to public API in `verify.py` ([#104])
* ![Feature][badge-feature] Add `postprocess=True` kwarg to `color_symmetric`, demoting unused hub colors to reduce HVP count ([#104])
* ![Enhancement][badge-enhancement] `ColoredPattern` gains optional `star_set` field for O(1) hub lookup during Hessian decompression ([#104])
* ![Enhancement][badge-enhancement] 7–9× coloring speedup via numba JIT (`@njit(cache=True)`) ([#104])
* ![Bugfix][badge-bugfix] Fix star constraint for internal vertices in `color_symmetric` ([#102])
* ![Maintenance][badge-maintenance] Move coloring validators from tests to library and tidy test helpers ([#103])

## Version `v0.1.8`
* ![Feature][badge-feature] Add `output_format` kwarg for optional dense decompression ([#100])
* ![Enhancement][badge-enhancement] Smaller decompression jaxpr by using `lax.gather` ([#99])
* ![Documentation][badge-docs] Use `jax.jit` in all examples ([#101])

## Version `v0.1.7`
* ![Feature][badge-feature] Add `spy` matplotlib visualization ([#97])
* ![Documentation][badge-docs] Add coloring algorithm references and subsections to API docs ([#94])
* ![Documentation][badge-docs] Fix incorrect API references in amortization section ([#96])
* ![Maintenance][badge-maintenance] Upgrade `ty` and pin linter versions ([#95])

## Version `v0.1.6`
* ![Feature][badge-feature] Export `color_rows`, `color_cols`, and `color_symmetric` in public API ([669b5c])
* ![Feature][badge-feature] Validate and coerce inputs in `*_coloring_from_sparsity` ([#90])
* ![Bugfix][badge-bugfix] Preserve aspect ratio in braille sparsity display ([#91])

## Version `v0.1.5`
* ![Feature][badge-feature] Add `value_and_jacobian` / `value_and_hessian` API ([#89])
* ![Enhancement][badge-enhancement] Avoid redundant forward pass in `jacobian` and `hessian` ([#89])

## Version `v0.1.4`
* ![Bugfix][badge-bugfix] Handle zero-sized arrays in `broadcast_in_dim`, `sort`, and `gather` ([#88])

## Version `v0.1.3`
* ![Feature][badge-feature] Per-timestep forward simulation in `scan` handler ([#87])
* ![Feature][badge-feature] Per-element branch selection in `select_n` for const predicates ([#85])
* ![Feature][badge-feature] Propagate const values through `squeeze` ([#84])
* ![Feature][badge-feature] Merge value bounds in `select_n` for dynamic predicates ([#83])

## Version `v0.1.2`
* ![Feature][badge-feature] Handle all `ScatterDimensionNumbers` configurations ([#81])
* ![Feature][badge-feature] Zero-skipping and bounds propagation for `div`, `mul`, `integer_pow` ([#80])
* ![Feature][badge-feature] Track value bounds for dynamic-index sparsity ([#78])
* ![Bugfix][badge-bugfix] Handle all `GatherDimensionNumbers` configurations ([#77])
* ![Maintenance][badge-maintenance] Rename interpreter state types and variables ([#79])

## Version `v0.1.1`
* ![Feature][badge-feature] Add `cumsum` primitive handler ([#76])
* ![Feature][badge-feature] Add `erf` to unary elementwise dispatch ([#75])
* ![Bugfix][badge-bugfix] Fix `dot_general` handler for scalar operands ([#75])
* ![Bugfix][badge-bugfix] Fix `gather` handler for wrong ndim in single-dim path ([#75])
* ![Bugfix][badge-bugfix] Handle `batch_group_count > 1` in conv handler ([#73])
* ![Enhancement][badge-enhancement] Factor out primal computation in `fwd_over_rev` and `rev_over_rev` ([#72])
* ![Maintenance][badge-maintenance] Suppress expected warnings for clean pytest output ([#74])
* ![Documentation][badge-docs] Update for PyPI release ([#71])

## Version `v0.1.0`
* ![Feature][badge-feature] Initial release ([#70])

<!-- Only link to pull requests in this changelog, not issues. -->
[#242]: https://github.com/adrhill/asdex/pull/242
[#236]: https://github.com/adrhill/asdex/pull/236
[#235]: https://github.com/adrhill/asdex/pull/235
[#234]: https://github.com/adrhill/asdex/pull/234
[#232]: https://github.com/adrhill/asdex/pull/232
[#230]: https://github.com/adrhill/asdex/pull/230
[#226]: https://github.com/adrhill/asdex/pull/226
[#225]: https://github.com/adrhill/asdex/pull/225
[#220]: https://github.com/adrhill/asdex/pull/220
[#218]: https://github.com/adrhill/asdex/pull/218
[#216]: https://github.com/adrhill/asdex/pull/216
[#215]: https://github.com/adrhill/asdex/pull/215
[#213]: https://github.com/adrhill/asdex/pull/213
[#212]: https://github.com/adrhill/asdex/pull/212
[#207]: https://github.com/adrhill/asdex/pull/207
[#206]: https://github.com/adrhill/asdex/pull/206
[#205]: https://github.com/adrhill/asdex/pull/205
[#203]: https://github.com/adrhill/asdex/pull/203
[#202]: https://github.com/adrhill/asdex/pull/202
[#200]: https://github.com/adrhill/asdex/pull/200
[#198]: https://github.com/adrhill/asdex/pull/198
[#197]: https://github.com/adrhill/asdex/pull/197
[#196]: https://github.com/adrhill/asdex/pull/196
[#192]: https://github.com/adrhill/asdex/pull/192
[#190]: https://github.com/adrhill/asdex/pull/190
[#188]: https://github.com/adrhill/asdex/pull/188
[#187]: https://github.com/adrhill/asdex/pull/187
[#186]: https://github.com/adrhill/asdex/pull/186
[#180]: https://github.com/adrhill/asdex/pull/180
[#176]: https://github.com/adrhill/asdex/pull/176
[#169]: https://github.com/adrhill/asdex/pull/169
[#168]: https://github.com/adrhill/asdex/pull/168
[#161]: https://github.com/adrhill/asdex/pull/161
[#160]: https://github.com/adrhill/asdex/pull/160
[#158]: https://github.com/adrhill/asdex/pull/158
[#155]: https://github.com/adrhill/asdex/pull/155
[#154]: https://github.com/adrhill/asdex/pull/154
[#143]: https://github.com/adrhill/asdex/pull/143
[#142]: https://github.com/adrhill/asdex/pull/142
[#141]: https://github.com/adrhill/asdex/pull/141
[#140]: https://github.com/adrhill/asdex/pull/140
[#139]: https://github.com/adrhill/asdex/pull/139
[#137]: https://github.com/adrhill/asdex/pull/137
[#135]: https://github.com/adrhill/asdex/pull/135
[#134]: https://github.com/adrhill/asdex/pull/134
[#133]: https://github.com/adrhill/asdex/pull/133
[#132]: https://github.com/adrhill/asdex/pull/132
[#130]: https://github.com/adrhill/asdex/pull/130
[#129]: https://github.com/adrhill/asdex/pull/129
[#128]: https://github.com/adrhill/asdex/pull/128
[#127]: https://github.com/adrhill/asdex/pull/127
[#105]: https://github.com/adrhill/asdex/pull/105
[#104]: https://github.com/adrhill/asdex/pull/104
[#103]: https://github.com/adrhill/asdex/pull/103
[#102]: https://github.com/adrhill/asdex/pull/102
[#101]: https://github.com/adrhill/asdex/pull/101
[#100]: https://github.com/adrhill/asdex/pull/100
[#99]: https://github.com/adrhill/asdex/pull/99
[#97]: https://github.com/adrhill/asdex/pull/97
[#96]: https://github.com/adrhill/asdex/pull/96
[#95]: https://github.com/adrhill/asdex/pull/95
[#94]: https://github.com/adrhill/asdex/pull/94
[#91]: https://github.com/adrhill/asdex/pull/91
[#90]: https://github.com/adrhill/asdex/pull/90
[#89]: https://github.com/adrhill/asdex/pull/89
[#88]: https://github.com/adrhill/asdex/pull/88
[#87]: https://github.com/adrhill/asdex/pull/87
[#85]: https://github.com/adrhill/asdex/pull/85
[#84]: https://github.com/adrhill/asdex/pull/84
[#83]: https://github.com/adrhill/asdex/pull/83
[#81]: https://github.com/adrhill/asdex/pull/81
[#80]: https://github.com/adrhill/asdex/pull/80
[#79]: https://github.com/adrhill/asdex/pull/79
[#78]: https://github.com/adrhill/asdex/pull/78
[#77]: https://github.com/adrhill/asdex/pull/77
[#76]: https://github.com/adrhill/asdex/pull/76
[#75]: https://github.com/adrhill/asdex/pull/75
[#74]: https://github.com/adrhill/asdex/pull/74
[#73]: https://github.com/adrhill/asdex/pull/73
[#72]: https://github.com/adrhill/asdex/pull/72
[#71]: https://github.com/adrhill/asdex/pull/71
[#70]: https://github.com/adrhill/asdex/pull/70
[669b5c]: https://github.com/adrhill/asdex/commit/669b5c

<!--
# Badges
![BREAKING][badge-breaking]
![Deprecation][badge-deprecation]
![Feature][badge-feature]
![Enhancement][badge-enhancement]
![Bugfix][badge-bugfix]
![Experimental][badge-experimental]
![Maintenance][badge-maintenance]
![Documentation][badge-docs]
-->

[badge-breaking]: https://img.shields.io/badge/BREAKING-red.svg
[badge-deprecation]: https://img.shields.io/badge/deprecation-orange.svg
[badge-feature]: https://img.shields.io/badge/feature-green.svg
[badge-enhancement]: https://img.shields.io/badge/enhancement-blue.svg
[badge-bugfix]: https://img.shields.io/badge/bugfix-purple.svg
[badge-experimental]: https://img.shields.io/badge/experimental-lightgrey.svg
[badge-maintenance]: https://img.shields.io/badge/maintenance-gray.svg
[badge-docs]: https://img.shields.io/badge/docs-orange.svg
