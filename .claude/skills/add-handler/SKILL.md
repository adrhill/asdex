---
name: add-handler
description: Add a precise primitive handler to the jaxpr interpreter, replacing a conservative fallback.
argument-hint: "[primitive-name]"
disable-model-invocation: true
---

# Add precise handler for `$ARGUMENTS`

Add a precise propagation handler for the `$ARGUMENTS` primitive,
replacing the conservative fallback.
Without a handler, `_prop_dispatch` sends the primitive to `_prop_fallback`,
which writes the dense pattern and reports the primitive in `SparsityPattern._fallbacks`.

## Workflow

### 1. Research

Do all research in this step using extended **planning mode**.

Before writing code:
- Read the JAX docs for the primitive: fetch `https://docs.jax.dev/en/latest/_autosummary/jax.lax.$ARGUMENTS.html`
- Read `src/asdex/detection/_interpret/CLAUDE.md` for the invariants, conventions, index set rules, and handler docstring format
- Skim the docstrings in `src/asdex/detection/_interpret/_common.py`, since most building blocks already exist there
- Read an existing handler with similar structure (e.g. `_pad.py`, `_transpose.py`, `_reduce.py`) as a reference
- Read `src/asdex/detection/_interpret/__init__.py` to see `_prop_dispatch`,
  and whether `$ARGUMENTS` is listed with a `TODO($ARGUMENTS)` among the known fallbacks
- Find the existing tests that pin the fallback: `grep -rn '$ARGUMENTS' tests/`
  (look for `fallbacks=("$ARGUMENTS",)`, `@pytest.mark.fallback`, and `TODO($ARGUMENTS)`)
- Inspect the primitive's `eqn.invars` and `eqn.params` with `jax.make_jaxpr`
  on every JAX version CI tests (see `.github/workflows/`), since layouts can differ between versions

Understand the primitive's semantics:
how do input and output element indices map to each other?
What is the Jacobian structure (permutation, selection, block-diagonal, etc.)?
Which `jnp` / `lax` functions lower to it, and do they emit related primitives too
(e.g. specializations like `reduce_window_sum` next to `reduce_window`)?

### 2. Implement handler

- Create `src/asdex/detection/_interpret/_$ARGUMENTS.py` with `_prop_$ARGUMENTS(eqn: JaxprEqn, state: _PropState) -> None`.
  It reads input index sets with `_index_sets(state, atom)`
  and writes one `list[IndexSet]` per output to `state.indices[outvar]`.
  `_prop_jaxpr` checks the output count after the handler returns.
- Follow the handler docstring format and the index set rules from `_interpret/CLAUDE.md`:
  construct and union sets only through the `IndexSet` helpers,
  alias instead of copying, and never mutate a set or list read from state.
- Handle zero-sized outputs: return `[]` early,
  before any coordinate-mapping logic that would crash on zero-sized shapes.
- Raise with `_report_issue` on jaxpr structure the handler does not understand.
  Never guess, and never fall back silently.
- Outputs without a differentiable dtype need no special care:
  `_prop_jaxpr` empties their index sets after the handler returns.
- If the primitive preserves or predictably transforms input values,
  propagate statically known const values to `state.consts`
  (see `_propagate_const_unary` / `_propagate_const_binary` in `_common.py`)
  so downstream handlers such as `gather` stay precise.
  Write value bounds only through `_set_value_bounds` (see the Const and Bounds Rules).
- If the primitive holds a nested jaxpr, recurse through `_prop_jaxpr`
  (passed as a `PropJaxprFn` argument to avoid circular imports),
  and cross the boundary with `_forward_across_jaxpr_boundary`.

### 3. Wire up dispatch

In `src/asdex/detection/_interpret/__init__.py`:
- Import the new handler (imports stay sorted)
- Add a `case "$ARGUMENTS":` branch in `_prop_dispatch` calling the handler
- If `"$ARGUMENTS"` is listed among the known fallbacks, remove it and its `TODO($ARGUMENTS)` comment.
  Primitives not listed there reach the final `case name:` fallback,
  so there is nothing to remove.

### 4. Update tests

Update the existing fallback tests found in step 1:
- Change expected values from dense to the precise pattern
- Change `fallbacks=("$ARGUMENTS",)` to `fallbacks=()`
- Remove the `@pytest.mark.fallback` marker and the `TODO($ARGUMENTS)` comments
- If `$ARGUMENTS` served as an example of an unsupported primitive, switch the test to one that still falls back

Create `tests/_interpret/test_$ARGUMENTS.py`, covering the list under "Writing handler tests" in `tests/CLAUDE.md`.
- Prefer the `_utils.py` helpers (`assert_jacobian_sparsity_exact`, `assert_flat_jacobian_sparsity_exact`, …)
  over hand-rolled comparisons, and pass `fallbacks=()`,
  so a test cannot pass because detection fell back to a dense pattern.
- If the handler reads `eqn.invars` or `eqn.params` in a layout that could change,
  pin it in `tests/_interpret/test_jax_contracts.py`.
- If the handler makes CUTEst problems sparser, update `EXPECTED_NNZ` (see `tests/CLAUDE.md`).

### 5. Verify

Run in order:
```bash
uv run ruff check --fix .
uv run ruff format .
uv run ty check
uv run pytest tests/_interpret/test_$ARGUMENTS.py -v
uv run pytest tests/ -x
```

Then remove the new `case` from `_prop_dispatch` and rerun the new tests:
every test must fail, since the fallback reports `$ARGUMENTS`.
Restore the `case` afterwards.

### 6. Adversarial tests

Reread the JAX docs for the primitive: fetch `https://docs.jax.dev/en/latest/_autosummary/jax.lax.$ARGUMENTS.html`

Try to break the implementation by testing inputs the handler might not expect:

- **Dimensionality**: 1D, 2D, 3D, and higher — if any are missing, add them.
- **Asymmetric shapes**: always use non-square shapes (e.g. `(3,4)` not `(4,4)`) so that dimension transposition bugs are caught.
- **Degenerate shapes**: size-0 dimensions (must not crash, should return empty index sets), size-1 dimensions, scalar inputs (where the primitive supports them).
- **Boundary parameters**: empty parameter lists, all-dimensions, single-dimension, negative indices (if applicable).
- **Compositions**: the primitive chained with itself (e.g. double-reverse, transpose-of-transpose) or with related ops.
- **Non-contiguous patterns**: inputs where dependencies are not simply `{i}` per element (e.g. from a prior broadcast or reduction) to verify that aliasing and set merging behave correctly.
- **Dtypes**: integer and boolean operands or outputs, which carry no dependencies, and complex values where the primitive supports them.
- **Conservative audit**: for each test case, verify the result is strictly sparser than what `_prop_dense_pattern` would produce.
  A test whose expected pattern is fully dense cannot tell the handler from a fallback, so choose functions with sparse patterns.
  If the handler is conservative on any shape the primitive supports, investigate.
  If it cannot be fixed immediately, you **must** add a `@pytest.mark.fallback` test with a `TODO($ARGUMENTS)` comment showing the precise expected pattern.
  Catching conservative patterns is extremely valuable for future development.
- **Const chain**: if the primitive can appear between a literal and a downstream consumer (e.g. type conversions, reshapes, broadcasts on index arrays), write a test composing it with a downstream gather and verify the gather resolves precisely.

For each new test, verify the expected output by hand or against `jax.jacobian`.
Update and re-verify the handler if any test reveals a bug.

### 7. Simplify

Review the implementation with fresh eyes and look for opportunities to reduce complexity:

- **Reuse helpers**: check `_common.py` again for helpers that replace hand-written logic
  (`_position_map`, `_transform_indices`, `_join_inputs`, `_union_elementwise`, …).
- **Mirror the op on positions**: apply the numpy equivalent of the op to a position map
  instead of re-deriving index arithmetic.
  See `_rev.py`, `_reshape.py`, `_concatenate.py`, and `_broadcast.py` for examples.
- **Remove unused imports** after simplifying.
- **Eliminate intermediate variables**: if a value is computed and used only once, inline it.
- **Simplify special cases**: can a special-case branch be absorbed into the general case?

After any change, re-run verification (steps 5 and 6).
