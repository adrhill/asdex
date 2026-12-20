"""Tests for windowed reductions.

The sum, max, and min specializations are exact.
Generic ``reduce_window`` is conservative because the handler does not
inspect the combiner jaxpr, so its tests state the full window explicitly
and mark the over-approximating cases as ``fallback``.

References:
    https://docs.jax.dev/en/latest/_autosummary/jax.lax.reduce_window.html
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from asdex import jacobian_sparsity
from tests._utils import (
    assert_flat_jacobian_sparsity_exact,
    assert_hessian_sparsity_exact,
    assert_jacobian_sparsity_exact,
    numerical_flat_jacobian_sparsity,
)


def _jacfwd_unbatched(f, holomorphic=False):
    """Compute the Jacobian with one JVP per input basis vector.

    JAX 0.11 implements neither reverse-mode nor vmapped forward-mode
    differentiation for generic ``reduce_window``,
    so neither ``jax.jacrev`` nor ``jax.jacfwd`` can serve as the reference.
    """

    def jacobian(x):
        x = jnp.asarray(x)
        basis = jnp.eye(x.size, dtype=x.dtype).reshape((x.size, *x.shape))
        columns = [jax.jvp(f, (x,), (tangent,))[1] for tangent in basis]
        # Stack along the last axis, matching jax.jacobian's (*out, *in) layout.
        return jnp.stack(columns, axis=-1).reshape((*jnp.shape(columns[0]), *x.shape))

    return jacobian


@pytest.mark.parametrize(
    (
        "shape",
        "window_dimensions",
        "window_strides",
        "padding",
        "base_dilation",
        "window_dilation",
    ),
    [
        ((6,), (2,), (1,), "VALID", None, None),
        ((8,), (3,), (2,), "SAME", None, None),
        ((5, 7), (2, 3), (1, 1), "VALID", None, None),
        ((5, 7), (3, 2), (2, 1), "SAME", None, None),
        ((3, 4), (2, 2), (1, 1), ((1, 1), (0, 2)), None, None),
        ((4, 5), (2, 2), (1, 1), ((-1, 0), (0, -1)), None, None),
        ((3, 4), (2, 2), (1, 1), "VALID", None, (2, 1)),
        ((3, 4), (2, 2), (1, 1), ((1, 1), (0, 2)), (2, 1), None),
        ((2, 3, 4), (1, 2, 2), (1, 2, 1), "VALID", None, None),
    ],
)
def test_reduce_window_sum_exact(
    shape,
    window_dimensions,
    window_strides,
    padding,
    base_dilation,
    window_dilation,
):
    """Sum windows depend on every input position in each strided/dilated window."""
    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) + 1.0

    def f(x):
        # A scalar init of the operand dtype keeps JAX on reduce_window_sum;
        # any other init value falls back to the generic primitive.
        return lax.reduce_window(
            x,
            x.dtype.type(0.0),
            lax.add,
            window_dimensions,
            window_strides,
            padding,
            base_dilation,
            window_dilation,
        )

    assert_flat_jacobian_sparsity_exact(f, x)


@pytest.mark.parametrize(
    ("shape", "window_dimensions", "window_strides", "padding"),
    [
        ((6,), (2,), (1,), "VALID"),
        ((5, 7), (1, 2), (1, 2), "SAME"),
    ],
)
def test_reduce_window_extrema_exact(shape, window_dimensions, window_strides, padding):
    """Max and min windows together cover both elements of each size-2 window."""
    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) + 1.0

    def f(x):
        windowed = (
            window_dimensions,
            window_strides,
            padding,
        )
        return lax.reduce_window(
            x, x.dtype.type(-np.inf), lax.max, *windowed
        ) + lax.reduce_window(x, x.dtype.type(np.inf), lax.min, *windowed)

    assert_flat_jacobian_sparsity_exact(f, x)


# Window geometries for the extrema and generic primitives.
# Shapes are non-square so that a swapped dimension changes the pattern.
_GEOMETRIES = [
    # NHWC pooling: windows and strides only on the spatial axes.
    ((2, 5, 7, 3), (1, 2, 3, 1), (1, 2, 2, 1), "VALID", None, None),
    ((2, 5, 7, 3), (1, 3, 3, 1), (1, 2, 2, 1), "SAME", None, None),
    # Base and window dilation together, with asymmetric padding.
    ((5, 7), (3, 2), (2, 3), ((1, 2), (2, 0)), (2, 1), (1, 2)),
    # Negative padding crops the base-dilated input.
    ((4, 6), (2, 3), (3, 1), ((-1, 1), (1, -2)), (1, 3), (2, 1)),
    # A size-1 axis with a size-1 window, base-dilated along the last axis.
    ((3, 1, 4), (2, 1, 2), (1, 1, 2), "SAME", (1, 1, 2), None),
]


@pytest.mark.parametrize(
    ("init", "combiner"),
    [
        pytest.param(-np.inf, lax.max, id="reduce_window_max"),
        pytest.param(np.inf, lax.min, id="reduce_window_min"),
        pytest.param(2.0, lax.add, id="reduce_window"),
    ],
)
@pytest.mark.parametrize(
    (
        "shape",
        "window_dimensions",
        "window_strides",
        "padding",
        "base_dilation",
        "window_dilation",
    ),
    _GEOMETRIES,
)
def test_reduce_window_matches_sum_geometry(
    init,
    combiner,
    shape,
    window_dimensions,
    window_strides,
    padding,
    base_dilation,
    window_dilation,
):
    """Every windowed reduction covers exactly the windows of ``reduce_window_sum``.

    A numerical Jacobian of max or min only sees the extremum of each window,
    so the exact reference is the sum over the same geometry.
    """
    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) + 1.0
    geometry = (
        window_dimensions,
        window_strides,
        padding,
        base_dilation,
        window_dilation,
    )

    def f(x):
        return lax.reduce_window(x, x.dtype.type(init), combiner, *geometry)

    def f_sum(x):
        return lax.reduce_window(x, x.dtype.type(0.0), lax.add, *geometry)

    sparsity = jacobian_sparsity(f, x)
    expected = numerical_flat_jacobian_sparsity(f_sum, x)
    np.testing.assert_array_equal(sparsity.todense().astype(int), expected)
    assert sparsity._fallbacks == ()
    assert sparsity.nnz < sparsity.m * sparsity.n


def _pool(x, init=0.0, combiner=lax.add):
    """Pool 2x2 windows with stride 2 over the spatial axes of an NHWC array."""
    return lax.reduce_window(
        x, x.dtype.type(init), combiner, (1, 2, 2, 1), (1, 2, 2, 1), "VALID"
    )


def _conv(x):
    """Convolve an NHWC array with a 3x3 kernel from two to three channels."""
    kernel = jnp.arange(54, dtype=x.dtype).reshape(3, 3, 2, 3) / 54.0 + 0.5
    return lax.conv_general_dilated(
        x, kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")
    )


@pytest.mark.parametrize(
    "f",
    [
        pytest.param(lambda x: _pool(_pool(x)), id="pool-of-pool"),
        pytest.param(lambda x: _pool(_conv(x)), id="conv-pool"),
        pytest.param(
            # Each pooled element carries a whole row of the cumulative sum
            # broadcast over the channels, not a single input.
            lambda x: _pool(jnp.cumsum(x, axis=2)[..., :1] * jnp.ones((1, 1, 1, 3))),
            id="broadcast-cumsum-pool",
        ),
    ],
)
def test_reduce_window_compositions(f):
    """Pooling composes with itself, conv, and inputs with non-singleton index sets."""
    x = jnp.arange(1 * 8 * 6 * 2, dtype=jnp.float32).reshape(1, 8, 6, 2) / 96.0 + 1.0
    sparsity = assert_flat_jacobian_sparsity_exact(f, x, fallbacks=())
    assert sparsity.nnz < sparsity.m * sparsity.n


def test_reduce_window_max_pool_of_conv():
    """Max pooling after conv depends on the same inputs as sum pooling."""
    x = jnp.arange(1 * 8 * 6 * 2, dtype=jnp.float32).reshape(1, 8, 6, 2) / 96.0 + 1.0
    detected = jacobian_sparsity(lambda x: _pool(_conv(x), -np.inf, lax.max), x)
    expected = numerical_flat_jacobian_sparsity(lambda x: _pool(_conv(x)), x)
    np.testing.assert_array_equal(detected.todense().astype(int), expected)


@pytest.mark.parametrize(
    ("init", "combiner"),
    [
        pytest.param(0, lax.add, id="reduce_window_sum"),
        pytest.param(np.iinfo(np.int32).min, lax.max, id="reduce_window_max"),
        pytest.param(np.iinfo(np.int32).max, lax.min, id="reduce_window_min"),
    ],
)
def test_reduce_window_const_index_feeds_gather(init, combiner):
    """A windowed reduction over constant indices keeps a downstream gather precise.

    The padding holds the identity, so the border windows reduce only real indices.
    """
    indices = np.array([0, 3, 1, 2, 0, 1], dtype=np.int32)

    def f(x):
        i = lax.reduce_window(
            jnp.asarray(indices), np.int32(init), combiner, (2,), (1,), ((1, 0),)
        )
        return x[i]

    assert_jacobian_sparsity_exact(f, jnp.arange(5.0) + 1.0, fallbacks=())


@pytest.mark.parametrize("combiner", [lax.add, lax.mul, lax.max, lax.min])
@pytest.mark.parametrize(
    ("shape", "window_dimensions", "window_strides", "padding", "expected"),
    [
        # A 1-D window of two covers two adjacent inputs per output.
        (
            (4,),
            (2,),
            (1,),
            "VALID",
            [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]],
        ),
        # A row stride of two leaves the last input row out of every window.
        (
            (3, 4),
            (2, 2),
            (2, 1),
            "VALID",
            [
                [1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0],
            ],
        ),
        # Padding widens the border windows without adding dependencies.
        (
            (2,),
            (2,),
            (1,),
            ((1, 1),),
            [[1, 0], [1, 1], [0, 1]],
        ),
    ],
)
def test_reduce_window_generic_combines_whole_window(
    combiner, shape, window_dimensions, window_strides, padding, expected
):
    """Generic reduce_window unions the windows of every operand per output.

    Add, mul, max, and min read every element of their window,
    so the union matches their numerical pattern exactly,
    even though the handler does not look at the combiner jaxpr.
    """
    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) + 1.0

    def f(x):
        # A non-identity init value keeps JAX on the generic primitive
        # rather than lowering to reduce_window_sum/max/min.
        return lax.reduce_window(
            x,
            x.dtype.type(1.0),
            combiner,
            window_dimensions,
            window_strides,
            padding,
        )

    detected = jacobian_sparsity(f, x).todense().astype(int)
    np.testing.assert_array_equal(detected, np.asarray(expected))
    # Max and min only see the extremum of each window numerically,
    # so the numerical pattern is a subset rather than equal.
    numerical = numerical_flat_jacobian_sparsity(f, x, reference=_jacfwd_unbatched)
    assert np.all(detected >= numerical), "Detected pattern must cover numerical"


@pytest.mark.fallback
def test_reduce_window_generic_accumulator_only_conservative():
    """A combiner that ignores the window element still reports the full window.

    TODO(reduce_window): the handler unions the window without looking at the
    combiner jaxpr, so it cannot tell that this combiner returns the init value
    untouched and leaves every derivative zero.
    Propagating through the combiner would give every output an empty set.
    """
    x = jnp.arange(4, dtype=jnp.float32) + 1.0

    def f(x):
        return lax.reduce_window(
            x, x.dtype.type(1.0), lambda acc, _elem: acc, (2,), (1,), "VALID"
        )

    detected = jacobian_sparsity(f, x).todense().astype(int)
    expected = [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]
    np.testing.assert_array_equal(detected, np.asarray(expected))
    numerical = numerical_flat_jacobian_sparsity(f, x, reference=_jacfwd_unbatched)
    assert numerical.sum() == 0


@pytest.mark.fallback
@pytest.mark.parametrize(
    "combiner",
    [
        pytest.param(lambda acc, elem: jnp.floor(acc + elem), id="floor"),
        pytest.param(lambda acc, elem: jnp.sign(acc * elem), id="sign"),
    ],
)
def test_reduce_window_generic_piecewise_constant_combiner_conservative(combiner):
    """A piecewise-constant combiner still reports the full window.

    TODO(reduce_window): the handler unions the window without looking at the
    combiner jaxpr, so it cannot tell that the combiner has zero derivative.
    Propagating through the combiner would give every output an empty set.

    JAX cannot differentiate generic ``reduce_window``
    when the combiner's tangent is a symbolic zero,
    so the precise pattern is stated instead of computed numerically.
    """
    x = jnp.arange(4, dtype=jnp.float32) + 1.5

    def f(x):
        return lax.reduce_window(x, x.dtype.type(1.0), combiner, (2,), (1,), "VALID")

    detected = jacobian_sparsity(f, x).todense().astype(int)
    expected = [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]]
    np.testing.assert_array_equal(detected, np.asarray(expected))


def test_reduce_window_dynamic_init():
    """An init value computed from the input reaches every output.

    JAX cannot differentiate a non-constant init value
    (``reduce_window jvp does not support non-zero init_value_tangent``),
    so there is no numerical reference here:
    unioning the init value's index sets is what keeps the pattern covered.
    """
    x = jnp.arange(4, dtype=jnp.float32) + 1.0

    def f(x):
        return lax.reduce_window(x, x.sum(), lax.add, (2,), (1,), "VALID")

    detected = jacobian_sparsity(f, x).todense().astype(int)
    np.testing.assert_array_equal(detected, np.ones((3, 4), dtype=int))


@pytest.mark.fallback
def test_reduce_window_multiple_operands_conservative():
    """Generic reduce_window over a tuple of operands unions every operand.

    The second output accumulates only the first operand (``lhs[1]``)
    and never reads the second one,
    so its dependency on the second operand is an over-approximation.

    TODO(reduce_window): tracking the combiner would give each output
    exactly the windows of the operands it accumulates.
    """
    x = (jnp.arange(6.0) + 1.0, jnp.arange(6.0) + 2.0)

    def computation(lhs, rhs):
        return lhs[0] + rhs[0], lhs[1]

    def f(xs):
        inits = (xs[0].dtype.type(0.0), xs[1].dtype.type(1.0))
        return lax.reduce_window(xs, inits, computation, (2,), (1,))

    def f_flat(z):
        xs = (z[:6], z[6:])
        return jnp.concatenate([out.ravel() for out in f(xs)])

    # Each row of the first operand's block also carries the second operand's
    # window, and both outputs share that union,
    # so the two blocks of five output rows are identical.
    window = [
        [1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1],
    ]
    expected = np.asarray(window + window)

    detected = jacobian_sparsity(f, x).todense().astype(int)
    np.testing.assert_array_equal(detected, expected)
    numerical = numerical_flat_jacobian_sparsity(
        f_flat,
        jnp.concatenate([leaf.ravel() for leaf in x]),
        reference=_jacfwd_unbatched,
    )
    assert np.all(detected >= numerical), "Detected pattern must cover numerical"


@pytest.mark.parametrize(
    ("shape", "padding", "window_dimensions"),
    [
        ((0,), ((2, 2),), (2,)),
        ((2,), ((1, 1),), (4,)),
        ((0,), ((0, 0),), (2,)),
        ((0, 3), ((1, 1), (0, 0)), (2, 2)),
        ((1,), ((1, 1),), (1,)),
        ((3,), ((3, 3),), (1,)),
    ],
)
def test_reduce_window_degenerate(shape, padding, window_dimensions):
    """Empty inputs, oversized windows, and all-padding windows stay dependency-free."""
    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape)

    def f(x):
        return lax.reduce_window(
            x,
            x.dtype.type(0.0),
            lax.add,
            window_dimensions,
            (1,) * len(shape),
            padding,
        )

    assert_flat_jacobian_sparsity_exact(f, x)


def test_reduce_window_scalar_operand():
    """A rank-0 operand is a single empty window that reads the scalar itself."""
    x = jnp.float32(2.0)

    def f(x):
        return lax.reduce_window(x, x.dtype.type(0.0), lax.add, (), ())

    assert_flat_jacobian_sparsity_exact(f, x)


def test_reduce_window_sum_hessian():
    """Hessians through reduce_window_sum reuse the window dependency structure."""
    x = jnp.arange(6.0)

    def f(x):
        windowed = lax.reduce_window(x, x.dtype.type(0.0), lax.add, (2,), (1,))
        return (windowed**2).sum()

    assert_hessian_sparsity_exact(f, x)
