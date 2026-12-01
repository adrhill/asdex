"""Tests for the `composite` primitive.

`lax.composite` embeds the jaxpr of its decomposition in the equation,
so a composite has exactly the pattern of the decomposition it stands for.

https://docs.jax.dev/en/latest/_autosummary/jax.lax.composite.html
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from asdex import jacobian_sparsity
from tests._utils import (
    assert_flat_jacobian_sparsity_exact,
    assert_jacobian_sparsity_exact,
    numerical_flat_jacobian_sparsity,
)


def _assert_matches_plain(f, plain, x):
    """Assert the detected pattern of ``f`` matches the numerical pattern of ``plain``.

    ``jax.jacobian`` cannot differentiate a ``composite`` in JAX 0.11
    (both its JVP and its transpose rule raise ``ValueError``),
    so the shared exactness helpers cannot be applied to a function containing one.
    ``plain`` is the same function with the composite inlined,
    which is what the composite is defined to compute.
    No primitive may fall back, since the decomposition is traced exactly.
    """
    sparsity = jacobian_sparsity(f, x)
    expected = numerical_flat_jacobian_sparsity(plain, x)
    np.testing.assert_array_equal(sparsity.todense().astype(int), expected)
    assert sparsity._fallbacks == ()


# Decompositions


@pytest.mark.array_ops
@pytest.mark.parametrize(
    ("decomposition", "x"),
    [
        (jnp.negative, np.ones(4)),
        (
            lambda x: jnp.tanh(x) * jnp.exp(x) + jnp.sin(x) / (1.0 + jnp.square(x)),
            np.ones(5),
        ),
        (lambda x: jnp.concatenate([x[1:], jnp.sum(x)[None]]), np.ones(4)),
        (
            lambda x: jnp.transpose(jnp.cumsum(x, axis=0) + jnp.flip(x, axis=1)),
            np.arange(6.0).reshape(3, 2) + 1.0,
        ),
        (lambda x: jnp.sum(x, axis=1), np.arange(12.0).reshape(2, 3, 2) + 1.0),
        (
            lambda x: jnp.swapaxes(jnp.cumsum(x, axis=3), 0, 3),
            np.arange(120.0).reshape(2, 3, 4, 5) + 1.0,
        ),
        # The closure constant is a leading operand of the composite,
        # but carries no dependencies, so its zero entry empties a row.
        (lambda x: x * jnp.array([1.0, 0.0, 2.0]), np.ones(3)),
        (lambda x: x, np.arange(3.0)),
        (lambda x: jnp.ones(3), np.arange(3.0)),
        (jnp.sum, np.arange(3.0) + 1.0),
        (lambda s: jnp.stack([s, s * s]), np.float64(2.0)),
    ],
    ids=[
        "negate",
        "elementwise-mix",
        "shift-reduce-concat",
        "2d",
        "3d",
        "4d",
        "closure",
        "identity",
        "constant-output",
        "scalar-output",
        "scalar-input",
    ],
)
def test_decomposition(decomposition, x):
    """A composite has the pattern of its decomposition."""
    _assert_matches_plain(
        lax.composite(decomposition, "decomposition"), decomposition, x
    )


@pytest.mark.array_ops
@pytest.mark.parametrize("as_operand", [False, True], ids=["closure", "operand"])
def test_constant_index_into_decomposition(as_operand):
    """A constant index array stays precise through the composite.

    A closure constant becomes a leading operand of the composite,
    and an explicit constant operand is passed as is.
    Either way, the handler must forward its value into the decomposition
    for the gather to resolve.
    """
    indices = jnp.array([2, 0, 1])

    def f(x):
        if as_operand:
            return lax.composite(lambda x, i: x[i], "gather")(x, indices)
        return lax.composite(lambda x: x[indices], "gather")(x)

    _assert_matches_plain(f, lambda x: x[indices], np.arange(3.0))


@pytest.mark.array_ops
def test_constant_index_out_of_decomposition():
    """A constant computed inside the decomposition stays precise downstream.

    The handler must forward its value out of the decomposition
    for the gather after the composite to resolve.
    """

    def decomposition(x):
        return jnp.sin(x), jnp.array([2, 0])

    def assembled(op):
        def f(x):
            y, indices = op(x)
            return x[indices] * y[0]

        return f

    f = assembled(lax.composite(decomposition, "index_out"))
    _assert_matches_plain(f, assembled(decomposition), np.arange(3.0) + 1.0)


@pytest.mark.array_ops
@pytest.mark.parametrize(
    "decomposition",
    [
        lambda a, b: (a * b, jnp.sin(a)),
        lambda a, b: (b, a),
        lambda a, b: (jnp.sin(a),),
        lambda a, b: (a, a, jnp.sin(b)),
    ],
    ids=["mixed", "swapped", "unused-operand", "aliased-outputs"],
)
def test_multiple_operands_and_outputs(decomposition):
    """A composite with several operands and outputs aligns both with the equation."""

    def assembled(op):
        def f(x):
            return jnp.concatenate(op(x[:2], x[2:]))

        return f

    f = assembled(lax.composite(decomposition, "multi"))
    _assert_matches_plain(f, assembled(decomposition), np.arange(4.0) + 1.0)


@pytest.mark.array_ops
def test_non_differentiable_operands_and_outputs():
    """Integer and boolean operands and outputs carry no dependencies."""

    def decomposition(x, k):
        return x * k, jnp.floor(x).astype(jnp.int32) + k, x > 2.0

    def assembled(op):
        def f(x):
            y, n, b = op(x, jnp.int32(2))
            return y + n + b

        return f

    f = assembled(lax.composite(decomposition, "int_bool"))
    _assert_matches_plain(f, assembled(decomposition), np.arange(3.0) + 1.5)


@pytest.mark.array_ops
def test_non_singleton_input_index_sets():
    """Operands whose elements depend on several inputs keep all of them."""

    def assembled(op):
        def f(x):
            y = jnp.concatenate([x[:2] + x[2], jnp.broadcast_to(jnp.sum(x[:2]), (2,))])
            return op(y)

        return f

    def decomposition(y):
        return jnp.cumsum(y)[::2]

    f = assembled(lax.composite(decomposition, "non_singleton"))
    _assert_matches_plain(f, assembled(decomposition), np.arange(3.0) + 1.0)


@pytest.mark.array_ops
def test_softmax_decomposition_with_attributes():
    """Keyword arguments become composite attributes, not operands.

    This is the decorator form recommended by the ``lax.composite`` docs.
    ``jax.nn.softmax`` itself does not lower to a composite in JAX 0.11.
    """
    my_softmax = partial(lax.composite, name="my.softmax")(jax.nn.softmax)

    def decomposition(x):
        return jax.nn.softmax(x, axis=1)

    def f(x):
        return my_softmax(x, axis=1)

    x = np.arange(6.0).reshape(2, 3) + 1.0
    _assert_matches_plain(f, decomposition, x)


@pytest.mark.array_ops
def test_array_attribute():
    """An array-valued attribute is bound into the decomposition as a constant.

    Its zero entry must empty a row, as for a closure constant.
    """
    weights = np.array([1.0, 0.0, 2.0])

    def f(x):
        return lax.composite(lambda x, w: x * w, "scale")(x, w=weights)

    _assert_matches_plain(f, lambda x: x * weights, np.arange(3.0) + 1.0)


@pytest.mark.array_ops
@pytest.mark.parametrize(
    ("decomposition", "shape", "out_size"),
    [(jnp.sin, (0,), 0), (lambda x: jnp.sum(x, axis=1), (3, 0), 3)],
    ids=["1d", "2d-reduce"],
)
def test_zero_size_input(decomposition, shape, out_size):
    """A composite over a zero-element input has an empty pattern."""
    sparsity = jacobian_sparsity(lax.composite(decomposition, "empty"), np.zeros(shape))
    assert sparsity.shape == (out_size, 0)
    assert sparsity._fallbacks == ()


# Nesting


@pytest.mark.array_ops
def test_nested_composite():
    """A composite whose decomposition contains a composite traces both."""
    inner = lax.composite(jnp.sin, "inner")

    def decomposition(x):
        return jnp.sin(x) * 2.0

    def f(x):
        return lax.composite(lambda y: inner(y) * 2.0, "outer")(x)

    _assert_matches_plain(f, decomposition, np.ones(3))


@pytest.mark.array_ops
@pytest.mark.parametrize("wrap", [lambda op: op, jax.jit], ids=["plain", "jit"])
def test_composite_in_bigger_function(wrap):
    """A composite feeding later ops contributes the dependencies those ops read."""

    def assembled(op):
        def f(x):
            y = op(x)
            return y[1:] + jnp.sum(y)

        return f

    x = np.arange(3.0) + 1.0
    plain = assembled(jnp.cumsum)
    assert_flat_jacobian_sparsity_exact(plain, x)
    _assert_matches_plain(
        assembled(wrap(lax.composite(jnp.cumsum, "in_bigger"))), plain, x
    )


@pytest.mark.array_ops
def test_composite_inside_grad():
    """A composite reaches detection through the primal of a custom_jvp.

    ``jax.grad`` cannot differentiate a composite directly in JAX 0.11,
    so the composite is wrapped in ``jax.custom_jvp``,
    whose traced primal keeps the composite equation.
    """
    composite = lax.composite(lambda y: jnp.sin(y) * 2.0, "in_grad")

    @jax.custom_jvp
    def f(x):
        return composite(x)

    @f.defjvp
    def f_jvp(primals, tangents):
        (x,), (t,) = primals, tangents
        y = f(x)
        return y, 2.0 * y * t

    def loss(x):
        return jnp.sum(f(x))

    assert_jacobian_sparsity_exact(jax.grad(loss), np.ones(3), fallbacks=())
