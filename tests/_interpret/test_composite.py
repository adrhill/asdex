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
        # The closure constant is a leading operand of the composite,
        # but carries no dependencies, so its zero entry empties a row.
        (lambda x: x * jnp.array([1.0, 0.0, 2.0]), np.ones(3)),
    ],
    ids=["negate", "elementwise-mix", "shift-reduce-concat", "2d", "3d", "closure"],
)
def test_decomposition(decomposition, x):
    """A composite has the pattern of its decomposition."""
    _assert_matches_plain(
        lax.composite(decomposition, "decomposition"), decomposition, x
    )


@pytest.mark.array_ops
def test_closure_constant_index():
    """A closure-captured index array stays precise through the composite.

    The constant is a leading operand of the composite, so the handler must
    forward its value into the decomposition jaxpr for the gather to resolve.
    """
    indices = jnp.array([2, 0, 1])

    def decomposition(x):
        return x[indices]

    f = lax.composite(decomposition, "gather")
    _assert_matches_plain(f, decomposition, np.arange(3.0))


@pytest.mark.array_ops
def test_multiple_operands_and_outputs():
    """A composite with two operands and two outputs aligns both with the equation."""

    def decomposition(x):
        a, b = x[:2], x[2:]
        return jnp.concatenate([a * b, jnp.sin(a)])

    def f(x):
        return lax.composite(lambda a, b: (a * b, jnp.sin(a)), "multi")(x[:2], x[2:])

    _assert_matches_plain(f, decomposition, np.ones(4))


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
def test_zero_size_input():
    """A composite over a zero-element input has an empty pattern."""
    sparsity = jacobian_sparsity(lax.composite(jnp.sin, "empty"), np.zeros(0))
    assert sparsity.shape == (0, 0)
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
