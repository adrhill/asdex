"""Tests for the _prop_fft handler.

Every FFT mixes all elements along the transformed trailing axes,
leaving the leading batch axes independent.

Real inputs are compared through their magnitude (``jnp.abs``),
so the imaginary part of the complex output contributes to the numerical Jacobian too.
Complex inputs are compared holomorphically.
Detection is all that is tested here:
sparse Jacobian decompression rejects complex-valued outputs
unless differentiation is holomorphic,
so a complex transform output is reachable only through
``jnp.abs`` / ``jnp.real`` for real inputs
or through ``holomorphic=True`` for complex ones.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from asdex import jacobian_sparsity
from tests._utils import (
    assert_flat_jacobian_sparsity_exact,
    assert_jacobian_sparsity_conservative,
    assert_jacobian_sparsity_exact,
    numerical_jacobian_sparsity,
)


@pytest.mark.array_ops
@pytest.mark.parametrize(
    ("transform", "n", "complex_input"),
    [
        pytest.param(lambda x: jnp.fft.fft(x), 8, False, id="fft"),
        pytest.param(lambda x: jnp.fft.fft(x), 7, False, id="fft-non-power-of-two"),
        pytest.param(lambda x: jnp.fft.ifft(x), 8, False, id="ifft"),
        pytest.param(lambda x: jnp.fft.rfft(x), 8, False, id="rfft"),
        pytest.param(lambda x: jnp.fft.rfft(x), 7, False, id="rfft-non-power-of-two"),
        pytest.param(lambda x: jnp.fft.irfft(x, n=8), 5, True, id="irfft-even"),
        pytest.param(lambda x: jnp.fft.irfft(x, n=7), 4, True, id="irfft-odd"),
    ],
)
def test_fft_1d(transform, n, complex_input):
    """1D transforms couple every input element to every output element."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    if complex_input:
        x = (x + 1j * rng.normal(size=n)).astype(np.complex64)

    assert_jacobian_sparsity_exact(lambda x: jnp.abs(transform(x)), x, fallbacks=())


@pytest.mark.array_ops
@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(lambda z: jnp.fft.fft(z), id="fft"),
        pytest.param(lambda z: jnp.fft.ifft(z), id="ifft"),
    ],
)
def test_fft_complex_input(transform):
    """Complex inputs are block dense too, with one variable per complex element."""
    rng = np.random.default_rng(0)
    z = (rng.normal(size=8) + 1j * rng.normal(size=8)).astype(np.complex64)

    assert_jacobian_sparsity_exact(transform, z, holomorphic=True, fallbacks=())


@pytest.mark.array_ops
@pytest.mark.parametrize(
    ("transform", "shape"),
    [
        pytest.param(
            lambda x: jnp.fft.fft2(x, axes=(0, 2)),
            (2, 3, 4),
            id="fft2-mixed-axes",
        ),
        pytest.param(
            lambda x: jnp.fft.ifft2(x, axes=(0, 2)),
            (2, 3, 4),
            id="ifft2-mixed-axes",
        ),
        pytest.param(
            lambda x: jnp.fft.fft2(x, axes=(0, 1)),
            (3, 5),
            id="fft2-non-power-of-two",
        ),
    ],
)
def test_fft2_explicit_axes(transform, shape):
    """2D transforms couple only the transformed axes and keep batch axes separate."""
    x = np.random.default_rng(0).normal(size=shape)

    assert_flat_jacobian_sparsity_exact(
        lambda x: jnp.abs(transform(x)), x, fallbacks=()
    )


@pytest.mark.array_ops
@pytest.mark.parametrize(
    ("transform", "complex_input"),
    [
        pytest.param(lambda x: jnp.fft.fftn(x), False, id="fftn"),
        pytest.param(
            lambda x: jnp.fft.fftn(x, axes=(1, 2)), False, id="fftn-leading-batch"
        ),
        pytest.param(
            lambda x: jnp.fft.rfftn(x, axes=(1, 2)), False, id="rfftn-leading-batch"
        ),
        pytest.param(
            lambda x: jnp.fft.irfftn(x, s=(3, 7), axes=(1, 2)),
            True,
            id="irfftn-leading-batch",
        ),
    ],
)
def test_fftn_3d(transform, complex_input):
    """3D transforms mix all transformed axes while leaving a leading batch axis."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 3, 4))
    if complex_input:
        x = x + 1j * rng.normal(size=(2, 3, 4))

    assert_flat_jacobian_sparsity_exact(
        lambda x: jnp.abs(transform(x)), x, fallbacks=()
    )


@pytest.mark.array_ops
def test_fft_composed_abs():
    """An absolute value keeps the dense block pattern of the underlying FFT."""
    x = np.random.default_rng(0).normal(size=(2, 3, 4))

    def f(x):
        return jnp.abs(jnp.fft.fft2(x, axes=(1, 2)))

    assert_flat_jacobian_sparsity_exact(f, x, fallbacks=())


@pytest.mark.array_ops
def test_fft_size_one():
    """A length-one transform is the identity."""
    assert_jacobian_sparsity_exact(
        lambda x: jnp.real(jnp.fft.fft(x)), np.ones(1), fallbacks=()
    )


@pytest.mark.array_ops
@pytest.mark.parametrize(
    ("shape", "n", "out_size"),
    [
        pytest.param((0, 3, 4), None, 0, id="empty-batch-axis"),
        # Padding an empty transform axis still allocates a full output,
        # whose values are constant zeros.
        pytest.param((3, 0), 4, 9, id="empty-transform-axis"),
    ],
)
def test_fft_empty(shape, n, out_size):
    """A zero-sized axis produces an empty pattern without crashing."""
    sparsity = jacobian_sparsity(lambda x: jnp.fft.rfft(x, n=n), np.empty(shape))

    assert sparsity.shape == (out_size, 0)
    assert sparsity.nnz == 0
    assert sparsity._fallbacks == ()


@pytest.mark.array_ops
def test_irfft_real_input_conservative():
    """An IRFFT of a real input reports its cosine zeros as nonzeros.

    One index set covers both the real and imaginary parts of a complex element,
    so the real input converted to complex fills the whole block.
    This is by design: separating the parts is out of scope.
    The precise pattern drops x[1] from the odd outputs, where cos(πj/2) = 0.
    """
    x = np.arange(1.0, 4.0)

    def f(x):
        return jnp.fft.irfft(x, n=4)

    sparsity = assert_jacobian_sparsity_conservative(f, x, fallbacks=())

    np.testing.assert_array_equal(sparsity.todense(), np.ones((4, 3), dtype=int))
    # y[j] = (x[0] + 2 x[1] cos(πj/2) + (-1)^j x[2]) / 4
    precise = np.array(
        [
            [1, 1, 1],  # y[0] = (x[0] + 2 x[1] + x[2]) / 4
            [1, 0, 1],  # y[1] = (x[0] - x[2]) / 4
            [1, 1, 1],  # y[2] = (x[0] - 2 x[1] + x[2]) / 4
            [1, 0, 1],  # y[3] = (x[0] - x[2]) / 4
        ]
    )
    np.testing.assert_array_equal(numerical_jacobian_sparsity(f, x), precise)
