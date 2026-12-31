"""Monte Carlo propagation of uncertainty through the discrete Fourier transform.

Samples are drawn from a multivariate normal distribution described by the
input values and covariance, each sample is transformed, and the mean and
covariance of the transformed samples are returned.
"""

import numpy as np
import scipp as sc
from scipy.stats import multivariate_normal

from .data_array import CovDataArray
from .freq import frequencies
from .utility import construct_output, validate_input


def _generate_mv_norm(data: sc.DataArray) -> multivariate_normal:
    """
    Generates the multivariate normal distribution to be sampled.

    :param data: A scipp DataArray to be used to construct the distribution.

    :returns: A frozen ``scipy.stats.multivariate_normal`` object that can be
        sampled.
    """
    if isinstance(data, CovDataArray):
        cov = data._covariance_matrix()
    else:
        cov = np.diag(data.variances)
    return multivariate_normal(mean=data.values, cov=cov, allow_singular=True)


def _validate_n_samples(n_samples: int) -> None:
    """Check that enough samples are requested to estimate a covariance.

    :param n_samples: Number of Monte Carlo samples requested.
    :raises ValueError: If fewer than two samples are requested: ``rvs``
        squeezes a single sample to one dimension and ``np.cov`` cannot
        estimate a covariance from one sample.
    """
    if n_samples < 2:
        raise ValueError(
            f"n_samples must be at least 2 to estimate a covariance, got {n_samples}."
        )


def dft(
    data: sc.DataArray,
    coord: str,
    n_samples: int = 5_000,
    random_state: None | int | np.random.Generator = None,
    diag_tol: float = 1e-12,
) -> sc.DataGroup[sc.DataArray]:
    """
    Perform a numerical discrete Fourier transform.

    Examples
    --------
    >>> import scipp as sc
    >>> from fourierror.numerical import dft
    >>> data = sc.DataArray(
    ...     data=sc.arange("time", 1.0, 5.0, 1.0),
    ...     coords={"time": sc.arange("time", 0.0, 4.0, 1.0, unit="s")},
    ... )
    >>> data.variances = [0.1] * 4
    >>> result = dft(data, coord="time", n_samples=10, random_state=0)
    >>> sorted(result.keys())
    ['imag', 'real']

    :param data: A one-dimensional scipp DataArray with variances, holding the
        data to be Fourier transformed. Its variances are taken as
        uncorrelated, unless it is a
        :class:`~fourierror.data_array.CovDataArray`, whose full covariance is
        used.
    :param coord: The coordinate to compute the Fourier transform over.
        It must be evenly spaced; a ``TypeError`` is raised otherwise.
    :param n_samples: Number of samples to use to obtain numerical solution.
        Optional, defaults to 5000. Must be at least 2.
    :param random_state: Seed or generator passed to the random sampler, to
        enable reproducibility. Optional, defaults to ``None``.
    :param diag_tol: Tolerance used to decide if the output covariance
        matrices are diagonal. Optional, defaults to 1e-12.

    :raises ValueError: If ``data`` is not one-dimensional, has no variances and
        is not a ``CovDataArray``, if ``coord`` is not a coordinate along the
        dimension of ``data``, or if ``n_samples`` is less than 2.
    :returns: A scipp DataGroup with ``real`` and ``imag`` entries holding the
        sample mean and covariance of ``(2 / n) * numpy.fft.fft`` of the
        samples, on an ``omega`` axis of angular frequencies (see
        :func:`~fourierror.freq.frequencies`).
        Each entry is a :class:`~fourierror.data_array.CovDataArray` if its
        covariance is not diagonal, otherwise a plain ``scipp.DataArray``.
    """
    _validate_n_samples(n_samples)
    validate_input(data, coord)
    freq = frequencies(data, coord)

    mv_norm = _generate_mv_norm(data)

    dft_matrix = np.fft.fft(np.eye(data.values.size))

    f_samples = (2 / data.values.size) * (
        dft_matrix @ mv_norm.rvs(n_samples, random_state=random_state).T
    )

    return construct_output(
        f_samples.real.mean(1),
        f_samples.imag.mean(1),
        np.cov(f_samples.real),
        np.cov(f_samples.imag),
        freq,
        diag_tol=diag_tol,
        unit=data.unit,
    )


def fft(
    data: sc.DataArray,
    coord: str,
    n_samples: int = 5_000,
    random_state: None | int | np.random.Generator = None,
    diag_tol: float = 1e-12,
) -> sc.DataGroup[sc.DataArray]:
    """
    Perform a numerical fast Fourier transform.

    Examples
    --------
    >>> import scipp as sc
    >>> from fourierror.numerical import fft
    >>> data = sc.DataArray(
    ...     data=sc.arange("time", 1.0, 5.0, 1.0),
    ...     coords={"time": sc.arange("time", 0.0, 4.0, 1.0, unit="s")},
    ... )
    >>> data.variances = [0.1] * 4
    >>> result = fft(data, coord="time", n_samples=10, random_state=0)
    >>> sorted(result.keys())
    ['imag', 'real']

    :param data: A one-dimensional scipp DataArray with variances, holding the
        data to be Fourier transformed. Its variances are taken as
        uncorrelated, unless it is a
        :class:`~fourierror.data_array.CovDataArray`, whose full covariance is
        used.
    :param coord: The coordinate to compute the fast Fourier transform over.
        It must be evenly spaced; a ``TypeError`` is raised otherwise.
    :param n_samples: Number of samples to use to obtain numerical solution.
        Optional, defaults to 5000. Must be at least 2.
    :param random_state: Seed or generator passed to the random sampler, to
        enable reproducibility. Optional, defaults to ``None``.
    :param diag_tol: Tolerance used to decide if the output covariance
        matrices are diagonal. Optional, defaults to 1e-12.

    :raises ValueError: If ``data`` is not one-dimensional, has no variances and
        is not a ``CovDataArray``, if ``coord`` is not a coordinate along the
        dimension of ``data``, or if ``n_samples`` is less than 2.
    :returns: A scipp DataGroup with ``real`` and ``imag`` entries holding the
        sample mean and covariance of ``(2 / n) * numpy.fft.fft`` of the
        samples, on an ``omega`` axis of angular frequencies (see
        :func:`~fourierror.freq.frequencies`).
        Each entry is a :class:`~fourierror.data_array.CovDataArray` if its
        covariance is not diagonal, otherwise a plain ``scipp.DataArray``.

    .. note::
        The frequency axis is constructed directly with
        ``numpy.fft.fftfreq`` rather than via
        :func:`~fourierror.freq.frequencies`. This duplication of the
        frequency-axis logic is a deliberate design decision, not an
        oversight: the direct NumPy construction is intentional and should
        be kept as is.
    """
    _validate_n_samples(n_samples)
    validate_input(data, coord)
    if data.values.size < 2:
        raise ValueError(
            f"At least two points are required to compute the frequencies, got {data.values.size}."
        )
    d = data.coords[coord][1:] - data.coords[coord][:-1]
    if not sc.allclose(d, d[0]):
        raise TypeError("Values must be evenly spaced to compute a DFT.")

    mv_norm = _generate_mv_norm(data)

    f_samples = (2 / data.values.size) * np.fft.fft(
        mv_norm.rvs(n_samples, random_state=random_state)
    ).T

    freq_array = np.fft.fftfreq(data.values.size, d[0].value) * 2 * np.pi
    freq = sc.array(
        dims=["omega"], values=freq_array, unit=(1 / data.coords[coord]).unit
    )

    return construct_output(
        f_samples.real.mean(1),
        f_samples.imag.mean(1),
        np.cov(f_samples.real),
        np.cov(f_samples.imag),
        freq,
        diag_tol=diag_tol,
        unit=data.unit,
    )
