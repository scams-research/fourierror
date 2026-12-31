"""Analytical propagation of uncertainty through the discrete Fourier transform.

The covariance of the real and imaginary parts of the transform is computed
exactly by linear propagation, ``J C J^T``, where ``J`` is the (linear) DFT
matrix and ``C`` the covariance of the input.
"""

import numpy as np
import scipp as sc

from .data_array import CovDataArray
from .freq import frequencies
from .utility import construct_output, validate_input


def dft(
    data: sc.DataArray, coord: str, diag_tol: float = 1e-12
) -> sc.DataGroup[sc.DataArray]:
    """
    Perform a discrete Fourier transform with analytical uncertainty propagation.

    Examples
    --------
    >>> import scipp as sc
    >>> from fourierror.analytical import dft
    >>> data = sc.DataArray(
    ...     data=sc.arange("time", 1.0, 5.0, 1.0),
    ...     coords={"time": sc.arange("time", 0.0, 4.0, 1.0, unit="s")},
    ... )
    >>> data.variances = [0.1] * 4
    >>> result = dft(data, coord="time")
    >>> sorted(result.keys())
    ['imag', 'real']

    :param data: A one-dimensional scipp DataArray with variances, holding the
        data to be Fourier transformed. Its variances are taken as
        uncorrelated, unless it is a
        :class:`~fourierror.data_array.CovDataArray`, whose full covariance is
        used.
    :param coord: The coordinate to compute the Fourier transform over.
        It must be evenly spaced; a ``TypeError`` is raised otherwise.
    :param diag_tol: Tolerance used to decide if the output covariance
        matrices are diagonal. Optional, defaults to 1e-12.
    :raises ValueError: If ``data`` is not one-dimensional, has no variances and
        is not a ``CovDataArray``, or ``coord`` is not a coordinate along the
        dimension of ``data``.
    :returns: A scipp DataGroup with ``real`` and ``imag`` entries for the
        Fourier transformed result, ``(2 / n) * numpy.fft.fft(values)``, on an
        ``omega`` axis of angular frequencies (see
        :func:`~fourierror.freq.frequencies`).
        Each entry is a :class:`~fourierror.data_array.CovDataArray` if its
        covariance is not diagonal, otherwise a plain ``scipp.DataArray``.
    """
    validate_input(data, coord)
    freq = frequencies(data, coord)

    if isinstance(data, CovDataArray):
        cov = data._covariance_matrix()
    else:
        cov = np.diag(data.variances)

    theta = (
        -2
        * np.pi
        * (
            np.arange(data.values.size)[:, np.newaxis]
            * np.arange(data.values.size)[:, np.newaxis].T
        )
        / data.values.size
    )

    cos = (2 / data.values.size) * np.cos(theta)
    sin = (2 / data.values.size) * np.sin(theta)

    f = cos @ data.values + 1j * (sin @ data.values)

    var_real = cos @ cov @ cos.T
    var_imag = sin @ cov @ sin.T

    return construct_output(
        f.real, f.imag, var_real, var_imag, freq, diag_tol=diag_tol, unit=data.unit
    )


def fft(
    data: sc.DataArray, coord: str, diag_tol: float = 1e-12
) -> sc.DataGroup[sc.DataArray]:
    """
    Perform a fast Fourier transform with analytical uncertainty propagation.

    Equivalent to :func:`dft`, but uses FFTs for both the values and the
    covariance, so scales better with the number of points.

    Examples
    --------
    >>> import scipp as sc
    >>> from fourierror.analytical import fft
    >>> data = sc.DataArray(
    ...     data=sc.arange("time", 1.0, 5.0, 1.0),
    ...     coords={"time": sc.arange("time", 0.0, 4.0, 1.0, unit="s")},
    ... )
    >>> data.variances = [0.1] * 4
    >>> result = fft(data, coord="time")
    >>> sorted(result.keys())
    ['imag', 'real']

    :param data: A one-dimensional scipp DataArray with variances, holding the
        data to be Fourier transformed. Its variances are taken as
        uncorrelated, unless it is a
        :class:`~fourierror.data_array.CovDataArray`, whose full covariance is
        used.
    :param coord: The coordinate to compute the Fourier transform over.
        It must be evenly spaced; a ``TypeError`` is raised otherwise.
    :param diag_tol: Tolerance used to decide if the output covariance
        matrices are diagonal. Optional, defaults to 1e-12.
    :raises ValueError: If ``data`` is not one-dimensional, has no variances and
        is not a ``CovDataArray``, or ``coord`` is not a coordinate along the
        dimension of ``data``.
    :returns: A scipp DataGroup with ``real`` and ``imag`` entries for the
        Fourier transformed result, ``(2 / n) * numpy.fft.fft(values)``, on an
        ``omega`` axis of angular frequencies (see
        :func:`~fourierror.freq.frequencies`).
        Each entry is a :class:`~fourierror.data_array.CovDataArray` if its
        covariance is not diagonal, otherwise a plain ``scipp.DataArray``.
    """
    validate_input(data, coord)
    freq = frequencies(data, coord)

    if isinstance(data, CovDataArray):
        cov = data._covariance_matrix()
    else:
        cov = np.diag(data.variances)

    n = data.values.size

    f = np.fft.fft(data.values) * (2 / n)

    p = np.fft.fft2(cov)
    q = np.fft.fft(np.fft.ifft(cov, axis=1) * n, axis=0)

    scale = (2 / n) ** 2

    var_real = scale * (p.real + q.real) / 2
    var_imag = scale * (q.real - p.real) / 2

    return construct_output(
        f.real, f.imag, var_real, var_imag, freq, diag_tol=diag_tol, unit=data.unit
    )
