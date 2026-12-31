"""The frequency axis of a discrete Fourier transform."""

from typing import cast

import scipp as sc
from numpy import pi


def frequencies(data: sc.DataArray, coord: str) -> sc.Variable:
    """
    Generate the DFT frequencies.

    :param data: A scipp DataArray for which frequencies should be found.
    :param coord: The coordinate over which the frequencies should be found.

    :returns: Angular DFT frequencies, ``2 * pi * fftfreq(n, d)``, as a scipp
        Variable with dimension ``omega`` and the reciprocal unit of ``coord``.
    :raises TypeError: If the coordinate is not evenly spaced.
    :raises ValueError: If ``data`` has fewer than two points.

    .. note::
        :func:`~fourierror.numerical.fft` deliberately constructs its
        frequency axis directly with ``numpy.fft.fftfreq`` instead of
        calling this function; see its docstring.
    """

    if data.values.size < 2:
        raise ValueError(
            f"At least two points are required to compute the frequencies, got {data.values.size}."
        )
    d = data.coords[coord][1:] - data.coords[coord][:-1]
    if not sc.allclose(d, d[0]):
        raise TypeError("Values must be evenly spaced to compute a DFT.")
    val = 1.0 / (data.values.size * d[0])
    N = (data.values.size - 1) // 2 + 1
    p1 = sc.arange(dim="omega", start=0, stop=N, step=1)
    p2 = sc.arange(dim="omega", start=-(data.values.size // 2), stop=0, step=1)
    results = sc.concat([p1, p2], dim="omega")
    return cast(sc.Variable, results * val * 2 * pi)
