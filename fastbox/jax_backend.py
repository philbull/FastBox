"""JAX kernels for the Gaussian density, linear RSD, beam and power pipeline,
and for the gridded power spectrum predictions.

Prepare box-dependent inputs outside JAX transformations. Inside a transformed
function, pass those inputs as arrays and scalars, or supply them from a
differentiable cosmology model.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pyccl as ccl
from jax.ops import segment_sum

from .power import Power


class RSDInputs(NamedTuple):
    k_parallel: np.ndarray
    k_squared: np.ndarray
    growth_rate: float
    aH: float


class PowerBins(NamedTuple):
    centers: np.ndarray
    shell_ids: np.ndarray
    counts: np.ndarray


class PredictionInputs(NamedTuple):
    k: np.ndarray
    k_parallel_squared: np.ndarray
    k_perp_squared: np.ndarray
    cic_window: np.ndarray
    growth_rate: float
    aH: float
    comoving_distance: float
    bins: PowerBins


def prepare_rsd(box, redshift=None):
    """Prepare Fourier geometry and pyCCL background for the RSD kernel.

    ``redshift`` defaults to ``box.redshift``, as in
    ``CosmoBox.linear_rsd_density``.
    """
    a = box.scale_factor if redshift is None else 1.0 / (1.0 + redshift)
    H = 100.0 * box.cosmo["h"] * ccl.h_over_h0(box.cosmo, a)
    return RSDInputs(
        2.0 * np.pi * box.Kz / box.Lz,
        box.k**2,
        ccl.growth_rate(box.cosmo, a),
        a * H,
    )


def _power_bins(box, k):
    edges = Power(box)._power_bin_edges()
    shell_ids = np.digitize(np.ravel(k), edges)
    counts = np.bincount(shell_ids, minlength=edges.size + 1)
    return PowerBins(0.5 * (edges[1:] + edges[:-1]), shell_ids, counts)


def prepare_power_bins(box):
    """Prepare the same fixed Fourier shells as FastBox's power estimator."""
    return _power_bins(box, box.k)


def prepare_prediction(box):
    """Prepare the Fourier grid and pyCCL background for the predictions.

    Matches the grid, shells, growth rate, aH, comoving distance and
    cloud-in-cell window used by ``Power.predict_hi_power_spectrum``,
    ``predict_galaxy_power_spectrum`` and ``predict_cross_spectrum`` at
    ``box.redshift``.
    """
    spacing = (box.Lx / box.Nx, box.Ly / box.Ny, box.Lz / box.Nz)
    kx, ky, kz = (2.0 * np.pi * np.fft.fftfreq(n, d=d)
                  for n, d in zip((box.Nx, box.Ny, box.Nz), spacing))
    kx, ky, kz = kx[:, None, None], ky[None, :, None], kz[None, None, :]
    k_perp_squared = kx**2 + ky**2
    k_parallel_squared = kz**2
    k = np.sqrt(k_perp_squared + k_parallel_squared)
    # Discrete CIC kernel [1/8, 3/4, 1/8] per axis, as in
    # Power.get_discrete_window_correction (which returns its square).
    wx, wy, wz = (0.75 + 0.25 * np.cos(ki * d)
                  for ki, d in zip((kx, ky, kz), spacing))
    cic_window = wx * wy * wz
    a = box.scale_factor
    H = 100.0 * box.cosmo["h"] * ccl.h_over_h0(box.cosmo, a)
    return PredictionInputs(
        k, k_parallel_squared, k_perp_squared, cic_window,
        ccl.growth_rate(box.cosmo, a), a * H,
        ccl.comoving_radial_distance(box.cosmo, a), _power_bins(box, k),
    )


def gaussian_density(white_noise, pk, boxfactor):
    """Filter unit Gaussian voxel noise by P(k), in Mpc^3, on the FFT grid.

    Supply a real draw from ``jax.random.normal`` or a fixed noise field.
    Use P(0) = 0 for a zero-mean density contrast. Zero-power modes have
    zero gradients by convention. ``pk`` must take the same value at k and
    -k (true for any function of |k|, e.g. ``CosmoBox.matter_power_grid``);
    otherwise the field is not real and the imaginary part is discarded.

    The field has the same statistics as ``CosmoBox.realise_density``, but
    the two draw their random numbers differently, so no seed reproduces a
    NumPy realisation here.
    """
    white_noise = jnp.asarray(white_noise)
    pk = jnp.asarray(pk)
    nonzero_power = pk != 0.0
    safe_pk = jnp.where(nonzero_power, pk, 1.0)
    amplitude = jnp.where(
        nonzero_power, jnp.sqrt(safe_pk * (boxfactor / white_noise.size)), 0.0
    )
    return jnp.fft.ifftn(jnp.fft.fftn(white_noise) * amplitude).real


def linear_rsd_density(field, rsd, bias=1.0, sigma_v=0.0, fog_model="lorentzian"):
    """Apply linear Kaiser RSD and FoG damping. Keep the model name static.

    Only ``sigma_v**2`` enters, so a negative value acts like its absolute
    value and the gradient is smooth through zero.
    """
    nonzero = rsd.k_squared > 0.0
    safe_k_squared = jnp.where(nonzero, rsd.k_squared, 1.0)
    mu_squared = jnp.where(nonzero, rsd.k_parallel**2 / safe_k_squared, 0.0)
    x = rsd.k_parallel * (sigma_v / rsd.aH)
    fog_model = fog_model.lower()
    if fog_model == "lorentzian":
        damping = 1.0 / jnp.sqrt(1.0 + x**2)
    elif fog_model == "gaussian":
        damping = jnp.exp(-0.5 * x**2)
    elif fog_model == "none":
        damping = 1.0
    else:
        raise ValueError("fog_model must be 'lorentzian', 'gaussian' or 'none'")
    transfer = (bias + rsd.growth_rate * mu_squared) * damping
    return jnp.fft.ifftn(jnp.fft.fftn(field) * transfer).real


def lognormal(field):
    """JAX version of ``CosmoBox.lognormal``: exp(field), normalised to unit
    mean over the box, minus 1."""
    exp_field = jnp.exp(field)
    return exp_field / jnp.mean(exp_field) - 1.0


def generate_hi_mock(white_noise, pk, boxfactor, rsd, bias, Tb, sigma_nl=120.0,
                     fog_model="gaussian"):
    """JAX version of ``tracers.generate_hi_mock`` for a given white-noise field.

    Gaussian density (``gaussian_density``), times the HI bias, log-normal
    transform, linear RSD with FoG damping (``linear_rsd_density`` with unit
    bias), then the brightness temperature ``Tb * (1 + delta)``. The NumPy
    version takes its bias and Tb from ``HITracer`` (``bias_HI()`` and
    ``signal_amplitude()``), which also accept JAX values. ``rsd`` comes
    from ``prepare_rsd``.
    """
    matter = gaussian_density(white_noise, pk, boxfactor)
    delta = linear_rsd_density(lognormal(bias * matter), rsd, bias=1.0,
                               sigma_v=sigma_nl, fog_model=fog_model)
    return Tb * (1.0 + delta)


def convolve_gaussian_beam(field, ang_x, ang_y, sigma_deg):
    """Apply the periodic Gaussian beam on the two transverse axes.

    ``ang_x`` and ``ang_y`` are the pixel coordinates from
    ``box.pixel_array()``. As in ``BeamModel.kernel_offsets``, the kernel is
    sampled at offsets from pixel (Nx//2, Ny//2), which are whole numbers of
    pixels, so the beam does not shift the field on even-length axes.
    """
    ang_x, ang_y = jnp.asarray(ang_x), jnp.asarray(ang_y)
    ang_x = ang_x - ang_x[ang_x.size // 2]
    ang_y = ang_y - ang_y[ang_y.size // 2]
    radius_squared = ang_x[:, None]**2 + ang_y[None, :]**2
    beam = jnp.exp(-0.5 * radius_squared / sigma_deg**2)
    beam /= jnp.sum(beam)
    axes = (0, 1)
    beam_k = jnp.fft.fft2(jnp.fft.ifftshift(beam, axes=axes), axes=axes)
    field_k = jnp.fft.fft2(field, axes=axes)
    return jnp.fft.ifft2(field_k * beam_k[:, :, None], axes=axes).real


def estimate_power_spectrum(field, bins, boxfactor, field2=None, w1=None, w2=None):
    """Return bin centers, weighted auto-/cross-power and standard errors.

    Weights use the same mean-product normalisation as the NumPy estimator.
    Empty bins return NaN. Shell membership is fixed during differentiation.
    As in ``Power.estimate_weighted_power_spectrum``, the error is the
    standard deviation of the mode powers over sqrt(N). This counts k and -k
    as independent although they are conjugate for a real field, so it is
    about sqrt(2) smaller than the scatter across realisations.
    """
    weight1 = 1.0 if w1 is None else jnp.asarray(w1)
    modes = jnp.fft.fftn(field * weight1)
    if field2 is None:
        other_modes = modes
        weight2 = weight1
    else:
        weight2 = 1.0 if w2 is None else jnp.asarray(w2)
        other_modes = jnp.fft.fftn(field2 * weight2)
    mode_power = (modes * jnp.conj(other_modes)).real.ravel()
    mode_power /= boxfactor * jnp.mean(weight1 * weight2)

    return _shell_average(mode_power, bins)


def _shell_average(values, bins):
    """Mean of ``values`` over each shell and the standard error std/sqrt(N).

    Empty shells return NaN. Shells where all values agree have zero error
    and zero error gradient.
    """
    values = jnp.ravel(values)
    counts = jnp.asarray(bins.counts)
    safe_counts = jnp.maximum(counts, 1)
    means = segment_sum(values, bins.shell_ids, num_segments=counts.size) / safe_counts
    residuals = values - means[bins.shell_ids]
    squared_residuals = segment_sum(
        residuals**2, bins.shell_ids, num_segments=counts.size
    )
    nonzero_variance = squared_residuals != 0.0
    # Avoid differentiating sqrt at zero when all values in a shell agree.
    safe_variance = jnp.where(nonzero_variance, squared_residuals, 1.0)
    errors = jnp.where(nonzero_variance, jnp.sqrt(safe_variance) / safe_counts, 0.0)
    populated = counts[1:-1] > 0
    return (
        jnp.asarray(bins.centers),
        jnp.where(populated, means[1:-1], jnp.nan),
        jnp.where(populated, errors[1:-1], jnp.nan),
    )


def _tracer_amplitude(inputs, bias, rsd, sigma_nl, fog_model, amplitude=1.0,
                      sigdeg=0.0, MAS=None):
    """Per-mode amplitude of a tracer: an auto-spectrum is its square times
    P(k), and a cross-spectrum the product of two tracers' amplitudes.

    Only ``sigma_nl**2`` and ``sigdeg**2`` enter. Keep ``rsd``,
    ``fog_model`` and ``MAS`` static.
    """
    if rsd:
        k_squared = inputs.k**2
        nonzero = k_squared > 0.0
        safe_k_squared = jnp.where(nonzero, k_squared, 1.0)
        mu_squared = jnp.where(nonzero, inputs.k_parallel_squared / safe_k_squared, 0.0)
        x_squared = inputs.k_parallel_squared * (sigma_nl / inputs.aH)**2
        fog_model = "none" if fog_model is None else fog_model.lower()
        if fog_model == "lorentzian":
            damping = 1.0 / jnp.sqrt(1.0 + x_squared)
        elif fog_model == "gaussian":
            damping = jnp.exp(-0.5 * x_squared)
        elif fog_model == "none":
            damping = 1.0
        else:
            raise ValueError("fog_model must be 'lorentzian', 'gaussian', 'none' or None")
        transfer = (bias + inputs.growth_rate * mu_squared) * damping
    else:
        transfer = bias * jnp.ones_like(inputs.k)
    beam_scale = jnp.deg2rad(sigdeg) * inputs.comoving_distance
    transfer = transfer * amplitude * jnp.exp(-0.5 * inputs.k_perp_squared * beam_scale**2)
    if MAS is None or MAS.upper() == "NGP":
        return transfer
    if MAS.upper() == "CIC":
        return transfer * inputs.cic_window
    raise ValueError(f"Unsupported MAS: '{MAS}'. Must be 'NGP', 'CIC' or None.")


def _gridded_prediction(km, pkm, inputs, amplitude1, amplitude2):
    pk = jnp.interp(jnp.ravel(inputs.k), jnp.asarray(km), jnp.asarray(pkm))
    return _shell_average(pk * jnp.ravel(amplitude1 * amplitude2), inputs.bins)


def predict_hi_power_spectrum(km, pkm, inputs, bias, Tb, sigdeg, rsd=True,
                              sigma_nl=120.0, fog_model="lorentzian"):
    """JAX version of ``Power.predict_hi_power_spectrum``.

    ``inputs`` comes from ``prepare_prediction``. Returns bin centres, the
    shell-averaged model and its spread within each shell over sqrt(N).
    """
    amplitude = _tracer_amplitude(inputs, bias, rsd, sigma_nl, fog_model,
                                  amplitude=Tb, sigdeg=sigdeg)
    return _gridded_prediction(km, pkm, inputs, amplitude, amplitude)


def predict_galaxy_power_spectrum(km, pkm, inputs, bias, MAS="NGP", rsd=True,
                                  sigma_nl=120.0, fog_model="lorentzian"):
    """JAX version of ``Power.predict_galaxy_power_spectrum``."""
    amplitude = _tracer_amplitude(inputs, bias, rsd, sigma_nl, fog_model, MAS=MAS)
    return _gridded_prediction(km, pkm, inputs, amplitude, amplitude)


def predict_cross_spectrum(km, pkm, inputs, bias_HI, bias_gal, Tb, sigdeg,
                           MAS="NGP", rsd=True, sigma_nl=120.0,
                           fog_model="lorentzian"):
    """JAX version of ``Power.predict_cross_spectrum``: one power each of
    the beam (HI) and the mass-assignment window (galaxies)."""
    hi = _tracer_amplitude(inputs, bias_HI, rsd, sigma_nl, fog_model,
                           amplitude=Tb, sigdeg=sigdeg)
    galaxies = _tracer_amplitude(inputs, bias_gal, rsd, sigma_nl, fog_model, MAS=MAS)
    return _gridded_prediction(km, pkm, inputs, hi, galaxies)


def predict_matter_power_spectrum(k, pk, growth_rate, aH, sigma_nl=0.0, n_mu=200):
    """Redshift-space matter power, averaged over mu in [0, 1].

    JAX version of the ``rsd=True`` branch of
    ``Power.predict_matter_power_spectrum``: Kaiser factor (1 + f mu^2)^2
    and Gaussian FoG damping exp(-(k mu sigma_nl / aH)^2). Supply ``pk``
    (e.g. from pyCCL, outside JAX transformations) and the background
    values from ``prepare_rsd``. Only ``sigma_nl**2`` enters.
    """
    mu = jnp.linspace(0.0, 1.0, n_mu)
    k, pk = jnp.asarray(k)[:, None], jnp.asarray(pk)[:, None]
    kaiser = (1.0 + growth_rate * mu**2)**2
    damping = jnp.exp(-(k * mu * sigma_nl / aH)**2)
    return jnp.trapezoid(pk * kaiser * damping, x=mu, axis=1)
