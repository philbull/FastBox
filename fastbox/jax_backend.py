"""JAX kernels for the Gaussian density, linear RSD, beam and power pipeline,
and for the gridded power spectrum predictions.

Prepare box-dependent inputs outside JAX transformations. Inside a transformed
function, pass those inputs as arrays and scalars, or supply them from a
differentiable cosmology model.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pyccl as ccl
from jax.ops import segment_sum
from jax.scipy.special import gammaln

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


class FourierInputs(NamedTuple):
    k: np.ndarray
    k_vector: tuple
    velocity_kernel: tuple
    growth_rate: float
    aH: float
    h: float


class NoiseInputs(NamedTuple):
    frequency: np.ndarray
    channel_width: float
    pixel_solid_angle: float


class ForegroundInputs(NamedTuple):
    ell_scaled: np.ndarray
    dft_norm: float
    pixel_width_deg: tuple
    frequency: np.ndarray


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


def prepare_fourier(box, redshift=None):
    """Prepare the Fourier grid and background for the velocity, potential,
    smoothing and transfer-function kernels.

    ``redshift`` defaults to ``box.redshift``, as in
    ``CosmoBox.realise_velocity``. ``velocity_kernel`` holds i k_j / k^2 for
    each axis, zero at k = 0 and, on even-length axes, on the Nyquist plane
    (where ``realise_velocity`` sets the mode to zero to keep the field real).
    """
    a = box.scale_factor if redshift is None else 1.0 / (1.0 + redshift)
    H = 100.0 * box.cosmo["h"] * ccl.h_over_h0(box.cosmo, a)
    k_vector = tuple(2.0 * np.pi * K / L for K, L in
                     ((box.Kx, box.Lx), (box.Ky, box.Ly), (box.Kz, box.Lz)))
    k_squared = box.k**2
    safe_k_squared = np.where(k_squared > 0.0, k_squared, 1.0)
    kernels = []
    for K, N, k_j in zip((box.Kx, box.Ky, box.Kz), (box.Nx, box.Ny, box.Nz), k_vector):
        kernel = np.where(k_squared > 0.0, 1j * k_j / safe_k_squared, 0.0)
        if N % 2 == 0:
            kernel = np.where(K == K.min(), 0.0, kernel)
        kernels.append(kernel)
    return FourierInputs(box.k, k_vector, tuple(kernels),
                         ccl.growth_rate(box.cosmo, a), a * H, box.cosmo["h"])


def prepare_noise(box, redshift=None):
    """Prepare the frequencies (MHz), channel width (MHz) and pixel solid
    angle (deg^2) for ``realise_radiometer_noise``.

    The solid angle is dtheta_x * dtheta_y, as in philbull/FastBox#23; on
    ``main``, ``NoiseModel`` uses dtheta_x**2, which differs for
    non-square pixels.
    """
    frequency = box.freq_array(redshift=redshift)
    ang_x, ang_y = box.pixel_array(redshift=redshift)
    return NoiseInputs(frequency, abs(frequency[1] - frequency[0]),
                       (ang_x[1] - ang_x[0]) * (ang_y[1] - ang_y[0]))


def prepare_foreground(box, redshift=None):
    """Prepare the angular grid and frequencies for the ``ForegroundModel``
    functions: the scaled multipole ell/1000 of each transverse mode, the
    2D DFT normalisation, the pixel widths (deg) and the frequencies (MHz).
    """
    if redshift is None:
        redshift = box.redshift
    r = ccl.comoving_angular_distance(box.cosmo, 1.0 / (1.0 + redshift))
    k_perp = 2.0 * np.pi * np.sqrt((box.Kx[:, :, 0] / box.Lx)**2
                                   + (box.Ky[:, :, 0] / box.Ly)**2)
    ang_x, ang_y = box.pixel_array(redshift=redshift)
    widths = (float(np.median(np.abs(np.diff(ang_x)))),
              float(np.median(np.abs(np.diff(ang_y)))))
    return ForegroundInputs(0.5 * k_perp * r / 1000.0,
                            (box.Nx * box.Ny)**2 / (box.Lx * box.Ly),
                            widths, box.freq_array(redshift=redshift))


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


def realise_velocity(field, inputs):
    """JAX version of ``CosmoBox.realise_velocity`` for a real-space field.

    Returns the Fourier-space velocity components (v_x, v_y, v_z) in km/s,
    v(k) = i a H f delta(k) k / k^2, without the DFT prefactor:
    ``jnp.fft.ifftn(v_j).real`` gives the real-space component. ``inputs``
    comes from ``prepare_fourier``; its ``growth_rate`` and ``aH`` can be
    replaced by values from a differentiable cosmology.
    """
    delta_k = jnp.fft.fftn(field)
    factor = inputs.growth_rate * inputs.aH
    return tuple(factor * delta_k * kernel for kernel in inputs.velocity_kernel)


def realise_potential(field, inputs):
    """JAX version of ``CosmoBox.realise_potential``: delta(k) / k^2, zero at
    k = 0, in Fourier space.

    Like the NumPy method, this does not apply the Poisson prefactor
    (3/2 Omega_m H0^2 / a) that its docstring describes.
    """
    k_squared = jnp.asarray(inputs.k)**2
    nonzero = k_squared > 0.0
    delta_k = jnp.fft.fftn(field)
    return jnp.where(nonzero, delta_k / jnp.where(nonzero, k_squared, 1.0), 0.0)


def _tophat_window(x):
    """Fourier transform of a top-hat, 3 (sin x - x cos x) / x^3, with its
    limit 1 - x^2/10 near x = 0 (so W(0) = 1 and the gradient is finite)."""
    small = jnp.abs(x) < 1e-3
    safe_x = jnp.where(small, 1.0, x)
    exact = 3.0 * (jnp.sin(safe_x) - safe_x * jnp.cos(safe_x)) / safe_x**3
    return jnp.where(small, 1.0 - x**2 / 10.0, exact)


def smooth_field(field_k, inputs, R):
    """JAX version of ``CosmoBox.smooth_field``: smooth a Fourier-space field
    with a top-hat of radius ``R`` in Mpc/h and return the inverse FFT
    (complex, as in NumPy).

    Unlike the NumPy method, which sets the k = 0 mode to zero (the window is
    0/0 there), this keeps it (W(0) = 1), so the mean of the field is
    preserved. The two agree for zero-mean fields such as density contrasts.
    """
    window = _tophat_window(jnp.asarray(inputs.k) * (R / inputs.h))
    return jnp.fft.ifftn(jnp.asarray(field_k) * window)


def apply_transfer_fn(field_k, inputs, transfer_fn):
    """JAX version of ``CosmoBox.apply_transfer_fn``: multiply a Fourier-space
    field by ``transfer_fn(k_perp, k_par)`` and return the inverse FFT
    (complex, as in NumPy).

    Non-finite values of the product are set to zero, as in NumPy, but for
    finite gradients ``transfer_fn`` should itself be finite everywhere
    (use a safe denominator at k = 0).
    """
    kx, ky, kz = inputs.k_vector
    k_perp = jnp.sqrt(jnp.asarray(kx)**2 + jnp.asarray(ky)**2)
    product = jnp.asarray(field_k) * transfer_fn(k_perp, jnp.asarray(kz))
    return jnp.fft.ifftn(jnp.nan_to_num(product))


def realise_radiometer_noise(white_noise, inputs, Tinst, tp, fov, Ndish):
    """JAX version of ``NoiseModel.realise_radiometer_noise``, in mK.

    ``white_noise`` holds unit normal draws on the box grid; ``inputs``
    comes from ``prepare_noise``. ``Tinst`` in K, ``tp`` (time per
    pointing) in hours, ``fov`` in deg^2, ``Ndish`` dishes. The sky
    temperature is 60 K (nu / 300 MHz)^-2.5, as in NumPy.
    """
    frequency = jnp.asarray(inputs.frequency)
    t_pixel = tp * 3600.0 * inputs.pixel_solid_angle / fov
    T_sys = Tinst * 1e3 + 60e3 * (frequency / 300.0)**(-2.5)
    sigma = T_sys / jnp.sqrt(Ndish * t_pixel * inputs.channel_width * 1e6)
    return jnp.asarray(white_noise) * sigma


def hitmap_thermal_noise(white_noise, hits, mask, frequency, t_sample_s=2.0):
    """JAX version of ``meerklass.hitmap_thermal_noise``, in mK.

    ``white_noise`` holds unit normal draws with the shape of ``hits``; for
    the same numbers as the NumPy function with ``seed``, use
    ``numpy.random.default_rng(seed).standard_normal(hits.shape)``. Voxels
    with no hits or outside ``mask`` are zero.
    """
    hits = jnp.asarray(hits, dtype=float)
    frequency = jnp.asarray(frequency)
    valid = (hits > 0.0) & jnp.asarray(mask, dtype=bool)[..., None]
    delta_nu_hz = jnp.abs(jnp.mean(jnp.diff(frequency))) * 1e6
    nu_ghz = frequency / 1000.0
    T_sys_K = (7.5 + 10.0 * (nu_ghz - 0.75)**2 + 3.0 + 2.725
               + 25.0 * (408.0 / frequency)**2.75)
    t_p_s = jnp.where(valid, hits * t_sample_s, 1.0)
    sigma_mK = 1e3 * T_sys_K / jnp.sqrt(2.0 * delta_nu_hz * t_p_s)
    return jnp.where(valid, jnp.asarray(white_noise) * sigma_mK, 0.0)


def angular_bandpass_filter(field, kmin, kmax, d=1.0):
    """JAX version of ``filters.angular_bandpass_filter``.

    Keeps the transverse modes with ``kmin <= |k_perp| < kmax`` (units of
    ``numpy.fft.fftfreq`` with pixel width ``d``) in every frequency
    channel. Differentiable with respect to the field; the band edges are
    a hard cut, so their gradient is zero. Returns a real array for real
    input (NumPy returns a complex array whose imaginary part is rounding
    error), complex otherwise.
    """
    field = jnp.asarray(field)
    kx = np.fft.fftfreq(field.shape[0], d=d)
    ky = np.fft.fftfreq(field.shape[1], d=d)
    k_perp = np.sqrt(kx[:, None]**2 + ky[None, :]**2)
    keep = (k_perp >= kmin) & (k_perp < kmax)
    filtered = jnp.fft.ifftn(jnp.where(keep[..., None],
                                       jnp.fft.fftn(field, axes=(0, 1)), 0.0),
                             axes=(0, 1))
    return filtered if jnp.iscomplexobj(field) else filtered.real


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def leading_projector(covariance, nmodes):
    """Projector onto the ``nmodes`` largest-eigenvalue eigenvectors of a
    symmetric matrix, U U^T.

    The gradient is that of the subspace, which only involves the gaps
    between retained and discarded eigenvalues. Differentiating
    ``jnp.linalg.eigh`` directly also differentiates the individual
    eigenvectors, which are not unique when retained eigenvalues are equal,
    and then gives wrong gradients (silently; nearly equal eigenvalues lose
    precision). Here degenerate retained or discarded eigenvalues are fine;
    the gradient is infinite only when the ``nmodes``-th and
    ``nmodes+1``-th eigenvalues are equal, where the projector itself jumps.
    """
    _, vectors = jnp.linalg.eigh(covariance)
    kept = vectors[:, vectors.shape[1] - nmodes:]
    return kept @ kept.T


@leading_projector.defjvp
def _leading_projector_jvp(nmodes, primals, tangents):
    (covariance,), (d_covariance,) = primals, tangents
    values, vectors = jnp.linalg.eigh(covariance)
    split = vectors.shape[1] - nmodes
    dropped, kept = vectors[:, :split], vectors[:, split:]
    gap = values[split:][None, :] - values[:split][:, None]
    d_symmetric = 0.5 * (d_covariance + d_covariance.T)
    mixing = (dropped.T @ d_symmetric @ kept) / gap
    d_projector = dropped @ mixing @ kept.T
    return kept @ kept.T, d_projector + d_projector.T


def pca_filter(field, nmodes):
    """JAX version of ``filters.pca_filter`` (cleaned field only).

    Subtracts the mean spectrum, then removes the ``nmodes`` largest
    eigenmodes of the frequency-frequency covariance. ``nmodes`` must be a
    static integer. The gradient uses ``leading_projector``; it is
    well defined while the ``nmodes``-th eigenvalue is separated from the
    next one. Not ported: ``fit_powerlaw`` (a ``curve_fit`` fit) and
    ``return_filter`` (eigenvector signs are arbitrary, so the operator and
    amplitudes are not unique; use ``leading_projector`` instead).
    """
    field = jnp.asarray(field)
    data = field.reshape((-1, field.shape[-1])).T
    resid = data - jnp.mean(data, axis=1, keepdims=True)
    covariance = resid @ resid.T / (resid.shape[1] - 1)
    cleaned = resid - leading_projector(covariance, nmodes) @ resid
    return cleaned.T.reshape(field.shape)


def pca_masked_weighted(nmodes, cube_mK, mask_xy, hits_xyz):
    """JAX version of ``meerklass.pca_masked_weighted`` (cleaned cube only).

    Pixels that are masked, have no hits or contain a non-finite value are
    left out of the weighted covariance and set to zero in the output, as
    in NumPy; they are handled with weights rather than by indexing, so the
    function can be jit-compiled with a traced mask. NumPy's error for
    fewer than two usable pixels is not raised. ``nmodes`` must be static.
    Not ported: ``return_modes`` (see ``pca_filter``).
    """
    cube = jnp.asarray(cube_mK, dtype=float)
    hits = jnp.asarray(hits_xyz, dtype=float)
    weights_xy = jnp.mean(hits, axis=-1)
    usable = (jnp.asarray(mask_xy, dtype=bool)
              & jnp.all(jnp.isfinite(cube), axis=-1) & (weights_xy > 0.0)).ravel()
    n_usable = jnp.sum(usable)
    w = jnp.where(usable, weights_xy.ravel(), 0.0)
    w = w / (jnp.sum(w) / n_usable)

    X = jnp.where(usable[None, :], cube.reshape(-1, cube.shape[-1]).T, 0.0)
    X_weighted = X * w[None, :]
    covariance = X_weighted @ X_weighted.T / (n_usable - 1)
    covariance = 0.5 * (covariance + covariance.T)
    if nmodes == 0:
        cleaned = X
    else:
        cleaned = X - leading_projector(covariance, nmodes) @ X
    return cleaned.T.reshape(cube.shape)


def pca_transfer_function(data_cube, cleaned_cube, mocks, nmodes, bins, boxfactor):
    """JAX version of ``filters.pca_transfer_function``.

    ``mocks`` is an array of mock signal cubes, shape (nmocks, Nx, Ny, Nz),
    in place of NumPy's ``mock_fn``; ``bins`` comes from
    ``prepare_power_bins``. Returns the per-mock transfer functions and
    their mean, as in NumPy:
    T(k) = P(X_m_clean - X_clean, X_m) / P(X_m, X_m).
    """
    def one(mock):
        injected = pca_filter(data_cube + mock, nmodes) - cleaned_cube
        _, cross, _ = estimate_power_spectrum(injected, bins, boxfactor, field2=mock)
        _, auto, _ = estimate_power_spectrum(mock, bins, boxfactor)
        return cross / auto

    per_mock = jax.lax.map(one, jnp.asarray(mocks))
    return per_mock, jnp.mean(per_mock, axis=0)


def _periodic_gaussian_filter(field, sigma_pixels, truncate=4.0):
    """``scipy.ndimage.gaussian_filter(field, sigma, mode='wrap')`` on the
    first two axes, differentiable with respect to ``sigma``.

    Uses scipy's kernel (sampled Gaussian truncated at
    ``int(truncate * sigma + 0.5)`` pixels, normalised to unit sum),
    wrapped onto the periodic grid and applied by FFT. The kernel is
    evaluated out to 4 grid lengths, so it matches scipy for sigma up to
    one grid length; wider kernels are cut there (the field is then
    nearly uniform anyway). A zero sigma leaves the axis unchanged.
    """
    for axis, sigma in enumerate(sigma_pixels):
        n = field.shape[axis]
        offsets = np.arange(-4 * n, 4 * n + 1)
        radius = jnp.floor(truncate * sigma + 0.5)
        safe_sigma = jnp.where(sigma > 0.0, sigma, 1.0)
        weights = jnp.where(np.abs(offsets) <= radius,
                            jnp.exp(-0.5 * (offsets / safe_sigma)**2), 0.0)
        kernel = segment_sum(weights / jnp.sum(weights), offsets % n, num_segments=n)
        shape = [1] * field.ndim
        shape[axis] = n
        field = jnp.fft.ifft(jnp.fft.fft(field, axis=axis)
                             * jnp.fft.fft(kernel).reshape(shape), axis=axis).real
    return field


def realise_foreground_amp(white_noise_re, white_noise_im, inputs, amp, beta,
                           monopole, smoothing_scale=None):
    """JAX version of ``ForegroundModel.realise_foreground_amp``.

    ``white_noise_re`` and ``white_noise_im`` are unit normal draws on the
    transverse grid (NumPy draws the real parts, then the imaginary parts);
    ``inputs`` comes from ``prepare_foreground``. Angular power spectrum
    C(ell) = amp (ell/1000)^beta without the ell = 0 mode, plus
    ``monopole``, optionally smoothed by a periodic Gaussian of
    ``smoothing_scale`` degrees. Differentiable with respect to amp, beta,
    monopole and smoothing_scale.
    """
    ell = jnp.asarray(inputs.ell_scaled)
    nonzero = ell > 0.0
    safe_ell = jnp.where(nonzero, ell, 1.0)
    amplitude = jnp.where(nonzero, jnp.sqrt(amp * inputs.dft_norm) * safe_ell**(0.5 * beta), 0.0)
    fg_k = (jnp.asarray(white_noise_re) + 1j * jnp.asarray(white_noise_im)) * amplitude
    fg_x = jnp.fft.ifftn(fg_k).real + monopole
    if smoothing_scale is not None:
        fg_x = _periodic_gaussian_filter(
            fg_x, [smoothing_scale / width for width in inputs.pixel_width_deg])
    return fg_x


def realise_spectral_index(white_noise, inputs, mean_spec_idx, std_spec_idx,
                           smoothing_scale):
    """JAX version of ``ForegroundModel.realise_spectral_index``.

    ``white_noise`` holds unit normal draws on the transverse grid. The
    map mean + std * white_noise is smoothed by a periodic Gaussian of
    ``smoothing_scale`` degrees, as in NumPy.
    """
    alpha = mean_spec_idx + std_spec_idx * jnp.asarray(white_noise)
    return _periodic_gaussian_filter(
        alpha, [smoothing_scale / width for width in inputs.pixel_width_deg])


def construct_foreground_cube(amps, spectral_idx, frequency, freq_ref=130.0):
    """JAX version of ``ForegroundModel.construct_cube``.

    ``amps`` is a 2D amplitude map; ``spectral_idx`` a 2D map or a scalar
    (the NumPy method needs a Python float for a scalar, so it cannot be
    differentiated there); ``frequency`` in MHz, e.g.
    ``prepare_foreground(box).frequency``.
    """
    ratio = jnp.asarray(frequency) / freq_ref
    return jnp.asarray(amps)[..., None] * ratio**jnp.asarray(spectral_idx)[..., None]


def _cell_index(coordinate, length, n):
    """Index of the cell containing each coordinate on a periodic axis."""
    index = jnp.floor(jnp.mod(coordinate, length) / (length / n)).astype(int)
    return jnp.clip(index, 0, n - 1)


def assign_to_mesh(positions, box_size, shape, method="CIC", weights=None,
                   overdensity=False):
    """JAX version of the mass assignment in ``GalaxyTracer.generate_mesh``
    (``_assign_ngp`` / ``_assign_cic``), for given positions.

    ``positions`` has shape (N, 3) in Mpc, wrapped periodically into
    ``box_size`` (Lx, Ly, Lz); ``shape`` is the static grid shape
    (Nx, Ny, Nz). ``weights`` optionally weights each object (default 1).
    CIC is differentiable with respect to positions and weights; NGP only
    with respect to weights (its cell index is piecewise constant).
    With ``overdensity=True`` returns counts / mean - 1.
    """
    method = method.upper()
    if method not in ("NGP", "CIC"):
        raise ValueError(f"Mass assignment method '{method}' not recognised. Use 'NGP' or 'CIC'.")
    pos = jnp.asarray(positions)
    mass = jnp.ones(pos.shape[0]) if weights is None else jnp.asarray(weights)
    n_cells = int(np.prod(shape))
    strides = (shape[1] * shape[2], shape[2], 1)

    if method == "NGP":
        flat = sum(_cell_index(pos[:, i], box_size[i], shape[i]) * strides[i]
                   for i in range(3))
        grid = segment_sum(mass, flat, num_segments=n_cells)
    else:
        lower, upper, fractions = [], [], []
        for i in range(3):
            u = jnp.mod(pos[:, i] / (box_size[i] / shape[i]) - 0.5, shape[i])
            i0 = jnp.floor(u)
            fractions.append(u - i0)
            lower.append(i0.astype(int) % shape[i])
            upper.append((i0.astype(int) + 1) % shape[i])
        grid = jnp.zeros(n_cells)
        for corner in np.ndindex(2, 2, 2):
            flat = sum((upper[i] if c else lower[i]) * strides[i]
                       for i, c in enumerate(corner))
            weight = mass
            for i, c in enumerate(corner):
                weight = weight * (fractions[i] if c else 1.0 - fractions[i])
            grid = grid + segment_sum(weight, flat, num_segments=n_cells)

    grid = grid.reshape(shape)
    return grid / jnp.mean(grid) - 1.0 if overdensity else grid


def apply_rsd(positions, velocity_z, box_size, aH, white_noise=None, sigma_nl=0.0):
    """JAX version of ``GalaxyTracer.apply_rsd`` for a given velocity field.

    Moves each object along z by (v_z + sigma_nl * white_noise) / (a H),
    periodically in ``box_size[2]``, where v_z (km/s) is the real-space
    line-of-sight velocity on the grid (e.g. ``jnp.fft.ifftn(v_z).real``
    from ``realise_velocity``), read at the object's cell as in NumPy, and
    ``aH`` is in km/s/Mpc (``prepare_rsd(box).aH``). ``white_noise`` holds
    one unit normal draw per object. Differentiable with respect to the
    velocity field, aH, sigma_nl and the positions (the velocity lookup
    itself is piecewise constant in position).
    """
    pos = jnp.asarray(positions)
    velocity_z = jnp.asarray(velocity_z)
    index = tuple(_cell_index(pos[:, i], box_size[i], velocity_z.shape[i]) for i in range(3))
    velocity = velocity_z[index]
    if white_noise is not None:
        velocity = velocity + sigma_nl * jnp.asarray(white_noise)
    return pos.at[:, 2].set(jnp.mod(pos[:, 2] + velocity / aH, box_size[2]))


def remap_rsd_density(delta_x, velocity_z, Lz, aH, white_noise=None, sigma_nl=0.0):
    """JAX version of ``CosmoBox.interpolated_rsd_density`` (mass-conserving
    version, philbull/FastBox#24).

    Moves each cell's mass 1 + delta along z by
    (v_z + sigma_nl * white_noise) / (a H), periodically, and deposits it
    with linear weights. ``velocity_z`` is the real-space line-of-sight
    velocity (km/s), ``Lz`` the box length along z (Mpc), ``aH`` in
    km/s/Mpc (``prepare_rsd(box).aH``), ``white_noise`` unit normal draws on
    the grid. Differentiable with respect to the density, velocities, aH
    and sigma_nl; the gradient with respect to a velocity jumps when a
    displaced cell crosses a cell boundary.
    """
    delta = jnp.asarray(delta_x)
    velocity = jnp.asarray(velocity_z)
    if white_noise is not None:
        velocity = velocity + sigma_nl * jnp.asarray(white_noise)
    nx, ny, nz = delta.shape
    u = jnp.arange(nz) + velocity / aH / (Lz / nz)
    i0 = jnp.floor(u)
    fraction = u - i0
    i0 = i0.astype(int)
    sightline = (np.arange(nx * ny) * nz).reshape(nx, ny, 1)
    mass = 1.0 + delta
    rho = (segment_sum((mass * (1.0 - fraction)).ravel(), (sightline + i0 % nz).ravel(),
                       num_segments=nx * ny * nz)
           + segment_sum((mass * fraction).ravel(), (sightline + (i0 + 1) % nz).ravel(),
                         num_segments=nx * ny * nz))
    return rho.reshape(delta.shape) - 1.0


def _along_z(value):
    """Broadcast a scalar, a 1D array along z, or a 3D array, as in
    ``HaloDistribution.halo_count_field``."""
    value = jnp.atleast_1d(jnp.asarray(value, dtype=float))
    return value[None, None, :] if value.ndim == 1 else value


def expected_counts(delta, nbar, voxel_volume, bias=1.0, lognormal=False):
    """Expected number of objects per voxel, for Poisson-sampled catalogues.

    N(x) = voxel_volume * nbar * (1 + delta_h), with delta_h = bias * delta
    (or its log-normal transform, exp(delta_h) / mean - 1, if
    ``lognormal``). This is the mean that ``HaloDistribution.halo_count_field``
    and ``GalaxyTracer.generate_catalogue`` (bias 1, constant nbar) pass to
    ``numpy.random.poisson``; negative values are set to zero, as there,
    and get zero gradient. ``nbar`` (Mpc^-3) and ``bias`` may be scalars,
    1D arrays along z or 3D arrays. Use with ``poisson_log_likelihood``:
    the Poisson draw itself has no gradient.
    """
    delta_h = _along_z(bias) * jnp.asarray(delta)
    if lognormal:
        delta_h = jnp.exp(delta_h)
        delta_h = delta_h / jnp.mean(delta_h) - 1.0
    return jnp.maximum(voxel_volume * _along_z(nbar) * (1.0 + delta_h), 0.0)


def poisson_log_likelihood(counts, expected):
    """Poisson log-likelihood of integer ``counts`` per voxel given the
    ``expected`` counts, summed over voxels, including the -log(n!) term.

    Voxels with zero expected and zero observed counts contribute zero
    (and zero gradient); a non-zero count where zero is expected gives
    -inf.
    """
    counts = jnp.asarray(counts, dtype=float)
    expected = jnp.asarray(expected)
    positive = expected > 0.0
    log_rate = jnp.log(jnp.where(positive, expected, 1.0))
    per_voxel = jnp.where(positive, counts * log_rate - expected,
                          jnp.where(counts > 0.0, -jnp.inf, 0.0))
    return jnp.sum(per_voxel - gammaln(counts + 1.0))


def noise_im(cosmo, expt, ells, zmin, zmax, kmax_cutoff=False):
    """JAX version of ``forecast.noise_im``: the noise angular power
    spectrum (mK^2) of a 21cm IM experiment, shape (len(ells), n_zbins).

    Differentiable with respect to the instrument parameters in ``expt``
    (e.g. Tsys, ttot, Ndish, fsky, D, d_max), ``ells`` and the bin edges;
    ``expt['type']`` is static. The interferometer large-scale cut
    (``d_min``) and the optional kmax cutoff are hard cuts, set to
    ``forecast.INF_NOISE`` as in NumPy; the cutoff calls pyCCL, so with
    ``kmax_cutoff=True`` ``zmax`` and ``expt['kmax0']`` must not be traced.
    """
    from . import forecast

    ells = jnp.atleast_1d(jnp.asarray(ells, dtype=float))
    zmin = jnp.atleast_1d(jnp.asarray(zmin, dtype=float))
    zmax_traced = jnp.atleast_1d(jnp.asarray(zmax, dtype=float))
    zc = 0.5 * (zmin + zmax_traced)
    nu = forecast.NU21CM / (1.0 + zc)
    lam = (forecast.C * 1e3) / (nu * 1e6)
    dnu = forecast.NU21CM * (1.0 / (1.0 + zmin) - 1.0 / (1.0 + zmax_traced))
    _ell, _lam = ells[None, :], lam[:, None]

    if expt["type"] == "interferometer":
        f_ell = jnp.exp(_ell * (_ell + 1.0) * (1.22 * _lam / expt["d_max"])**2
                        / (8.0 * np.log(2.0)))
        N_ij = f_ell * forecast.sigmaT(expt)**2 / dnu[:, None]
        N_ij = jnp.where(_ell * _lam / (2.0 * np.pi) <= expt["d_min"],
                         forecast.INF_NOISE, N_ij)
    elif expt["type"] == "dish":
        fwhm = 1.22 * _lam / expt["D"]
        B_l = jnp.exp(-_ell * (_ell + 1) * fwhm**2 / (16.0 * np.log(2.0)))
        N_ij = forecast.sigmaT(expt)**2 / dnu[:, None] / B_l**2
    else:
        raise NotImplementedError("Unrecognised instrument type '%s'." % expt["type"])
    N_ij = N_ij.T

    if kmax_cutoff:
        lmax = forecast.lmax_for_redshift(cosmo, np.atleast_1d(zmax), kmax0=expt["kmax0"])
        N_ij = jnp.where(ells[:, None] > lmax[None, :], forecast.INF_NOISE, N_ij)
    return N_ij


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
