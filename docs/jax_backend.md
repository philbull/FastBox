# JAX backend

`fastbox.jax_backend` provides JAX versions of the FastBox simulation and
analysis steps listed below, so a likelihood built from them can be
differentiated with `jax.grad` and compiled with `jax.jit`. It needs the optional JAX dependency:
`pip install '.[jax]'`, which installs JAX 0.12.1 or later and so needs
Python 3.12 or later. The rest of FastBox works without JAX.

## How to use it

1. **Set up fixed inputs outside JAX transformations.** Use
   `CosmoBox.matter_power_grid` for P(k) on the FFT grid,
   `prepare_rsd` for the line-of-sight geometry, growth rate and aH,
   `CosmoBox.pixel_array` for the beam, `prepare_power_bins` for the
   power spectrum shells, `prepare_prediction` for the gridded power
   spectrum predictions, and `prepare_fourier` for the velocity,
   potential, smoothing and transfer-function kernels. These call pyCCL, which is not differentiable.
2. **Pass them to the kernels** inside the function you differentiate. The
   kernels only take arrays and numbers, so a differentiable cosmology code
   could supply P(k), the growth rate and aH instead of pyCCL.
3. **Keep the random draw fixed.** `gaussian_density` filters a white-noise
   field that you supply, e.g. from `jax.random.normal`. Holding it fixed
   gives pathwise gradients with respect to the other parameters; it can
   also be a parameter itself, e.g. in Hamiltonian Monte Carlo.

The README has a complete example that fits bias, velocity dispersion and
beam width to mock data by maximising a field-level likelihood. The notebook
`examples/jax_differentiability.ipynb` goes further: a full HI survey forward
model (signal, foregrounds, noise, PCA cleaning) with checked gradients, a
power-spectrum fit validated on 200 mocks, reconstruction of the 32³
white-noise field through foreground cleaning, a counts-in-cells fit, and
forecast sensitivities.

## Agreement with the NumPy implementation

Each kernel matches its NumPy counterpart to about 1e-12 in double
precision (enable it with `jax.config.update("jax_enable_x64", True)`):

| JAX kernel | NumPy counterpart |
|---|---|
| `gaussian_density` | `CosmoBox.realise_density` (same statistics; different random draws, so no seed reproduces a NumPy realisation) |
| `linear_rsd_density` | `CosmoBox.linear_rsd_density` |
| `realise_velocity` | `CosmoBox.realise_velocity` |
| `realise_potential` | `CosmoBox.realise_potential` (returns delta(k)/k^2, as NumPy does) |
| `smooth_field` | `CosmoBox.smooth_field` (keeps the k = 0 mode; NumPy drops it) |
| `apply_transfer_fn` | `CosmoBox.apply_transfer_fn` |
| `lognormal` | `CosmoBox.lognormal` |
| `generate_hi_mock` | `tracers.generate_hi_mock` (from a given white-noise field) |
| `convolve_gaussian_beam` | `GaussianBeamModel.convolve_fft` |
| `estimate_power_spectrum` | `Power.estimate_weighted_power_spectrum` |
| `predict_hi_power_spectrum` | `Power.predict_hi_power_spectrum` |
| `predict_galaxy_power_spectrum` | `Power.predict_galaxy_power_spectrum` |
| `predict_cross_spectrum` | `Power.predict_cross_spectrum` |
| `predict_matter_power_spectrum` | `Power.predict_matter_power_spectrum` (the `rsd=True` part; pass P(k) in) |
| `realise_radiometer_noise` | `NoiseModel.realise_radiometer_noise` (from given unit normal draws; pixel solid angle dtheta_x dtheta_y) |
| `hitmap_thermal_noise` | `meerklass.hitmap_thermal_noise` (from given unit normal draws) |
| `angular_bandpass_filter` | `filters.angular_bandpass_filter` (real output for real input) |
| `pca_filter` | `filters.pca_filter` (cleaned field only; no `fit_powerlaw`) |
| `pca_masked_weighted` | `meerklass.pca_masked_weighted` (cleaned cube only) |
| `pca_transfer_function` | `filters.pca_transfer_function` (takes an array of mocks instead of `mock_fn`) |
| `realise_foreground_amp` | `ForegroundModel.realise_foreground_amp` (from given unit normal draws) |
| `realise_spectral_index` | `ForegroundModel.realise_spectral_index` (from given unit normal draws) |
| `construct_foreground_cube` | `ForegroundModel.construct_cube` (also with a traced scalar spectral index) |
| `assign_to_mesh` | NGP/CIC assignment in `GalaxyTracer.generate_mesh` (for given positions) |
| `apply_rsd` | `GalaxyTracer.apply_rsd` (for a given velocity field) |
| `remap_rsd_density` | `CosmoBox.interpolated_rsd_density` (mass-conserving version) |
| `expected_counts` | the Poisson mean in `HaloDistribution.halo_count_field` / `GalaxyTracer.generate_catalogue` |
| `poisson_log_likelihood` | (new) Poisson counts-in-cells likelihood, to use with `expected_counts` |
| `noise_im` | `forecast.noise_im` |
| `leading_projector` | projector onto the leading eigenvectors, used by the PCA filters |

Power spectrum shells are fixed, so there are no gradients with respect to
the bin edges or the box geometry.

PCA gradients come from `leading_projector`, which differentiates the
cleaned subspace rather than the individual eigenvectors. They are well
defined as long as the last removed eigenvalue is separated from the first
kept one; equal eigenvalues within the removed (or kept) set are fine.

Catalogues are not ported: Poisson draws have no gradient and a variable
length. For inference, compare observed counts per voxel with
`expected_counts` through `poisson_log_likelihood`.

Some NumPy code already accepts JAX values and needs no JAX version:
`filters.mean_spectrum_filter`, the `forecast.py` formulas `sigmaT`, `Tb`,
`bias_HI`, `bias_gal` and `fisher_bandpowers`, the
`HITracer` formulas (`bias_HI`, `Omega_HI`, `signal_amplitude`) and
`TracerModel.linear_bias` can be differentiated with respect to their
parameters and the redshift. The exception is `signal_amplitude(formula="hall")`,
which calls pyCCL with the redshift, so it is differentiable with respect to
`OmegaHI0` but not z.

## Reference

::: fastbox.jax_backend
