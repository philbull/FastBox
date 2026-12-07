# Differentiability branch: checklist

Working notes for the `differentiable` branch. Delete this file before
merging into `main`.

## Status

- [x] Phil's `FastBox-JAX.patch` applied unchanged (76db298), on top of
      `main` at e8fd1fd.
- [x] JAX tests fixed for current JAX (8872388).
      `jax.experimental.enable_x64` no longer exists, so all three tests
      failed on JAX 0.12.1. The full suite now passes (43 tests) on JAX
      0.12.1, and the JAX tests also pass on 0.4.35.
- [x] The README `jax.jit(jax.grad(...))` example runs and returns finite
      gradients.

## Decisions

- [ ] **Separate module or a single code path?** The patch adds
      `fastbox/jax_backend.py` alongside the NumPy implementation, so
      density, RSD, beam and power now each exist twice. Parity tests
      catch drift, but every future change has to be made in both places.
      The alternative is to make the existing `CosmoBox`/`Power` methods
      work with JAX arrays directly (e.g. an `xp` array-namespace switch).
      That is more invasive but leaves one code path.
      *Open: ask Phil for his preference.*
      Cost of switching later (estimated 2026-12-07). Either way the parity
      tests already written are what verifies the switch:
      - *NumPy methods call the JAX functions* (e.g. `box.linear_rsd_density`
        becomes `prepare_rsd` + `fbj.linear_rsd_density` + `np.asarray`):
        small, mostly mechanical, about one step's work for what is ported.
        But JAX becomes a required dependency (Python 3.12+, dropping
        3.10/3.11), double precision has to be switched on around each call,
        and `realise_density` must keep its NumPy draws or every seeded
        realisation (and the paper figures) changes.
      - *One implementation that runs on NumPy or JAX* (choose `numpy` or
        `jax.numpy` per call): keeps JAX optional, but rewrites each ported
        method. The NumPy code has ~40 in-place array writes, Python loops
        over shells in `power.py`, ~30 pyCCL calls inside methods, the
        global `np.random` state, `print` calls and `inplace=` storage on
        `self`, all of which need restructuring. Roughly two to three times
        the work of the first option, with more risk to the NumPy path.
- [ ] **What is the first target?** The patch targets field-level
      inference: a fixed realisation goes through density, RSD, beam and
      power. If the near-term use is gradients of *predicted* spectra for
      forecasts and Fisher matrices, port `Power.predict_hi_power_spectrum`,
      `predict_galaxy_power_spectrum` and `predict_cross_spectrum` instead
      (they already take a tabulated P(k)).
- [x] **Should the NumPy density sampler match?** *Decided 2026-11-27: no,
      leave `realise_density` unchanged.* `jax_backend.gaussian_density`
      filters real white noise. `CosmoBox.realise_density` keeps the real
      part of the inverse FFT of independent complex draws, then stores
      `delta_k = fft(delta_x)`. Both give the same statistics (checked by
      `test_gaussian_density_recovers_input_power`), but the same seed
      gives different fields in the two paths.

      Changing the NumPy sampler would change every existing seeded
      realisation, including the paper figures
      (`scripts/make_paper_figures.py` uses `np.random.seed(41)`).
      Suggestion: leave it unchanged. If NumPy-JAX field matching is ever
      needed, add an optional `white_noise=` argument to `realise_density`
      that leaves the default unchanged.
- [ ] **Cosmology gradients.** pyCCL is not differentiable. Options:
      leave it out of scope (fixed cosmology, as now), use jax-cosmo, or
      use an emulator. The kernels already take P(k), f, aH as inputs, so
      this can wait.
- [x] **Minimum JAX version.** *Decided 2026-12-01: require the version
      CI tests, `jax>=0.12.1`. JAX 0.12 needs Python 3.12+, so the `[jax]`
      extra is unavailable on Python 3.10/3.11 (documented); the rest of
      FastBox still supports 3.10+. The test fallback for
      `jax.experimental.enable_x64` is removed.*
- [x] **Behaviour for negative `sigma_v`.** `jnp.maximum(sigma_v, 0)`
      matches the NumPy code (negative means no damping), but the loss is
      flat and the gradient exactly zero for `sigma_v <= 0` (checked), so an
      optimiser that steps below zero is stuck. Both FoG models depend only
      on `sigma_v**2`, so dropping the clamp gives `|sigma_v|` behaviour
      with a smooth gradient, differing from NumPy only for negative input.
      *Decided 2026-11-30: drop the clamp everywhere. Negative `sigma_v`
      now acts like `|sigma_v|` in `jax_backend.linear_rsd_density`,
      `CosmoBox.linear_rsd_density` and `Power._get_fog_damping` (theory
      predictions). Results for `sigma_v >= 0` are unchanged.*
- [ ] **Power error bars are about sqrt(2) too small (NumPy, on `main`).**
      `Power.estimate_weighted_power_spectrum` reports std/sqrt(N) per
      shell, counting k and -k as independent; for a real field they are
      conjugate. Across 200 realisations (32^3, 1 Gpc) the scatter is 1.42x
      the reported error (median over shells). Affects the paper's Fig. 2
      error bars. The JAX port copies it (documented). *Fix proposed on
      `main` in philbull/FastBox#20 (counts each conjugate pair once),
      waiting for Phil. Once merged, merge `main` here and port it to the
      JAX estimator.*
- [ ] **`CosmoBox.realise_potential` does not apply its prefactor (NumPy,
      on `main`).** It computes `fac = 3/2 Omega_m H0^2 D(a)/a` and then
      returns `delta_k / k**2` without it, so `box.phi_k` (set for every box
      with `realise_now=True`) is delta/k^2, not the potential. The docstring
      formula is also doubtful: delta is already at the box redshift, so
      the extra D(a) double-counts growth, and Poisson's equation gives
      Phi = -3/2 Omega_m H0^2 delta / (a k^2) (note the sign). The JAX
      version mirrors the current output. *Fix proposed in
      philbull/FastBox#22 (Phi = -3/2 Omega_m H0^2 delta / (a k^2), in
      (km/s)^2; asks Phil to confirm the convention). Once merged, merge
      `main` here and update the JAX `realise_potential`.*
- [ ] **`CosmoBox.smooth_field` drops the mean (NumPy, on `main`).** The
      top-hat window is 0/0 at k = 0 and `nan_to_num` sets it to 0, but
      W(0) = 1. Only matters for fields with non-zero mean. The JAX version
      uses W(0) = 1. *Fix proposed in philbull/FastBox#21 (series near
      x = 0); the JAX version already matches it.*
- [ ] **`NoiseModel` uses dtheta_x**2 as the pixel solid angle (NumPy,
      on `main`).** For non-square pixels the time per pixel is wrong, so
      the noise rms is off by sqrt(dtheta_y/dtheta_x) (sqrt(2) too high
      for 1:2 pixels). The JAX version uses dtheta_x * dtheta_y. *Fix
      proposed in philbull/FastBox#23; the JAX version already matches
      it.*
- [ ] **`CosmoBox.interpolated_rsd_density` has no Kaiser boost (NumPy,
      on `main`).** It moved field values with `griddata` instead of
      mass, so the compression term that gives the linear Kaiser boost
      was missing (P_s/P_r ~ 0.9-1.0 where (1 + f mu^2)^2 = 1.1-3.1); it
      also displaced by -v/H instead of +v/(aH). *Fix proposed in
      philbull/FastBox#24 (mass-conserving linear deposit; within 1% of
      Kaiser on large scales). The fix is cherry-picked onto this branch so
      the JAX version can be tested against it; if #24 changes before it
      merges, reconcile when merging `main`.*
- [ ] **Land the two refactors separately?** `CosmoBox.matter_power_grid`
      and `Power._power_bin_edges` don't need JAX and leave existing results
      unchanged (the 40 existing tests pass). They could go to `main` on
      their own now.

## To do before merging

- [x] **CI.** `unit-tests.yaml` installs `.` without JAX, and
      `test_jax_backend.py` skips itself when JAX is missing. CI stays green
      while never running the JAX tests. Install `.[jax]` in at least one
      matrix job. *Done: the Python 3.13 job installs `.[jax]` and fails if
      JAX is missing; the 3.10 job still runs without JAX.*
- [x] **Docs.** Add `docs/jax_backend.md` to match the other modules, and
      check that the strict Read the Docs build works. JAX may need adding
      to `docs/requirements.txt` or mocking.
      *Done: `docs/jax_backend.md` (usage, NumPy counterparts, API
      reference) in the nav, linked from the home page; strict build passes
      without JAX installed.*
- [x] **README example.** The current statistic (`nansum` of the power) is
      a toy. Replace it with a small Gaussian likelihood against a fixed
      data vector so it shows the intended use.
      *Done: fits bias, sigma_v and beam width to mock data with a
      field-level likelihood (L-BFGS-B with JAX gradients, errors from
      the Hessian); all within 1 sigma. `test_readme_example_recovers_parameters`
      runs the README code as written.*
- [x] **Precision.** The README example runs in float32 by default and the
      tests use float64. State which one users should use for inference.
      *Done: README and docs say to use double precision, as the tests
      do. Single precision also converged in the example fit.*
- [x] **Review `jax_backend.py` by hand.** The patch is machine-generated.
      Parity and finite-difference tests pass, but the code still needs
      the normal review. One kernel at a time:
  - [x] `gaussian_density`: normalisation and statistics correct. Added a
        test that the mean power over 20 realisations matches the input
        P(k) in every shell (for both samplers), and an exact gradient test
        (d var/dA = var when P is scaled by A). Docstring now states the
        P(k) symmetry requirement and the difference from `realise_density`.
  - [x] `linear_rsd_density`: physics matches the NumPy version (Kaiser
        factor, mu^2 = 0 at k = 0, square-root FoG damping). Added
        `redshift=` to `prepare_rsd`; parity tests for all three FoG models
        (case-insensitive) at two redshifts; test that unknown models raise;
        gradient test through `growth_rate` and `aH`. Negative `sigma_v`
        now acts like `|sigma_v|` everywhere, with a test (see Decisions).
  - [x] `convolve_gaussian_beam`: matched `GaussianBeamModel.convolve_fft`
        exactly, including its half-pixel shift on even Nx/Ny. Fixed for
        the NumPy beams on `main` in philbull/FastBox#19 (merged
        2026-11-30) and merged into this branch; the JAX kernel now samples
        at the same whole-pixel offsets. Test: point sources stay in place
        on odd, even and mixed grids, matching NumPy to 1e-12.
  - [x] `estimate_power_spectrum`: matches the NumPy estimator line for
        line (weight normalisation, shells, std/sqrt(N) errors, NaN for
        empty shells). Added a test of the gradient with respect to the
        field, through weighted auto-power, its errors and cross-power,
        against finite differences of the NumPy estimator (agrees to
        ~1e-9; the test allows 1e-7).
- [ ] **JOSS paper.** Decide whether the paper's Software Design section
      mentions the JAX backend, or leave it out until it is merged.

## Ported to JAX

Everything in `fastbox/jax_backend.py`, with the NumPy code it mirrors.
Keep this list and the table in `docs/jax_backend.md` up to date as
steps below are done.

| JAX function | NumPy counterpart | Added |
|---|---|---|
| `gaussian_density` | `CosmoBox.realise_density` (same statistics, different random draws) | Phil's patch; reviewed |
| `linear_rsd_density` | `CosmoBox.linear_rsd_density` | Phil's patch; reviewed |
| `convolve_gaussian_beam` | `GaussianBeamModel.convolve_fft` | Phil's patch; reviewed, fixed with #19 |
| `estimate_power_spectrum` | `Power.estimate_power_spectrum` / `estimate_weighted_power_spectrum` | Phil's patch; reviewed |
| `predict_hi_power_spectrum` | `Power.predict_hi_power_spectrum` | Step 1 |
| `predict_galaxy_power_spectrum` | `Power.predict_galaxy_power_spectrum` (incl. the CIC window) | Step 1 |
| `predict_cross_spectrum` | `Power.predict_cross_spectrum` | Step 1 |
| `predict_matter_power_spectrum` | `Power.predict_matter_power_spectrum`, `rsd=True` part (P(k) passed in) | Step 1 |
| `lognormal` | `CosmoBox.lognormal` | Step 2 |
| `realise_velocity` | `CosmoBox.realise_velocity` | Step 3 |
| `realise_potential` | `CosmoBox.realise_potential` (delta(k)/k^2, as NumPy) | Step 3 |
| `smooth_field` | `CosmoBox.smooth_field` (keeps the k = 0 mode) | Step 3 |
| `apply_transfer_fn` | `CosmoBox.apply_transfer_fn` | Step 3 |
| `generate_hi_mock` | `tracers.generate_hi_mock` (from a given white-noise field) | Step 2 |
| `realise_radiometer_noise` | `NoiseModel.realise_radiometer_noise` (pixel solid angle dtheta_x dtheta_y, as in #23) | Step 4 |
| `hitmap_thermal_noise` | `meerklass.hitmap_thermal_noise` | Step 4 |
| `angular_bandpass_filter` | `filters.angular_bandpass_filter` | Step 5 |
| `pca_filter` | `filters.pca_filter` (cleaned field only) | Step 5 |
| `pca_masked_weighted` | `meerklass.pca_masked_weighted` (cleaned cube only) | Step 5 |
| `pca_transfer_function` | `filters.pca_transfer_function` (array of mocks) | Step 5 |
| `realise_foreground_amp` | `ForegroundModel.realise_foreground_amp` | Step 6 |
| `realise_spectral_index` | `ForegroundModel.realise_spectral_index` | Step 6 |
| `construct_foreground_cube` | `ForegroundModel.construct_cube` | Step 6 |
| `assign_to_mesh` | `GalaxyTracer._assign_ngp` / `_assign_cic` (the assignment in `generate_mesh`) | Step 7 |
| `apply_rsd` | `GalaxyTracer.apply_rsd` | Step 7 |
| `remap_rsd_density` | `CosmoBox.interpolated_rsd_density` (as fixed in #24) | Step 7 |
| `expected_counts` | Poisson mean in `HaloDistribution.halo_count_field` / `GalaxyTracer.generate_catalogue` | Step 8 |
| `poisson_log_likelihood` | (new) Poisson counts-in-cells likelihood | Step 8 |
| `noise_im` | `forecast.noise_im` | `forecast.py` |
| `leading_projector` | (new) leading-eigenvector projector with a subspace gradient | Step 5 |

Work with JAX as they are (tested, no JAX version needed):
`forecast.sigmaT`, `Tb`, `bias_HI`, `bias_gal` and `fisher_bandpowers`
(`forecast.py`; `sigmaT` and `bias_gal` needed `np.sqrt` -> `**0.5`),
`filters.mean_spectrum_filter` (Step 5), the
`HITracer` formulas `bias_HI`, `Omega_HI` and `signal_amplitude`
(except the `hall` formula with respect to redshift, which calls pyCCL),
and `TracerModel.linear_bias` and `signal_amplitude` (Step 2).

Setup helpers, which call pyCCL and run outside JAX transformations:
`prepare_rsd`, `prepare_power_bins`, `prepare_prediction`,
`prepare_fourier`, `prepare_noise`, `prepare_foreground`, plus
`CosmoBox.matter_power_grid` (NumPy, from Phil's patch).

## Porting the NumPy-only parts (agreed 2026-12-07)

One pushed step at a time, each with parity tests against the NumPy code
and gradient tests.

- [x] 1. **Power-spectrum predictors**: `Power.predict_matter_power_spectrum`,
      `predict_hi_power_spectrum`, `predict_galaxy_power_spectrum`,
      `predict_cross_spectrum`, and the mass-assignment window
      (`get_discrete_window_correction`). *Done: JAX versions plus
      `prepare_prediction`; parity to 1e-12 across HI/galaxy/cross, MAS
      None/NGP/CIC, RSD on/off and FoG models; gradients with respect to
      every parameter and the tabulated P(k) agree with NumPy finite
      differences to 1e-8. NumPy: removed the remaining sign clamps
      (negative `sigma_nl` in `predict_matter_power_spectrum`, negative
      `sigdeg` in the HI and cross predictors now act like their absolute
      values, as in `GaussianBeamModel`) and two unused `R_nl` lines. The
      continuous `get_window_correction_grid` is not used by the predictors
      and has no parameters, so it is not ported.*
- [x] 2. **Log-normal field** (`CosmoBox.lognormal`) and the HI signal
      amplitude and bias formulas (`tracers.py`). *Done: JAX `lognormal`
      and `generate_hi_mock` (parity to 1e-12; gradients with respect to
      the field, bias, Tb and sigma_nl agree with NumPy finite differences
      to 1e-8). The tracer formulas already worked with JAX except
      `TracerModel.linear_bias` with respect to redshift (`np.sqrt`, now
      `**0.5`); a test covers them.*
- [x] 3. **Velocity and potential fields, smoothing**
      (`realise_velocity`, `realise_potential`, `smooth_field`,
      `apply_transfer_fn`). *Done, with `prepare_fourier`: parity to 1e-12
      on odd and even grids (Nyquist handling as in NumPy) and at a second
      redshift; gradients through growth rate and aH (exact), the smoothing
      radius and a transfer-function parameter (agree with NumPy finite
      differences to ~1e-9). Top-hat window uses its series near x = 0.
      Not ported: `sigmaR`/`sigma8` (diagnostics on a binned spectrum with
      NaN filtering) and the `window`/`window1` helpers (internal). Two
      NumPy issues found; see Decisions.*
- [x] 4. **Noise**: `NoiseModel.realise_radiometer_noise` and
      `meerklass.hitmap_thermal_noise`. *Done, with `prepare_noise`: both
      take unit normal draws as input (NumPy's own draws reproduce the
      NumPy output to 1e-12); gradients with respect to Tinst, tp, fov,
      Ndish and the sample time agree with NumPy finite differences to
      1e-7. Empty or masked voxels are zero and have zero gradient. One
      NumPy issue found; see Decisions.*
- [x] 5. **Filters**: `mean_spectrum_filter`, `angular_bandpass_filter`,
      then `pca_filter`, `meerklass.pca_masked_weighted` and
      `pca_transfer_function`. *Done. `mean_spectrum_filter` already works
      with JAX (tested). JAX `angular_bandpass_filter`, `pca_filter`,
      `pca_masked_weighted` (mask handled by weights, so it jit-compiles)
      and `pca_transfer_function` match NumPy to 1e-11 (1e-8 for the
      transfer function); gradients agree with NumPy finite differences
      to 1e-6 (FD-limited). The PCA gradient goes through a new
      `leading_projector` with a custom JVP: differentiating `eigh`
      directly gives silently wrong gradients when kept eigenvalues are
      (nearly) equal (error 0.15 for an exact pair, 2e-5 for a 1e-12
      split), which is plausible when ~30 modes are removed. Not ported:
      `pca_filter(fit_powerlaw=True)` (`curve_fit`; marked FIXME in NumPy)
      and the `return_filter`/`return_modes` outputs (eigenvector signs are
      arbitrary). Band edges and `nmodes` get no gradient.*
- [x] 6. **Diffuse foregrounds**: `ForegroundModel` (amplitude and
      spectral-index fields, `construct_cube`). *Done, with
      `prepare_foreground`: the two field generators take unit normal
      draws (NumPy's own draws reproduce the NumPy maps to 1e-12, with
      and without smoothing, on non-square pixels); gradients with respect
      to amp, beta, monopole, the mean and std of the index and both
      smoothing scales agree with NumPy finite differences to 1e-6. The
      `scipy.ndimage.gaussian_filter(mode='wrap')` smoothing is
      reimplemented with scipy's truncated kernel, wrapped onto the grid
      and applied by FFT, so the smoothing scale is differentiable (matches
      scipy to 1e-12 for kernels up to one grid length; scipy's kernel
      radius is a step function of the scale, so the gradient ignores
      those jumps). `construct_cube` works with 2D JAX maps but not with a
      traced scalar index, so it has a JAX version too.*
- [x] 7. **Mesh assignment and particle RSD**: `GalaxyTracer.generate_mesh`
      (CIC is differentiable with respect to positions, NGP is not) and a
      replacement for the `griddata`-based `interpolated_rsd_density` /
      `apply_rsd` (needs a remapping scheme with explicit periodicity).
      *Done. `assign_to_mesh` (NGP/CIC, optional weights, periodic wrap)
      matches `_assign_ngp`/`_assign_cic` to 1e-12; CIC position
      gradients agree with NumPy finite differences to 1e-6. `apply_rsd`
      matches `GalaxyTracer.apply_rsd` to 1e-12 (gradient with respect to
      sigma_nl checked). `remap_rsd_density` replaces
      `interpolated_rsd_density`, which had no linear Kaiser boost (see
      Decisions); it matches the fixed NumPy version to 1e-12 with
      gradients with respect to density, velocities and sigma_nl. NumPy:
      `apply_rsd` and `interpolated_rsd_density` now treat negative
      `sigma_nl` like its absolute value (the clamp decision). The Poisson
      catalogue in `generate_mesh` is step 8.*
- [x] 8. **Catalogues**: galaxies, halos and point sources. Poisson
      sampling has no pathwise gradient and returns variable-length
      arrays, so for inference use the expected-count field or a Poisson
      likelihood. Needs a design decision before porting. *Decided
      2026-12-07 (Geoff): don't port the sampling; add the expected
      counts and a Poisson likelihood. Done: `expected_counts` (scalar,
      along-z or 3D nbar and bias, optional log-normal, clipped at zero as
      in NumPy) gives the same Poisson draws as `halo_count_field` and
      `generate_catalogue` for the same seed; `poisson_log_likelihood`
      matches `scipy.stats.poisson` to 1e-12, with exact gradients. The
      catalogue generators go to "Kept in NumPy".*
- [x] `forecast.py`: reportedly works with JAX inputs already
      (`fisher_bandpowers` differentiates with respect to `fsky`); add a
      test rather than port. *Done: `Tb`, `bias_HI` and
      `fisher_bandpowers` worked; `sigmaT` and `bias_gal` did not
      (`np.sqrt`, now `**0.5`); tested. `noise_im` did not (meshgrid, item
      assignment) and is the function to differentiate for instrument
      forecasts, so it has a JAX version: matches NumPy to 1e-12 for dish
      and interferometer, with and without the kmax cutoff; gradients
      with respect to Tsys, ttot, fsky and D / d_max agree with NumPy
      finite differences to 1e-6. The pyCCL helpers (`lmax_for_redshift`,
      `lmin_for_redshift`, `number_density_to_area_density`,
      `tracer_spectro`) stay in NumPy.*
- [x] **Example notebook** (after all ports, as agreed):
      `examples/jax_differentiability.ipynb`, executed, runs on a CPU in
      ~4 minutes. Sections: HI forward model with foregrounds, noise and
      PCA cleaning, gradients vs finite differences; power-spectrum fit
      (bias, sigma_v) with Hessian errors, matching the scatter of 200
      mocks once the covariance includes the spread of P(k) within each
      shell (beam + RSD); MAP reconstruction of the 32^3 white-noise field
      through fixed-projector PCA cleaning; counts-in-cells fit with unit
      normal pulls; forecast elasticities d ln(S/N)/d ln x. Figures are
      saved as PNG + PDF to `examples/jax_differentiability_figures/`
      (git-ignored; they are embedded in the notebook).

## Kept in NumPy (for Phil to check)

Not planned for JAX. Phil: tick to agree, or move an item up if you want
it ported.

- [ ] COLA (`realise_density_cola`): wraps the external `pycola3` code.
- [ ] Global Sky Model and Planck foregrounds (`GlobalSkyModel`,
      `PlanckSkyModel`): built from healpy sky maps.
- [ ] ICA, kernel PCA, NMF and Gaussian-process filters (`ica_filter`,
      `kernel_pca_filter*`, `nmf_filter`, `gpr_filter`): scikit-learn and
      GPy black boxes. Also `bandpower_pca_filter`.
- [ ] Least-squares point-source fitting (`LSQfitting`).
- [ ] Voids (`voids.py`): the watershed segmentation is discrete.
- [ ] Inpainting (`inpaint.py`): a separate topic.
- [ ] KatBeam and Zernike beams: KatBeam needs the external `katbeam`
      package, and `ZernikeBeamModel.beam_cube` is broken on `main`
      (undefined `pol`).
- [ ] Correlation-function and bispectrum estimators
      (`estimate_correlation_function`, `estimate_equilateral_bispectrum`):
      portable, but lower priority. Could be added after step 8.
- [ ] Utilities in `analysis.py` and the MeerKLASS file loaders.
- [ ] Catalogue generation (`GalaxyTracer.generate_catalogue` and the
      catalogue step of `generate_mesh`, the Poisson draw in
      `HaloDistribution.halo_count_field`, `realise_halo_catalogue`,
      `PointSourceModel.construct_cube`): random draws with no gradient;
      use `expected_counts` + `poisson_log_likelihood` (step 8). Note:
      `HaloDistribution.construct_bins` is broken on `main` (uses
      `ccl.massfunction`, removed from pyCCL, and an undefined `cosmo`);
      fix proposed in philbull/FastBox#25.
- [ ] `forecast.py` pyCCL helpers (`lmax_for_redshift`,
      `lmin_for_redshift`, `number_density_to_area_density`,
      `tracer_spectro`).
- [ ] Cosmology (pyCCL): stays in NumPy; gradients with respect to
      cosmology would need jax-cosmo or an emulator (see Decisions).
