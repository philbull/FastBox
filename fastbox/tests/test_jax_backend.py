from pathlib import Path

import numpy as np
import pytest

from fastbox.beams import GaussianBeamModel
from fastbox.power import Power

jax = pytest.importorskip("jax")
import jax.numpy as jnp
from fastbox import jax_backend as fbj


def test_gaussian_density_normalisation_and_zero_mode(make_box):
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    pk = box.matter_power_grid(linear=True)
    with jax.enable_x64(True):
        white_noise = jax.random.normal(jax.random.key(0), pk.shape)
        density = jax.jit(fbj.gaussian_density)(white_noise, pk, box.boxfactor)
        # The legacy sampler keeps the real part of the inverse FFT of
        # independent complex draws. Construct its Hermitian input directly
        # from the same voxel noise to compare the two normalisations.
        white_modes = np.fft.fftn(white_noise) / np.sqrt(pk.size)
        expected = np.fft.ifftn(white_modes * np.sqrt(pk * box.boxfactor)).real
        np.testing.assert_allclose(density, expected, atol=1e-13)
        assert abs(np.mean(density)) < 1e-13

        def variance(spectrum):
            field = fbj.gaussian_density(white_noise, spectrum, box.boxfactor)
            return jnp.mean(field**2)

        derivative = jax.jit(jax.grad(variance))(pk)
        assert derivative[0, 0, 0] == 0.0
        assert np.all(np.isfinite(derivative))


def test_rsd_beam_power_parity_and_gradients(make_box):
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    field = np.random.default_rng(0).normal(size=box.k.shape)
    ang_x, ang_y = box.pixel_array()
    rsd = fbj.prepare_rsd(box)
    bins = fbj.prepare_power_bins(box)
    power = Power(box)

    def forward(bias, sigma_v, width):
        shifted = fbj.linear_rsd_density(field, rsd, bias=bias, sigma_v=sigma_v)
        smoothed = fbj.convolve_gaussian_beam(shifted, ang_x, ang_y, width)
        return fbj.estimate_power_spectrum(smoothed, bins, box.boxfactor)

    def reference(bias, sigma_v, width):
        shifted = box.linear_rsd_density(field, bias=bias, sigma_v=sigma_v)
        smoothed = GaussianBeamModel(box, width).convolve_fft(shifted)
        return power.estimate_power_spectrum(smoothed)

    def loss(params):
        return jnp.nansum(forward(*params)[1])

    params = np.array([1.6, 115.0, 0.8])
    with jax.enable_x64(True):
        for got, expected in zip(jax.jit(forward)(*params), reference(*params)):
            np.testing.assert_allclose(got, expected, rtol=1e-12)
        derivative = jax.jit(jax.grad(loss))(params)
        steps = np.diag([1e-5, 1e-3, 1e-5])
        finite_difference = [
            (np.nansum(reference(*(params + step))[1])
             - np.nansum(reference(*(params - step))[1])) / (2 * np.linalg.norm(step))
            for step in steps
        ]
        np.testing.assert_allclose(derivative, finite_difference, rtol=1e-6)
        zero_dispersion = jax.grad(lambda sigma: loss(jnp.array([1.6, sigma, 0.8])))
        assert zero_dispersion(0.0) == 0.0


def test_weighted_cross_power_and_empty_shells(make_box, monkeypatch):
    box = make_box(box_scale=(2000., 400., 400.), nsamp=(5, 10, 11))
    # Insert a shell strictly between the first two nonzero x-axis modes.
    edges = box.kmin * np.array([0.5, 1.1, 1.5, 2.1])
    monkeypatch.setattr(Power, "_power_bin_edges", lambda self: edges)
    rng = np.random.default_rng(1)
    u, v = rng.normal(size=(2, *box.k.shape))
    w1, w2 = rng.uniform(0.1, 1.0, size=(2, *box.k.shape))
    bins = fbj.prepare_power_bins(box)
    expected = Power(box).estimate_weighted_power_spectrum(u, v, w1, w2)
    assert np.any(np.isnan(expected[1]))
    with jax.enable_x64(True):
        estimate = jax.jit(fbj.estimate_power_spectrum)
        got = estimate(u, bins, box.boxfactor, v, w1, w2)
        np.testing.assert_allclose(got, expected, rtol=1e-12)

        def loss(field):
            _, power, errors = estimate(field, bins, box.boxfactor, v, w1, w2)
            return jnp.nansum(power) + jnp.nansum(errors)

        assert np.all(np.isfinite(jax.grad(loss)(np.zeros_like(u))))


def _shell_mean(values, bins):
    """Average a gridded quantity over each populated power-spectrum shell."""
    sums = np.bincount(bins.shell_ids, weights=np.ravel(values),
                       minlength=bins.counts.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (sums / bins.counts)[1:-1]


def test_gaussian_density_recovers_input_power(make_box):
    # Averaged over realisations, the measured power matches the input P(k)
    # in every shell. The NumPy sampler draws different fields, but its
    # power must match the same expectation.
    box = make_box(box_scale=(600., 700., 800.), nsamp=(24, 25, 26))
    pk = box.matter_power_grid(linear=True)
    bins = fbj.prepare_power_bins(box)
    expected = _shell_mean(pk, bins)
    nreal = 20

    @jax.jit
    def measured(key):
        white_noise = jax.random.normal(key, pk.shape)
        field = fbj.gaussian_density(white_noise, pk, box.boxfactor)
        return fbj.estimate_power_spectrum(field, bins, box.boxfactor)[1]

    with jax.enable_x64(True):
        keys = jax.random.split(jax.random.key(1), nreal)
        jax_power = np.mean([measured(key) for key in keys], axis=0)

    np.random.seed(2)
    power = Power(box)
    numpy_power = np.mean(
        [power.estimate_power_spectrum(
            box.realise_density(linear=True, inplace=False))[1]
         for _ in range(nreal)],
        axis=0,
    )

    # A shell of N modes holds about N/2 independent complex amplitudes
    # (k and -k are conjugate), so its mean power over nreal draws has a
    # relative scatter of about sqrt(2 / (N nreal)).
    populated = bins.counts[1:-1] > 0
    sigma = np.sqrt(2.0 / (bins.counts[1:-1][populated] * nreal))
    for got in (jax_power, numpy_power):
        ratio = got[populated] / expected[populated]
        assert np.all(np.abs(ratio - 1.0) < 5.0 * sigma)


def test_gaussian_density_amplitude_gradient(make_box):
    # Scaling P(k) by A scales the field by sqrt(A), so the derivative of
    # the field variance with respect to A at A = 1 equals the variance.
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    pk = box.matter_power_grid(linear=True)
    with jax.enable_x64(True):
        white_noise = jax.random.normal(jax.random.key(3), pk.shape)

        def variance(amplitude):
            field = fbj.gaussian_density(white_noise, amplitude * pk,
                                         box.boxfactor)
            return jnp.mean(field**2)

        value, slope = jax.jit(jax.value_and_grad(variance))(1.0)
        np.testing.assert_allclose(slope, value, rtol=1e-12)


@pytest.mark.parametrize("fog_model", ["lorentzian", "Gaussian", "none"])
@pytest.mark.parametrize("redshift", [None, 1.3])
def test_rsd_fog_models_and_redshift_match_numpy(make_box, fog_model, redshift):
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    field = np.random.default_rng(4).normal(size=box.k.shape)
    rsd = fbj.prepare_rsd(box, redshift=redshift)
    with jax.enable_x64(True):
        got = fbj.linear_rsd_density(field, rsd, bias=1.4, sigma_v=300.0,
                                     fog_model=fog_model)
    expected = box.linear_rsd_density(field, bias=1.4, sigma_v=300.0,
                                      fog_model=fog_model, redshift=redshift)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)


def test_rsd_rejects_unknown_fog_model(make_box):
    box = make_box(nsamp=8)
    rsd = fbj.prepare_rsd(box)
    with pytest.raises(ValueError, match="fog_model"):
        fbj.linear_rsd_density(np.zeros(box.k.shape), rsd, fog_model="cauchy")


def test_rsd_gradients_through_background_inputs(make_box):
    # A differentiable cosmology would supply growth_rate and aH as traced
    # values. Check that gradients pass through the RSDInputs fields.
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    field = np.random.default_rng(5).normal(size=box.k.shape)
    rsd = fbj.prepare_rsd(box)

    def loss(growth_rate, aH):
        inputs = rsd._replace(growth_rate=growth_rate, aH=aH)
        shifted = fbj.linear_rsd_density(field, inputs, bias=1.4, sigma_v=300.0)
        return jnp.sum(shifted**2)

    with jax.enable_x64(True):
        point = (float(rsd.growth_rate), float(rsd.aH))
        derivative = jax.jit(jax.grad(loss, argnums=(0, 1)))(*point)
        steps = (1e-6 * point[0], 1e-6 * point[1])
        finite_difference = (
            (loss(point[0] + steps[0], point[1])
             - loss(point[0] - steps[0], point[1])) / (2 * steps[0]),
            (loss(point[0], point[1] + steps[1])
             - loss(point[0], point[1] - steps[1])) / (2 * steps[1]),
        )
        np.testing.assert_allclose(derivative, finite_difference, rtol=1e-7)


def test_negative_sigma_v_acts_like_its_absolute_value(make_box):
    # Only sigma_v**2 enters the damping. A negative value must give the same
    # field as its absolute value in both paths and in the theory
    # prediction, and the JAX gradient must not vanish below zero.
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    field = np.random.default_rng(6).normal(size=box.k.shape)
    rsd = fbj.prepare_rsd(box)
    k_par_sq = np.linspace(0.0, 1.0, 50)
    power = Power(box)
    for fog_model in ("lorentzian", "gaussian"):
        np.testing.assert_allclose(
            box.linear_rsd_density(field, sigma_v=-300.0, fog_model=fog_model),
            box.linear_rsd_density(field, sigma_v=300.0, fog_model=fog_model),
            rtol=1e-14)
        np.testing.assert_allclose(
            power._get_fog_damping(k_par_sq, -300.0, fog_model),
            power._get_fog_damping(k_par_sq, 300.0, fog_model), rtol=1e-14)

    def loss(sigma_v):
        return jnp.sum(fbj.linear_rsd_density(field, rsd, sigma_v=sigma_v)**2)

    with jax.enable_x64(True):
        np.testing.assert_allclose(loss(-300.0), loss(300.0), rtol=1e-14)
        slope = jax.grad(loss)
        assert slope(300.0) < 0.0
        np.testing.assert_allclose(slope(-300.0), -slope(300.0), rtol=1e-12)


def test_power_gradient_matches_numpy_finite_difference(make_box):
    # Directional derivative, with respect to the field, of a loss built
    # from weighted auto-power, its errors and weighted cross-power. Compare
    # with central differences of the NumPy estimator. Random per-shell
    # factors make the loss sensitive to each shell separately.
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    rng = np.random.default_rng(7)
    u, v, direction = rng.normal(size=(3, *box.k.shape))
    w1, w2 = rng.uniform(0.1, 1.0, size=(2, *box.k.shape))
    bins = fbj.prepare_power_bins(box)
    shell_factors = rng.uniform(0.5, 2.0, size=bins.centers.size)
    power = Power(box)

    def jax_loss(field):
        _, auto, auto_err = fbj.estimate_power_spectrum(
            field, bins, box.boxfactor, w1=w1)
        _, cross, _ = fbj.estimate_power_spectrum(
            field, bins, box.boxfactor, v, w1, w2)
        return jnp.nansum(shell_factors * (auto + auto_err + cross))

    def numpy_loss(field):
        _, auto, auto_err = power.estimate_weighted_power_spectrum(field, w1=w1)
        _, cross, _ = power.estimate_weighted_power_spectrum(field, v, w1, w2)
        return np.nansum(shell_factors * (auto + auto_err + cross))

    with jax.enable_x64(True):
        np.testing.assert_allclose(jax_loss(u), numpy_loss(u), rtol=1e-12)
        directional = jnp.vdot(jax.jit(jax.grad(jax_loss))(u), direction)
        step = 1e-6
        finite_difference = (numpy_loss(u + step * direction)
                             - numpy_loss(u - step * direction)) / (2 * step)
        np.testing.assert_allclose(directional, finite_difference, rtol=1e-7)


@pytest.mark.parametrize("nsamp", [(31, 33, 3), (32, 34, 3), (32, 33, 3)])
def test_beam_keeps_point_source_in_place_and_matches_numpy(make_box, nsamp):
    # Same check as test_beams.py for the NumPy beams: on odd, even and
    # mixed grids the smoothed point source stays on its pixel.
    box = make_box(box_scale=(300., 320., 100.), nsamp=nsamp)
    ang_x, ang_y = box.pixel_array()
    width = 2.0 * (ang_x[1] - ang_x[0])
    field = np.zeros(box.k.shape)
    field[10, 12, :] = 1.0
    with jax.enable_x64(True):
        smoothed = np.asarray(
            fbj.convolve_gaussian_beam(field, ang_x, ang_y, width))
    expected = GaussianBeamModel(box, width).convolve_fft(field)
    np.testing.assert_allclose(smoothed, expected, rtol=1e-12, atol=1e-15)
    image = smoothed[:, :, 0]
    assert np.unravel_index(np.argmax(image), image.shape) == (10, 12)
    for axis, pixel in ((1, 10), (0, 12)):
        profile = image.sum(axis=axis)
        n = profile.size
        phase = np.sum(profile * np.exp(2j * np.pi * np.arange(n) / n))
        centroid = (np.angle(phase) * n / (2 * np.pi)) % n
        assert centroid == pytest.approx(pixel, abs=1e-9)


def test_readme_example_recovers_parameters():
    # Run the README example exactly as written, so that it keeps working,
    # and check that the fit recovers the true parameters.
    readme = Path(__file__).resolve().parents[2] / "README.md"
    if not readme.exists():
        pytest.skip("README.md is not available (installed package)")
    text = readme.read_text()
    section = text[text.index("## Differentiable Gaussian-box pipeline"):]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    namespace = {}
    # The example switches on double precision globally; restore it after.
    previous_x64 = jax.config.jax_enable_x64
    try:
        exec(compile(code, str(readme), "exec"), namespace)
    finally:
        jax.config.update("jax_enable_x64", previous_x64)
    fit, truth, errors = namespace["fit"], namespace["truth"], namespace["errors"]
    assert fit.success
    assert np.all(np.abs((fit.x - truth) / errors) < 4.0)


PREDICTION_CASES = [
    # (kind, keyword arguments for both the NumPy and JAX predictors)
    ("hi", dict(bias=1.6, Tb=0.2, sigdeg=1.0)),
    ("hi", dict(bias=1.6, Tb=0.2, sigdeg=0.0, fog_model="gaussian")),
    ("hi", dict(bias=1.6, Tb=0.2, sigdeg=1.0, rsd=False)),
    ("galaxy", dict(bias=1.2, MAS="NGP")),
    ("galaxy", dict(bias=1.2, MAS="CIC", fog_model="Gaussian")),
    ("galaxy", dict(bias=1.2, MAS=None, rsd=False)),
    ("cross", dict(bias_HI=1.6, bias_gal=1.2, Tb=0.2, sigdeg=1.0, MAS="CIC")),
    ("cross", dict(bias_HI=1.6, bias_gal=1.2, Tb=0.2, sigdeg=0.5,
                   MAS="NGP", fog_model="none")),
    ("cross", dict(bias_HI=1.6, bias_gal=1.2, Tb=0.2, sigdeg=1.0,
                   MAS=None, rsd=False)),
]


def _predictors(box):
    power = Power(box)
    return {
        "hi": (power.predict_hi_power_spectrum, fbj.predict_hi_power_spectrum),
        "galaxy": (power.predict_galaxy_power_spectrum,
                   fbj.predict_galaxy_power_spectrum),
        "cross": (power.predict_cross_spectrum, fbj.predict_cross_spectrum),
    }


@pytest.mark.parametrize("kind, kwargs", PREDICTION_CASES)
def test_predictions_match_numpy(make_box, theory, kind, kwargs):
    box = make_box(box_scale=(600., 700., 800.), nsamp=(24, 25, 26))
    km, pkm = theory(box)
    inputs = fbj.prepare_prediction(box)
    numpy_predict, jax_predict = _predictors(box)[kind]
    expected = numpy_predict(km, pkm, **kwargs)
    with jax.enable_x64(True):
        got = jax_predict(km, pkm, inputs, **kwargs)
    for g, e in zip(got, expected):
        np.testing.assert_allclose(g, e, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("sigma_nl", [0.0, 300.0])
def test_matter_prediction_matches_numpy(make_box, sigma_nl):
    box = make_box(nsamp=8)
    k = np.logspace(-3, 0, 60)
    _, expected = Power(box).predict_matter_power_spectrum(
        k, rsd=True, sigma_nl=sigma_nl)
    _, pk = Power(box).predict_matter_power_spectrum(k, rsd=False)
    rsd = fbj.prepare_rsd(box)
    with jax.enable_x64(True):
        got = fbj.predict_matter_power_spectrum(
            k, pk, rsd.growth_rate, rsd.aH, sigma_nl=sigma_nl)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_prediction_rejects_unknown_options(make_box, theory):
    box = make_box(nsamp=8)
    km, pkm = theory(box)
    inputs = fbj.prepare_prediction(box)
    with pytest.raises(ValueError, match="MAS"):
        fbj.predict_galaxy_power_spectrum(km, pkm, inputs, 1.2, MAS="TSC")
    with pytest.raises(ValueError, match="fog_model"):
        fbj.predict_galaxy_power_spectrum(km, pkm, inputs, 1.2, fog_model="cauchy")


@pytest.mark.parametrize("kind, params, steps", [
    # bias, Tb, sigdeg, sigma_nl
    ("hi", (1.6, 0.2, 1.0, 300.0), (1e-6, 1e-7, 1e-6, 1e-3)),
    # bias, sigma_nl
    ("galaxy", (1.2, 300.0), (1e-6, 1e-3)),
    # bias_HI, bias_gal, Tb, sigdeg, sigma_nl
    ("cross", (1.6, 1.2, 0.2, 1.0, 300.0), (1e-6, 1e-6, 1e-7, 1e-6, 1e-3)),
])
def test_prediction_gradients_match_numpy(make_box, theory, kind, params, steps):
    # Gradient of a weighted sum over shells of the prediction (and its
    # within-shell spread) with respect to the model parameters and the
    # tabulated P(k), against central differences of the NumPy predictor.
    box = make_box(box_scale=(600., 700., 800.), nsamp=(16, 17, 18))
    km, pkm = theory(box)
    inputs = fbj.prepare_prediction(box)
    numpy_predict, jax_predict = _predictors(box)[kind]
    extra = {"galaxy": dict(MAS="CIC"), "cross": dict(MAS="CIC")}.get(kind, {})
    names = {"hi": ("bias", "Tb", "sigdeg", "sigma_nl"),
             "galaxy": ("bias", "sigma_nl"),
             "cross": ("bias_HI", "bias_gal", "Tb", "sigdeg", "sigma_nl")}[kind]
    factors = np.random.default_rng(8).uniform(0.5, 2.0, inputs.bins.centers.size)

    def numpy_loss(values, spectrum):
        _, model, spread = numpy_predict(km, spectrum, **dict(zip(names, values)), **extra)
        return np.nansum(factors * (model + spread))

    def jax_loss(values, spectrum):
        _, model, spread = jax_predict(km, spectrum, inputs,
                                       **dict(zip(names, values)), **extra)
        return jnp.nansum(factors * (model + spread))

    with jax.enable_x64(True):
        values = np.array(params, dtype=float)
        grad_params, grad_pk = jax.jit(jax.grad(jax_loss, argnums=(0, 1)))(values, pkm)
        for i, step in enumerate(steps):
            shift = np.zeros_like(values)
            shift[i] = step
            fd = (numpy_loss(values + shift, pkm)
                  - numpy_loss(values - shift, pkm)) / (2 * step)
            np.testing.assert_allclose(grad_params[i], fd, rtol=1e-6)
        direction = np.random.default_rng(9).normal(size=pkm.shape) * pkm
        step = 1e-6
        fd = (numpy_loss(values, pkm + step * direction)
              - numpy_loss(values, pkm - step * direction)) / (2 * step)
        np.testing.assert_allclose(jnp.vdot(grad_pk, direction), fd, rtol=1e-6)


def test_lognormal_matches_numpy_with_gradient(make_box):
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    rng = np.random.default_rng(10)
    field, direction = 0.5 * rng.normal(size=(2, *box.k.shape))
    weights = rng.normal(size=box.k.shape)
    with jax.enable_x64(True):
        np.testing.assert_allclose(fbj.lognormal(field), box.lognormal(field),
                                   rtol=1e-12, atol=1e-14)

        def loss(f):
            return jnp.sum(weights * fbj.lognormal(f))

        directional = jnp.vdot(jax.grad(loss)(field), direction)
    step = 1e-6
    finite_difference = (np.sum(weights * box.lognormal(field + step * direction))
                         - np.sum(weights * box.lognormal(field - step * direction))
                         ) / (2 * step)
    np.testing.assert_allclose(directional, finite_difference, rtol=1e-7)


def test_hi_mock_matches_numpy_pipeline_with_gradients(make_box):
    # Same steps as tracers.generate_hi_mock, applied with the NumPy methods
    # to the same Gaussian field (the NumPy function draws its own).
    from fastbox.tracers import HITracer
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    pk = box.matter_power_grid(linear=True)
    tracer = HITracer(box)
    rsd = fbj.prepare_rsd(box)
    with jax.enable_x64(True):
        white_noise = jax.random.normal(jax.random.key(4), pk.shape)
        matter = np.asarray(fbj.gaussian_density(white_noise, pk, box.boxfactor))

    def numpy_mock(bias, Tb, sigma_nl):
        delta_ln = box.lognormal(matter * bias)
        delta_s = box.linear_rsd_density(delta_x=delta_ln, sigma_v=sigma_nl,
                                         fog_model="gaussian")
        return Tb * (1. + delta_s)

    params = np.array([tracer.bias_HI(), tracer.signal_amplitude(), 120.0])
    weights = np.random.default_rng(11).normal(size=pk.shape)

    def jax_loss(p):
        cube = fbj.generate_hi_mock(white_noise, pk, box.boxfactor, rsd, *p)
        return jnp.sum(weights * cube)

    with jax.enable_x64(True):
        np.testing.assert_allclose(
            fbj.generate_hi_mock(white_noise, pk, box.boxfactor, rsd, *params),
            numpy_mock(*params), rtol=1e-12)
        derivative = jax.jit(jax.grad(jax_loss))(params)
    for i, step in enumerate((1e-6, 1e-7, 1e-3)):
        shift = np.zeros(3)
        shift[i] = step
        fd = (np.sum(weights * numpy_mock(*(params + shift)))
              - np.sum(weights * numpy_mock(*(params - shift)))) / (2 * step)
        np.testing.assert_allclose(derivative[i], fd, rtol=1e-6)


def test_tracer_formulas_work_with_jax(make_box):
    # The HI and generic tracer formulas are plain arithmetic, so they take
    # JAX values directly; check their gradients against finite differences.
    # (The 'hall' Tb formula calls pyCCL with the redshift, so it is only
    # differentiable with respect to its parameters, not z.)
    from fastbox.tracers import HITracer, TracerModel
    box = make_box(nsamp=8)
    cases = {
        "bias_HI wrt bHI0": (lambda b: HITracer(box, bHI0=b).bias_HI(), 0.677105),
        "bias_HI wrt z": (lambda z: HITracer(box).bias_HI(redshift=z), 0.8),
        "Omega_HI wrt OmegaHI0":
            (lambda o: HITracer(box, OmegaHI0=o).Omega_HI(), 0.000486),
        "Tb powerlaw wrt z":
            (lambda z: HITracer(box).signal_amplitude(redshift=z), 0.8),
        "Tb hall wrt OmegaHI0":
            (lambda o: HITracer(box, OmegaHI0=o).signal_amplitude(formula="hall"),
             0.000486),
        "linear_bias wrt b0": (lambda b: TracerModel(box).linear_bias(b, 0.8), 1.2),
        "linear_bias wrt z": (lambda z: TracerModel(box).linear_bias(1.2, z), 0.8),
    }
    with jax.enable_x64(True):
        for name, (f, x) in cases.items():
            step = 1e-6 * x
            fd = (f(x + step) - f(x - step)) / (2 * step)
            np.testing.assert_allclose(jax.grad(f)(x), fd, rtol=1e-8, err_msg=name)


@pytest.mark.parametrize("nsamp", [(9, 11, 13), (8, 10, 12)])
@pytest.mark.parametrize("redshift", [None, 1.3])
def test_velocity_and_potential_match_numpy(make_box, nsamp, redshift):
    box = make_box(box_scale=(305., 470., 640.), nsamp=nsamp)
    field = np.random.default_rng(12).normal(size=box.k.shape)
    inputs = fbj.prepare_fourier(box, redshift=redshift)
    with jax.enable_x64(True):
        velocity = fbj.realise_velocity(field, inputs)
        potential = fbj.realise_potential(field, inputs)
    expected = box.realise_velocity(delta_x=field, redshift=redshift, inplace=False)
    for got, exp in zip(velocity, expected):
        np.testing.assert_allclose(got, exp, rtol=1e-12, atol=1e-10)
        # Real in configuration space (Nyquist modes handled as in NumPy)
        assert np.max(np.abs(np.fft.ifftn(got).imag)) < 1e-10 * np.max(np.abs(got))
    np.testing.assert_allclose(
        potential, box.realise_potential(delta_x=field, inplace=False),
        rtol=1e-12, atol=1e-14)


def test_velocity_gradients_through_background(make_box):
    # The velocity is proportional to f aH, so the derivative of a linear
    # functional with respect to either is the functional over that value.
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    field = np.random.default_rng(13).normal(size=box.k.shape)
    weights = np.random.default_rng(14).normal(size=(3, *box.k.shape))
    inputs = fbj.prepare_fourier(box)

    def loss(growth_rate, aH):
        components = fbj.realise_velocity(
            field, inputs._replace(growth_rate=growth_rate, aH=aH))
        return sum(jnp.sum(w * jnp.fft.ifftn(v).real)
                   for w, v in zip(weights, components))

    with jax.enable_x64(True):
        point = (float(inputs.growth_rate), float(inputs.aH))
        value = loss(*point)
        d_f, d_aH = jax.grad(loss, argnums=(0, 1))(*point)
        np.testing.assert_allclose(d_f, value / point[0], rtol=1e-12)
        np.testing.assert_allclose(d_aH, value / point[1], rtol=1e-12)


def test_smooth_field_matches_numpy_and_keeps_mean(make_box):
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    field = np.random.default_rng(15).normal(size=box.k.shape)
    field -= field.mean()
    field_k = np.fft.fftn(field)
    inputs = fbj.prepare_fourier(box)
    with jax.enable_x64(True):
        np.testing.assert_allclose(fbj.smooth_field(field_k, inputs, 20.0),
                                   box.smooth_field(field_k, 20.0),
                                   rtol=1e-12, atol=1e-14)
        # A constant offset survives smoothing (W(0) = 1); NumPy drops it
        shifted = fbj.smooth_field(np.fft.fftn(field + 3.0), inputs, 20.0)
        np.testing.assert_allclose(np.mean(shifted.real), 3.0, rtol=1e-12)
        weights = np.random.default_rng(16).normal(size=box.k.shape)

        def loss(R):
            return jnp.sum(weights * fbj.smooth_field(field_k, inputs, R).real)

        derivative = jax.grad(loss)(20.0)
    step = 1e-4
    fd = (np.sum(weights * box.smooth_field(field_k, 20.0 + step).real)
          - np.sum(weights * box.smooth_field(field_k, 20.0 - step).real)) / (2 * step)
    np.testing.assert_allclose(derivative, fd, rtol=1e-7)


def test_tophat_window_limit_and_gradient():
    with jax.enable_x64(True):
        # Below the switch to the series, the closed form loses precision
        # to cancellation, so compare with the series to next order there.
        small = np.array([0.0, 1e-4, 5e-4, 9.9e-4])
        np.testing.assert_allclose(fbj._tophat_window(small),
                                   1.0 - small**2 / 10.0 + small**4 / 280.0,
                                   rtol=1e-14)
        large = np.array([1.01e-3, 2e-3, 0.5, 3.0])
        np.testing.assert_allclose(
            fbj._tophat_window(large),
            3.0 * (np.sin(large) - large * np.cos(large)) / large**3, rtol=1e-9)
        x = jnp.array([0.0, 5e-4, 2e-3, 0.5, 3.0])
        slope = jax.vmap(jax.grad(fbj._tophat_window))(x)
        assert np.all(np.isfinite(slope)) and slope[0] == 0.0


def test_apply_transfer_fn_matches_numpy_with_gradient(make_box):
    box = make_box(box_scale=(305., 470., 640.), nsamp=(9, 10, 11))
    field_k = np.fft.fftn(np.random.default_rng(17).normal(size=box.k.shape))
    inputs = fbj.prepare_fourier(box)
    weights = np.random.default_rng(18).normal(size=box.k.shape)

    def transfer(scale):
        # Anisotropic Gaussian, finite everywhere (works for NumPy and JAX)
        return lambda k_perp, k_par: jnp.exp(-(k_perp * scale)**2 - 0.5 * (k_par * scale)**2)

    with jax.enable_x64(True):
        np.testing.assert_allclose(
            fbj.apply_transfer_fn(field_k, inputs, transfer(15.0)),
            box.apply_transfer_fn(field_k, transfer(15.0)), rtol=1e-12, atol=1e-14)

        def loss(scale):
            return jnp.sum(weights * fbj.apply_transfer_fn(field_k, inputs,
                                                           transfer(scale)).real)

        derivative = jax.grad(loss)(15.0)
        step = 1e-5
        fd = (np.sum(weights * np.asarray(box.apply_transfer_fn(field_k, transfer(15.0 + step))).real)
              - np.sum(weights * np.asarray(box.apply_transfer_fn(field_k, transfer(15.0 - step))).real)
              ) / (2 * step)
    np.testing.assert_allclose(derivative, fd, rtol=1e-7)


def test_radiometer_noise_matches_numpy_with_gradients(make_box):
    from fastbox.noise import NoiseModel
    box = make_box(box_scale=(500., 500., 300.), nsamp=(25, 25, 10))  # square pixels
    inputs = fbj.prepare_noise(box)
    model = NoiseModel(box)
    params = np.array([20.0, 1000.0, 1.0, 64.0])  # Tinst, tp, fov, Ndish
    np.random.seed(5)
    unit = np.random.normal(0., 1., box.k.shape)

    def numpy_noise(p):
        np.random.seed(5)
        return model.realise_radiometer_noise(*p)

    weights = np.random.default_rng(19).normal(size=box.k.shape)
    with jax.enable_x64(True):
        np.testing.assert_allclose(fbj.realise_radiometer_noise(unit, inputs, *params),
                                   numpy_noise(params), rtol=1e-12)

        def loss(p):
            return jnp.sum(weights * fbj.realise_radiometer_noise(unit, inputs, *p))

        derivative = jax.grad(loss)(params)
    for i in range(4):
        shift = np.zeros(4)
        shift[i] = 1e-6 * params[i]
        fd = (np.sum(weights * numpy_noise(params + shift))
              - np.sum(weights * numpy_noise(params - shift))) / (2 * shift[i])
        np.testing.assert_allclose(derivative[i], fd, rtol=1e-7)


def test_radiometer_noise_uses_full_pixel_solid_angle(make_box):
    # Non-square pixels: the rms scales with 1/sqrt(dtheta_x dtheta_y)
    square = make_box(box_scale=(500., 500., 300.), nsamp=(25, 25, 10))
    tall = make_box(box_scale=(500., 1000., 300.), nsamp=(25, 25, 10))
    unit = np.ones(square.k.shape)
    with jax.enable_x64(True):
        ratio = (fbj.realise_radiometer_noise(unit, fbj.prepare_noise(tall), 20., 1000., 1., 64)
                 / fbj.realise_radiometer_noise(unit, fbj.prepare_noise(square), 20., 1000., 1., 64))
    np.testing.assert_allclose(ratio, 1.0 / np.sqrt(2.0), rtol=1e-6)


def test_hitmap_noise_matches_numpy_with_gradient(make_box):
    from fastbox.meerklass import hitmap_thermal_noise
    box = make_box(nsamp=(12, 13, 14))
    rng = np.random.default_rng(20)
    hits = rng.integers(0, 50, size=box.k.shape).astype(float)
    mask = rng.uniform(size=box.k.shape[:2]) > 0.2
    frequency = np.linspace(971.0, 1023.0, box.k.shape[2])
    unit = np.random.default_rng(6).standard_normal(hits.shape)
    weights = rng.normal(size=box.k.shape)
    with jax.enable_x64(True):
        got = fbj.hitmap_thermal_noise(unit, hits, mask, frequency, t_sample_s=2.0)
        np.testing.assert_allclose(
            got, hitmap_thermal_noise(box, hits, mask, frequency, t_sample_s=2.0, seed=6),
            rtol=1e-12)
        assert np.all(np.asarray(got)[(hits == 0) | ~mask[..., None]] == 0.0)

        def loss(t):
            return jnp.sum(weights * fbj.hitmap_thermal_noise(unit, hits, mask, frequency, t))

        derivative = jax.grad(loss)(2.0)
    step = 1e-6
    fd = (np.sum(weights * hitmap_thermal_noise(box, hits, mask, frequency, 2.0 + step, seed=6))
          - np.sum(weights * hitmap_thermal_noise(box, hits, mask, frequency, 2.0 - step, seed=6))
          ) / (2 * step)
    np.testing.assert_allclose(derivative, fd, rtol=1e-7)


def _foreground_cube(shape, seed, ncomp=3, noise=0.05):
    """Smooth power-law spectra with varying amplitudes, plus white noise."""
    rng = np.random.default_rng(seed)
    nu = np.linspace(0.9, 1.1, shape[-1])
    cube = noise * rng.normal(size=shape)
    for beta in (-2.7, -2.1, -0.5)[:ncomp]:
        amp = rng.lognormal(sigma=0.3, size=shape[:2])
        cube += amp[..., None] * nu**beta
    return cube


def _directional_fd(fn, x, direction, step=1e-6):
    return (fn(x + step * direction) - fn(x - step * direction)) / (2 * step)


def test_mean_spectrum_filter_works_with_jax_as_it_is():
    from fastbox.filters import mean_spectrum_filter
    rng = np.random.default_rng(30)
    field, weights = rng.normal(size=(2, 6, 7, 8))
    with jax.enable_x64(True):
        np.testing.assert_allclose(jax.jit(mean_spectrum_filter)(field),
                                   mean_spectrum_filter(field), rtol=1e-12)
        # Linear and self-adjoint, so the gradient is the filtered weights
        derivative = jax.grad(lambda x: jnp.sum(weights * mean_spectrum_filter(x)))(field)
    np.testing.assert_allclose(derivative, mean_spectrum_filter(weights), atol=1e-14)


@pytest.mark.parametrize("shape", [(9, 11, 5), (8, 10, 4)])
def test_angular_bandpass_matches_numpy_with_gradient(shape):
    from fastbox.filters import angular_bandpass_filter
    rng = np.random.default_rng(31)
    field, weights = rng.normal(size=(2,) + shape)
    expected = angular_bandpass_filter(field, 0.1, 0.35, d=0.5)
    assert np.max(np.abs(expected.imag)) < 1e-14
    with jax.enable_x64(True):
        got = jax.jit(fbj.angular_bandpass_filter, static_argnums=(3,))(field, 0.1, 0.35, 0.5)
        assert not jnp.iscomplexobj(got)
        np.testing.assert_allclose(got, expected.real, rtol=1e-12, atol=1e-14)
        complex_field = field + 1j * weights
        np.testing.assert_allclose(fbj.angular_bandpass_filter(complex_field, 0.1, 0.35, 0.5),
                                   angular_bandpass_filter(complex_field, 0.1, 0.35, d=0.5),
                                   rtol=1e-12, atol=1e-14)
        derivative = jax.grad(
            lambda x: jnp.sum(weights * fbj.angular_bandpass_filter(x, 0.1, 0.35, 0.5)))(field)
    np.testing.assert_allclose(derivative, angular_bandpass_filter(weights, 0.1, 0.35, d=0.5).real,
                               atol=1e-13)


@pytest.mark.parametrize("nmodes", [0, 3])
def test_pca_filter_matches_numpy_with_gradient(nmodes):
    from fastbox.filters import pca_filter
    field = _foreground_cube((10, 9, 16), seed=32)
    rng = np.random.default_rng(33)
    direction, weights = rng.normal(size=(2,) + field.shape)
    with jax.enable_x64(True):
        np.testing.assert_allclose(jax.jit(fbj.pca_filter, static_argnums=1)(field, nmodes),
                                   pca_filter(field, nmodes), rtol=0, atol=1e-11)
        _, tangent = jax.jvp(lambda x: jnp.sum(weights * fbj.pca_filter(x, nmodes)),
                             (field,), (direction,))
    fd = _directional_fd(lambda x: np.sum(weights * pca_filter(x, nmodes)), field, direction)
    np.testing.assert_allclose(tangent, fd, rtol=1e-6)


def test_pca_gradient_with_rank_deficient_covariance():
    # 3x3 pixels and 20 channels: the covariance has rank 8, so 12
    # discarded eigenvalues are (numerically) zero
    from fastbox.filters import pca_filter
    field = _foreground_cube((3, 3, 20), seed=34)
    rng = np.random.default_rng(35)
    direction, weights = rng.normal(size=(2,) + field.shape)
    with jax.enable_x64(True):
        derivative = jax.grad(lambda x: jnp.sum(weights * fbj.pca_filter(x, 2)))(field)
    assert np.all(np.isfinite(derivative))
    fd = _directional_fd(lambda x: np.sum(weights * pca_filter(x, 2)), field, direction)
    np.testing.assert_allclose(np.sum(np.asarray(derivative) * direction), fd, rtol=1e-6)


@pytest.mark.parametrize("eigenvalues", [[1., 2., 3., 5., 5.],    # retained pair equal
                                         [1., 1., 3., 5., 6.],    # discarded pair equal
                                         [1., 2., 3., 5., 5. + 1e-12]])
def test_leading_projector_gradient_with_degenerate_eigenvalues(eigenvalues):
    # Differentiating eigh directly is wrong for the first and third cases
    # (eigenvectors within the retained pair are not unique); the projector is
    rng = np.random.default_rng(40)
    rotation, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    covariance = rotation @ np.diag(eigenvalues) @ rotation.T
    covariance = 0.5 * (covariance + covariance.T)
    tangent = rng.normal(size=(5, 5))
    tangent += tangent.T

    def numpy_projector(c):
        kept = np.linalg.eigh(c)[1][:, -2:]
        return kept @ kept.T

    with jax.enable_x64(True):
        projector, d_projector = jax.jvp(lambda c: fbj.leading_projector(c, 2),
                                         (covariance,), (tangent,))
    np.testing.assert_allclose(projector, numpy_projector(covariance), atol=1e-12)
    fd = _directional_fd(numpy_projector, covariance, tangent)
    np.testing.assert_allclose(d_projector, fd, atol=1e-8)


@pytest.mark.parametrize("nmodes", [0, 2])
def test_pca_masked_weighted_matches_numpy_with_gradient(nmodes):
    from fastbox.meerklass import pca_masked_weighted
    rng = np.random.default_rng(36)
    cube = _foreground_cube((10, 9, 16), seed=37)
    hits = rng.integers(0, 40, size=cube.shape).astype(float)
    hits[0, 0] = 0.0                     # no hits: left out
    cube[1, 2, 5] = np.nan               # non-finite: left out
    mask = rng.uniform(size=cube.shape[:2]) > 0.2
    direction, weights = rng.normal(size=(2,) + cube.shape)
    expected = pca_masked_weighted(nmodes, cube, mask, hits)
    with jax.enable_x64(True):
        compiled = jax.jit(fbj.pca_masked_weighted, static_argnums=0)
        np.testing.assert_allclose(compiled(nmodes, cube, mask, hits), expected,
                                   rtol=0, atol=1e-11)
        derivative = np.asarray(jax.grad(
            lambda x: jnp.sum(weights * fbj.pca_masked_weighted(nmodes, x, mask, hits)))(cube))
    # Left-out pixels, including the NaN one, get zero gradient
    assert np.all(np.isfinite(derivative))
    assert np.all(derivative[~mask] == 0.0) and np.all(derivative[0, 0] == 0.0)
    assert np.all(derivative[1, 2] == 0.0)
    fd = _directional_fd(lambda x: np.sum(weights * pca_masked_weighted(nmodes, x, mask, hits)),
                         cube, direction)
    np.testing.assert_allclose(np.sum(derivative * direction), fd, rtol=1e-6)


def test_pca_transfer_function_matches_numpy(make_box):
    from fastbox.filters import pca_filter, pca_transfer_function
    box = make_box(box_scale=(400., 400., 300.), nsamp=(10, 9, 16))
    data = _foreground_cube(box.k.shape, seed=38)
    cleaned = pca_filter(data, 3)
    mocks = 0.05 * np.random.default_rng(39).normal(size=(3,) + data.shape)
    queue = iter(mocks)
    expected = pca_transfer_function(data, cleaned, lambda: next(queue), box, 3, nmocks=3)
    with jax.enable_x64(True):
        got = fbj.pca_transfer_function(data, cleaned, mocks, 3,
                                        fbj.prepare_power_bins(box), box.boxfactor)
    for g, e in zip(got, expected):
        np.testing.assert_allclose(g, e, rtol=1e-8)


def _foreground_box(make_box):
    # Non-square pixels and an odd/even mix, to check axis handling
    return make_box(box_scale=(800., 1200., 300.), nsamp=(12, 15, 6))


def _seeded(fn, seed):
    np.random.seed(seed)
    return fn()


@pytest.mark.parametrize("smoothing", [None, 1.3])
def test_foreground_amp_matches_numpy_with_gradients(make_box, smoothing):
    from fastbox.foregrounds import ForegroundModel
    box = _foreground_box(make_box)
    inputs = fbj.prepare_foreground(box)
    model = ForegroundModel(box)
    shape = box.Kx[:, :, 0].shape
    np.random.seed(7)
    re, im = np.random.normal(0., 1., shape), np.random.normal(0., 1., shape)
    params = np.array([50.0, -2.4, 3.0] + ([smoothing] if smoothing else []))

    def numpy_amp(p):
        return _seeded(lambda: model.realise_foreground_amp(
            p[0], p[1], p[2], smoothing_scale=p[3] if smoothing else None), 7)

    weights = np.random.default_rng(41).normal(size=shape)
    with jax.enable_x64(True):
        def jax_amp(p):
            return fbj.realise_foreground_amp(re, im, inputs, p[0], p[1], p[2],
                                              smoothing_scale=p[3] if smoothing else None)
        np.testing.assert_allclose(jax.jit(jax_amp)(params), numpy_amp(params),
                                   rtol=1e-12, atol=1e-12)
        derivative = jax.grad(lambda p: jnp.sum(weights * jax_amp(p)))(params)
    for i in range(len(params)):
        shift = np.zeros(len(params))
        shift[i] = 1e-6 * abs(params[i])
        fd = (np.sum(weights * numpy_amp(params + shift))
              - np.sum(weights * numpy_amp(params - shift))) / (2 * shift[i])
        np.testing.assert_allclose(derivative[i], fd, rtol=1e-6)


def test_spectral_index_matches_numpy_with_gradients(make_box):
    from fastbox.foregrounds import ForegroundModel
    box = _foreground_box(make_box)
    inputs = fbj.prepare_foreground(box)
    model = ForegroundModel(box)
    unit = _seeded(lambda: np.random.normal(0., 1., box.Kx[:, :, 0].shape), 8)
    params = np.array([-2.7, 0.2, 2.1])

    def numpy_index(p):
        return _seeded(lambda: model.realise_spectral_index(*p), 8)

    weights = np.random.default_rng(42).normal(size=unit.shape)
    with jax.enable_x64(True):
        np.testing.assert_allclose(fbj.realise_spectral_index(unit, inputs, *params),
                                   numpy_index(params), rtol=1e-12)
        derivative = jax.grad(lambda p: jnp.sum(
            weights * fbj.realise_spectral_index(unit, inputs, *p)))(params)
    for i in range(3):
        # Linear in mean and std, and the kernel radius stays fixed, so a
        # larger step avoids cancellation without truncation error
        shift = np.zeros(3)
        shift[i] = 1e-4 * abs(params[i])
        fd = (np.sum(weights * numpy_index(params + shift))
              - np.sum(weights * numpy_index(params - shift))) / (2 * shift[i])
        np.testing.assert_allclose(derivative[i], fd, rtol=1e-6)


@pytest.mark.parametrize("sigma", [(0.0, 0.0), (0.7, 2.9), (3.1, 11.0), (12.0, 0.0)])
def test_periodic_gaussian_filter_matches_scipy(sigma):
    # Includes kernels wider than the grid (wrapped several times) and
    # unsmoothed axes
    from scipy.ndimage import gaussian_filter
    field = np.random.default_rng(43).normal(size=(12, 15))
    with jax.enable_x64(True):
        got = fbj._periodic_gaussian_filter(field, sigma)
    np.testing.assert_allclose(got, gaussian_filter(field, sigma=sigma, mode="wrap"),
                               rtol=1e-12, atol=1e-14)


def test_foreground_cube_matches_numpy_with_gradients(make_box):
    from fastbox.foregrounds import ForegroundModel
    box = _foreground_box(make_box)
    model = ForegroundModel(box)
    frequency = fbj.prepare_foreground(box).frequency
    rng = np.random.default_rng(44)
    amps = rng.lognormal(size=box.Kx[:, :, 0].shape)
    index_map = rng.normal(-2.7, 0.1, size=amps.shape)
    weights = rng.normal(size=box.k.shape)
    with jax.enable_x64(True):
        for index in (-2.55, index_map):
            np.testing.assert_allclose(fbj.construct_foreground_cube(amps, index, frequency, 140.),
                                       model.construct_cube(amps, index, freq_ref=140.),
                                       rtol=1e-12)
        derivative = jax.grad(lambda p: jnp.sum(weights * fbj.construct_foreground_cube(
            amps, p[0], frequency, p[1])))(np.array([-2.55, 140.]))
    for i, shift in enumerate(([1e-6, 0.], [0., 1e-4])):
        shift = np.array(shift)
        plus, minus = np.array([-2.55, 140.]) + shift, np.array([-2.55, 140.]) - shift
        fd = (np.sum(weights * model.construct_cube(amps, plus[0], freq_ref=plus[1]))
              - np.sum(weights * model.construct_cube(amps, minus[0], freq_ref=minus[1]))
              ) / (2 * shift[i])
        np.testing.assert_allclose(derivative[i], fd, rtol=1e-7)


def _mesh_setup(make_box, seed=50, n_objects=400):
    from fastbox.tracers import GalaxyTracer
    box = make_box(box_scale=(300., 400., 500.), nsamp=(6, 7, 8))
    rng = np.random.default_rng(seed)
    size = np.array([box.Lx, box.Ly, box.Lz])
    # Include positions outside the box, to check the periodic wrap
    positions = rng.uniform(-0.5, 1.5, size=(n_objects, 3)) * size
    return box, GalaxyTracer(box, vol_density=1e-3), positions, tuple(size)


@pytest.mark.parametrize("method", ["NGP", "cic"])
@pytest.mark.parametrize("overdensity", [False, True])
def test_mesh_assignment_matches_numpy(make_box, method, overdensity):
    box, tracer, positions, size = _mesh_setup(make_box)
    shape = box.k.shape
    numpy_assign = tracer._assign_ngp if method == "NGP" else tracer._assign_cic
    with jax.enable_x64(True):
        got = jax.jit(fbj.assign_to_mesh, static_argnums=(1, 2, 3, 5))(
            positions, size, shape, method, None, overdensity)
    np.testing.assert_allclose(got, numpy_assign(positions, overdensity), rtol=1e-12, atol=1e-12)
    if not overdensity:
        np.testing.assert_allclose(np.sum(np.asarray(got)), len(positions), rtol=1e-12)


def test_mesh_assignment_gradients(make_box):
    box, tracer, positions, size = _mesh_setup(make_box)
    shape = box.k.shape
    rng = np.random.default_rng(51)
    grid_weights = rng.normal(size=shape)
    direction = rng.normal(size=positions.shape)
    object_weights = rng.uniform(0.5, 1.5, size=len(positions))
    with jax.enable_x64(True):
        # CIC: gradient with respect to positions, vs NumPy finite differences
        _, tangent = jax.jvp(lambda p: jnp.sum(grid_weights * fbj.assign_to_mesh(p, size, shape)),
                             (positions,), (direction,))
        # NGP: linear in the object weights, so the gradient is the grid
        # value at each object's cell
        weight_grad = jax.grad(lambda w: jnp.sum(grid_weights * fbj.assign_to_mesh(
            positions, size, shape, "NGP", w)))(object_weights)
        with pytest.raises(ValueError):
            fbj.assign_to_mesh(positions, size, shape, "TSC")
    fd = _directional_fd(lambda p: np.sum(grid_weights * tracer._assign_cic(p)),
                         positions, direction)
    np.testing.assert_allclose(tangent, fd, rtol=1e-6)
    cells = tuple(np.floor((positions[:, i] % size[i]) / (size[i] / shape[i])).astype(int)
                  for i in range(3))
    np.testing.assert_allclose(weight_grad, grid_weights[cells], rtol=1e-12)


@pytest.mark.parametrize("sigma_nl", [0.0, 150.0])
def test_particle_rsd_matches_numpy_with_gradients(make_box, sigma_nl):
    box, tracer, positions, size = _mesh_setup(make_box)
    box.realise_density()
    velocity_z = np.fft.ifftn(box.realise_velocity(delta_x=box.delta_x, inplace=False)[2]).real
    aH = fbj.prepare_rsd(box).aH
    unit = _seeded(lambda: np.random.normal(0., 1., len(positions)), 9)

    def numpy_rsd(p, s):
        return _seeded(lambda: tracer.apply_rsd(p, sigma_nl=s), 9)

    weights = np.random.default_rng(52).normal(size=len(positions))
    with jax.enable_x64(True):
        got = fbj.apply_rsd(positions, velocity_z, size, aH, unit, sigma_nl)
        np.testing.assert_allclose(got, numpy_rsd(positions, sigma_nl), rtol=1e-12)
        d_sigma = jax.grad(lambda s: jnp.sum(
            weights * fbj.apply_rsd(positions, velocity_z, size, aH, unit, s)[:, 2]))(sigma_nl)
    fd = (np.sum(weights * numpy_rsd(positions, sigma_nl + 1e-3)[:, 2])
          - np.sum(weights * numpy_rsd(positions, sigma_nl - 1e-3)[:, 2])) / 2e-3
    np.testing.assert_allclose(d_sigma, fd, rtol=1e-6)


@pytest.mark.parametrize("sigma_nl", [0.0, 200.0])
def test_rsd_remap_matches_numpy_with_gradients(make_box, sigma_nl):
    box = make_box(box_scale=(300., 400., 500.), nsamp=(6, 7, 16))
    np.random.seed(12)
    delta = box.realise_density()
    velocity_z = np.fft.ifftn(box.realise_velocity(delta_x=delta, inplace=False)[2]).real
    aH = fbj.prepare_rsd(box).aH
    unit = _seeded(lambda: np.random.normal(0., 1., delta.shape), 10)

    def numpy_remap(d, v, s):
        return _seeded(lambda: box.interpolated_rsd_density(delta_x=d, velocity_z=v, sigma_nl=s), 10)

    rng = np.random.default_rng(53)
    weights, d_delta, d_velocity = rng.normal(size=(3,) + delta.shape)
    d_velocity *= 50.0
    with jax.enable_x64(True):
        def loss(d, v, s):
            return jnp.sum(weights * fbj.remap_rsd_density(d, v, box.Lz, aH, unit, s))
        np.testing.assert_allclose(
            jax.jit(fbj.remap_rsd_density)(delta, velocity_z, box.Lz, aH, unit, sigma_nl),
            numpy_remap(delta, velocity_z, sigma_nl), rtol=1e-12, atol=1e-12)
        _, tangent = jax.jvp(loss, (delta, velocity_z, sigma_nl), (d_delta, d_velocity, 1.0))
    fd = _directional_fd(
        lambda t: np.sum(weights * numpy_remap(delta + t * d_delta, velocity_z + t * d_velocity,
                                               sigma_nl + t)), 0.0, 1.0)
    np.testing.assert_allclose(tangent, fd, rtol=1e-6)


@pytest.mark.parametrize("lognormal", [False, True])
def test_expected_counts_reproduce_numpy_halo_counts(make_box, lognormal):
    # NumPy only returns the Poisson draw, so compare draws from the same seed
    from fastbox.halos import HaloDistribution
    box = make_box(box_scale=(300., 400., 500.), nsamp=(6, 7, 8))
    np.random.seed(13)
    delta = box.realise_density()
    nbar = np.linspace(1e-3, 3e-3, 8)          # varies along z
    bias = 1.8
    voxel_volume = box.Lx * box.Ly * box.Lz / np.prod(box.k.shape)
    halos = HaloDistribution(box, (1e12, 1e14), 5)
    expected_draw = _seeded(lambda: halos.halo_count_field(delta, nbar, bias, lognormal), 14)
    with jax.enable_x64(True):
        mean = np.asarray(fbj.expected_counts(delta, nbar, voxel_volume, bias, lognormal))
    assert np.all(mean >= 0.0)
    if not lognormal:
        assert np.any(1.0 + bias * delta < 0.0)  # the clip is exercised
    np.testing.assert_array_equal(_seeded(lambda: np.random.poisson(mean), 14), expected_draw)


def test_expected_counts_reproduce_numpy_galaxy_catalogue(make_box):
    from fastbox.tracers import GalaxyTracer
    box = make_box(box_scale=(300., 400., 500.), nsamp=(6, 7, 8))
    np.random.seed(15)
    delta = box.realise_density()
    tracer = GalaxyTracer(box, vol_density=2e-3)
    voxel_volume = box.Lx * box.Ly * box.Lz / np.prod(box.k.shape)
    catalogue = _seeded(lambda: tracer.generate_catalogue(delta), 16)
    with jax.enable_x64(True):
        mean = np.asarray(fbj.expected_counts(delta, 2e-3, voxel_volume))
    counts = _seeded(lambda: np.random.poisson(mean), 16)
    np.testing.assert_array_equal(tracer._assign_ngp(catalogue), counts)


def test_poisson_likelihood_matches_scipy_with_gradients(make_box):
    from scipy.stats import poisson
    box = make_box(box_scale=(300., 400., 500.), nsamp=(6, 7, 8))
    np.random.seed(17)
    delta = box.realise_density()
    voxel_volume = box.Lx * box.Ly * box.Lz / np.prod(box.k.shape)
    with jax.enable_x64(True):
        truth = np.asarray(fbj.expected_counts(delta, 2e-3, voxel_volume, bias=1.5))
    counts = np.random.default_rng(18).poisson(truth)
    keep = truth > 0
    with jax.enable_x64(True):
        np.testing.assert_allclose(fbj.poisson_log_likelihood(counts, truth),
                                   np.sum(poisson.logpmf(counts[keep], truth[keep])), rtol=1e-12)
        # Gradient with respect to the expected counts is n / lambda - 1
        grad = jax.grad(lambda lam: fbj.poisson_log_likelihood(counts, lam))(truth)
        np.testing.assert_allclose(np.asarray(grad)[keep], counts[keep] / truth[keep] - 1.0,
                                   rtol=1e-12)
        assert np.all(np.asarray(grad)[~keep] == 0.0)
        assert fbj.poisson_log_likelihood(np.array([1.0]), np.array([0.0])) == -np.inf

        def loss(b):
            return fbj.poisson_log_likelihood(counts, fbj.expected_counts(delta, 2e-3, voxel_volume, b))

        d_bias = jax.grad(loss)(1.5)
        fd = (loss(1.5 + 1e-5) - loss(1.5 - 1e-5)) / 2e-5
    np.testing.assert_allclose(d_bias, fd, rtol=1e-6)


def test_forecast_formulas_work_with_jax_as_they_are():
    from fastbox import forecast
    rng = np.random.default_rng(60)
    ells = np.arange(20., 400., 20.)
    cl = rng.uniform(0.5, 2.0, size=(5, ells.size))
    params = np.array([0.1, 30.0, 1.2])  # fsky, Tsys, z

    def numpy_value(p):
        expt = dict(forecast.inst_gbt, fsky=p[0], Tsys=p[1])
        return (np.sum(forecast.fisher_bandpowers(ells, 20., p[0], *cl)) * forecast.sigmaT(expt)
                + forecast.Tb(p[2]) * forecast.bias_HI(p[2]) * forecast.bias_gal(p[2]))

    with jax.enable_x64(True):
        value, derivative = jax.value_and_grad(numpy_value)(params)
    np.testing.assert_allclose(value, numpy_value(params), rtol=1e-12)
    for i in range(3):
        shift = np.zeros(3)
        shift[i] = 1e-6 * params[i]
        fd = (numpy_value(params + shift) - numpy_value(params - shift)) / (2 * shift[i])
        np.testing.assert_allclose(derivative[i], fd, rtol=1e-7)


@pytest.mark.parametrize("expt_name", ["inst_gbt", "inst_hirax"])
@pytest.mark.parametrize("kmax_cutoff", [False, True])
def test_noise_im_matches_numpy_with_gradients(make_box, expt_name, kmax_cutoff):
    from fastbox import forecast
    default_cosmo = make_box(nsamp=4).cosmo  # a ccl.Cosmology
    base = getattr(forecast, expt_name)
    ells = np.arange(10., 600., 7.)
    zmin, zmax = np.array([0.6, 0.9]), np.array([0.7, 1.0])
    keys = ["Tsys", "ttot", "fsky", "D" if base["type"] == "dish" else "d_max"]
    params = np.array([base[k] for k in keys])

    def expt_of(p):
        return dict(base, **dict(zip(keys, p)))

    expected = forecast.noise_im(default_cosmo, expt_of(params), ells, zmin, zmax, kmax_cutoff)
    assert np.any(expected == forecast.INF_NOISE) == (kmax_cutoff or base["type"] == "interferometer")
    finite = expected < forecast.INF_NOISE
    weights = np.random.default_rng(61).uniform(size=expected.shape) * finite
    with jax.enable_x64(True):
        np.testing.assert_allclose(
            fbj.noise_im(default_cosmo, expt_of(params), ells, zmin, zmax, kmax_cutoff),
            expected, rtol=1e-12)
        derivative = jax.grad(lambda p: jnp.sum(weights * fbj.noise_im(
            default_cosmo, expt_of(p), ells, zmin, zmax, kmax_cutoff)))(params)
        with pytest.raises(NotImplementedError):
            fbj.noise_im(default_cosmo, dict(base, type="phased_array"), ells, zmin, zmax)
    for i in range(len(params)):
        shift = np.zeros(len(params))
        shift[i] = 1e-6 * params[i]
        fd = (np.sum(weights * forecast.noise_im(default_cosmo, expt_of(params + shift), ells,
                                                 zmin, zmax, kmax_cutoff))
              - np.sum(weights * forecast.noise_im(default_cosmo, expt_of(params - shift), ells,
                                                   zmin, zmax, kmax_cutoff))) / (2 * shift[i])
        np.testing.assert_allclose(derivative[i], fd, rtol=1e-6)
