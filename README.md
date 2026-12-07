# FastBox

[![Documentation Status](https://readthedocs.org/projects/fastbox/badge/?version=latest)](https://fastbox.readthedocs.io/en/latest/?badge=latest)

Fast simulations of cosmological density fields, 
subject to anisotropic filtering, biasing, 
redshift-space distortions, foregrounds etc. This 
is intended to be a fast and simple simulator for 
post-EoR 21cm intensity maps and their cross-correlation 
with galaxy samples, with enough complexity to test 
realistic cosmological analysis methods.

## Installation

`fastbox` needs Python 3.10 or later. To install it, run `pip install .` from the repository directory. The following are required dependencies, which `pip` installs automatically:

* `numpy>=1.18`
* `scipy>=1.5`
* `matplotlib>=2.2`
* `scikit-learn`
* `scikit-image`
* `tqdm`
* `pyccl`

The following optional dependencies are needed for some of the foreground modelling and filtering functions to work:

* `healpy`
* `lmfit`
* `multiprocessing`
* `GPy`

## INSTALLATION IN A CONDA ENVIRONMENT

```bash
conda create -n fast-env python=3.12 pyccl scikit-learn scikit-image healpy lmfit -c conda-forge -y

git clone https://github.com/philbull/FastBox.git

cd FastBox

pip install .
```

If you want to use katbeam model:

```bash
pip install git+https://github.com/ska-sa/katbeam.git
```

## Differentiable Gaussian-box pipeline

`fastbox.jax_backend` has JAX versions of the FastBox simulation and analysis
steps (density and velocity fields, redshift-space distortions, HI mocks,
beams, foregrounds, noise, PCA cleaning, power spectra and their models, mesh
assignment, expected counts and forecast noise), so a likelihood built from
them can be differentiated with `jax.grad` and compiled with `jax.jit`. The
full list, with the NumPy code each one matches, is in
[docs/jax_backend.md](docs/jax_backend.md), and
[examples/jax_differentiability.ipynb](examples/jax_differentiability.ipynb)
shows what gradients make possible: power-spectrum fits with Fisher errors,
field-level reconstruction through foreground cleaning, counts-in-cells
inference and forecast sensitivities. Install the optional JAX extra with `pip install '.[jax]'`
(JAX 0.12.1 or later, which needs Python 3.12 or later).

Prepare the box geometry and pyCCL inputs (`matter_power_grid`,
`prepare_rsd`, `pixel_array`, `prepare_power_bins`) outside JAX
transformations. The kernels only take arrays and numbers, so a differentiable
cosmology code could supply P(k), the growth rate and aH instead.

The example makes mock data from known bias, velocity dispersion and beam
width plus white noise, then recovers them by maximising a field-level
Gaussian likelihood, with errors from its Hessian:

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize
from fastbox.box import CosmoBox, default_cosmo
from fastbox import jax_backend as fbj

jax.config.update("jax_enable_x64", True)

# Fixed geometry and pyCCL inputs, prepared outside JAX transformations
box = CosmoBox(default_cosmo, redshift=0.8, box_scale=1000., nsamp=32,
               realise_now=False)
pk = box.matter_power_grid(linear=True)
rsd = fbj.prepare_rsd(box)
ang_x, ang_y = box.pixel_array()

# One matter realisation, from a fixed white-noise draw
key_signal, key_noise = jax.random.split(jax.random.key(0))
white_noise = jax.random.normal(key_signal, box.k.shape)
matter = fbj.gaussian_density(white_noise, pk, box.boxfactor)

def model(params):
    bias, sigma_v, beam_deg = params
    field = fbj.linear_rsd_density(matter, rsd, bias=bias, sigma_v=sigma_v)
    return fbj.convolve_gaussian_beam(field, ang_x, ang_y, beam_deg)

# Mock data: known parameters plus white noise
truth = np.array([1.5, 300.0, 1.0])  # bias, sigma_v (km/s), beam width (deg)
noise_rms = 0.02
data = model(truth) + noise_rms * jax.random.normal(key_noise, box.k.shape)

def neg_log_likelihood(params):
    return 0.5 * jnp.sum((data - model(params))**2) / noise_rms**2

value_and_grad = jax.jit(jax.value_and_grad(neg_log_likelihood))

def objective(params):
    value, grad = value_and_grad(params)
    return float(value), np.asarray(grad)

fit = minimize(objective, x0=[1.0, 100.0, 0.5], jac=True, method="L-BFGS-B",
               bounds=[(0.1, 5.0), (0.0, 1000.0), (0.1, 5.0)])
covariance = np.linalg.inv(jax.hessian(neg_log_likelihood)(fit.x))
errors = np.sqrt(np.diag(covariance))
print(fit.x, errors)  # about [1.500, 301.4, 0.999] +/- [0.0015, 2.7, 0.0006]
```

The example holds the matter realisation fixed and fits only the bias, RSD
and beam parameters. In a real analysis the white-noise field is unknown as
well and would be sampled too, for example with Hamiltonian Monte Carlo,
using gradients with respect to `white_noise`. To fit a power spectrum
instead of a field, `fbj.estimate_power_spectrum(field, fbj.prepare_power_bins(box), box.boxfactor)`
is differentiable too (shell membership is fixed).

The example and the tests use double precision (`jax_enable_x64`). Use it
whenever you compare results with the NumPy implementation. Catalogue
generation (Poisson draws) stays in NumPy; for inference use
`fbj.expected_counts` with `fbj.poisson_log_likelihood`.

## Current features

 - Gaussian and log-normal density fields for any cosmology
 - Redshift-space transform, linear biasing etc
 - Arbitrary anisotropic filters as a function of 
   kperp and kparallel
 - Poisson realisations of halo/galaxy samples
 - Radiometer noise and beam convolutions (FFT and direct convolution)
 - Several diffuse and point source foreground models, including GSM, Planck 
   Sky Model, and the Battye et al. point source model.
 - Foreground filtering via PCA, ICA, Kernel PCA, least-squares etc.
 - Integration with the DESC Core Cosmology Library (`pyccl`)
 - Calculate power spectra, cross spectra, correlation functions and 
   bispectra, and forward-model them on the simulation grid (`fastbox.power`)
 - Detect and generate catalogues of cosmic voids

