import numpy as np
import pytest

from fastbox.beams import GaussianBeamModel

# Odd, even and mixed transverse grid sizes. The line-of-sight size is
# irrelevant to the beam and kept small.
GRIDS = [(31, 33, 3), (32, 34, 3), (32, 33, 3)]


def _circular_centroid(profile):
    """Centroid of a 1D periodic profile, in pixels."""
    n = profile.size
    phase = np.sum(profile * np.exp(2j * np.pi * np.arange(n) / n))
    return (np.angle(phase) * n / (2 * np.pi)) % n


@pytest.fixture
def beam_for(make_box):
    def _beam(nsamp, width_px=2.0):
        box = make_box(box_scale=(300., 320., 100.), nsamp=nsamp)
        ang_x, _ = box.pixel_array()
        return box, GaussianBeamModel(box, width_px * (ang_x[1] - ang_x[0]))
    return _beam


@pytest.mark.parametrize("nsamp", GRIDS)
@pytest.mark.parametrize("method", ["convolve_fft", "convolve_real"])
def test_beam_keeps_point_source_in_place(beam_for, nsamp, method):
    # A point source must stay centred on its pixel after smoothing. Before
    # the kernel was sampled at whole-pixel offsets, even-length axes shifted
    # it by half a pixel (in opposite directions for the two methods).
    box, beam = beam_for(nsamp)
    field = np.zeros(box.k.shape)
    field[10, 12, :] = 1.0
    smoothed = getattr(beam, method)(field)[:, :, 0]
    np.testing.assert_allclose(smoothed.sum(), 1.0, rtol=1e-12)
    assert np.unravel_index(np.argmax(smoothed), smoothed.shape) == (10, 12)
    assert _circular_centroid(smoothed.sum(axis=1)) == pytest.approx(10.0, abs=1e-9)
    assert _circular_centroid(smoothed.sum(axis=0)) == pytest.approx(12.0, abs=1e-9)


@pytest.mark.parametrize("nsamp", GRIDS)
def test_beam_fft_and_real_convolutions_agree(beam_for, nsamp):
    box, beam = beam_for(nsamp)
    field = np.random.default_rng(0).normal(size=box.k.shape)
    np.testing.assert_allclose(beam.convolve_fft(field),
                               beam.convolve_real(field), atol=1e-12)


@pytest.mark.parametrize("nsamp", GRIDS)
def test_beam_kernel_is_symmetric_about_origin(beam_for, nsamp):
    # A kernel centred on the origin is real in Fourier space, so it smooths
    # without shifting. A half-pixel offset adds a phase ramp and zeroes
    # the Nyquist modes of narrow beams.
    box, beam = beam_for(nsamp, width_px=0.7)
    kernel = np.fft.ifftshift(beam.beam_cube()[:, :, 0])
    kernel_k = np.fft.fft2(kernel / kernel.sum())
    np.testing.assert_allclose(kernel_k.imag, 0.0, atol=1e-12)
    assert np.all(kernel_k.real > 0.0)


def test_kernel_offsets_match_pixel_array_on_odd_grids(beam_for):
    # Odd grids already had a pixel at the box centre, so nothing changes.
    box, beam = beam_for((31, 33, 3))
    for offsets, centres in zip(beam.kernel_offsets(), box.pixel_array()):
        np.testing.assert_allclose(offsets, centres, atol=1e-15)
