"""dispcor with solutions harwood wrote, whose curve is fitted again from the features."""

import numpy as np
import pytest

from harwood.core import database, dispcor, icfit, spectrum
from harwood.core.registry import get_task
from harwood.core.reidentify import reference_from
from harwood.tasks import onedspec

N = 200


def wave(x):
    return 5000.0 + 2.0 * x + 1e-3 * (x - 100.0) ** 2


def record(function="spline3", order=1, shift=0.0, **extra):
    pixel = np.linspace(8.0, 190.0, 15)
    return database.Solution(
        image="arc.ms", section=" - Ap 1", aperture=1, pixel=pixel,
        wavelength=wave(pixel) + shift, fitted=wave(pixel) + shift,
        used=np.ones(15, bool), function=function, order=order, rms=0.0,
        units="Angstroms", coordlist="",
        extra={"xrange": [1.0, float(N)], "npts": N, "shift": shift, **extra})


def solution(entry):
    return dispcor.Dispersion([(1.0, float(entry.extra["shift"]), onedspec._curve(entry))], N)


@pytest.mark.parametrize("function", ["spline3", "chebyshev", "legendre"])
def test_the_curve_goes_on_to_the_outer_edges(tmp_path, monkeypatch, function):
    # The first and last pixels end at 0.5 and N + 0.5. Stopped at 1 and N, as the spline
    # was, half of each fell outside, and with it half of the light.
    monkeypatch.chdir(tmp_path)
    entry = record(function, 1 if function == "spline3" else 3)
    ends = solution(entry)
    np.testing.assert_allclose([ends.eval(0.5), ends.eval(N + 0.5)],
                               [wave(0.5), wave(N + 0.5)], atol=1e-6)
    database.write(entry, tmp_path)
    x = np.arange(1.0, N + 1)
    spectrum.write("star.ms.fits", [spectrum.Aperture(
        number=1, centre=10.0, low=-3.0, high=3.0, pixel=x, flux=np.full(N, 100.0))])
    get_task("dispcor").run(input="star.ms.fits", output="out.fits", reference="arc.ms",
                            check=False)
    flux = spectrum.read("out.fits")[0].flux
    assert flux[[0, -1]] == pytest.approx([100.0, 100.0], rel=0.12)


def test_a_shift_is_not_added_twice():
    # What reidentify --no-refit wrote: the features where the shift left them, and the shift.
    entry = record(shift=-3.2)
    x = np.array([1.0, 50.0, 200.0])
    np.testing.assert_allclose(solution(entry)(x), wave(x) - 3.2, atol=1e-6)
    ref = reference_from(entry, (1, 1))
    np.testing.assert_allclose(ref.fit(x) + ref.shift, wave(x) - 3.2, atol=1e-6)
    # And with the curve from before the shift saved, as it is now.
    entry = record(shift=-3.2, curve=icfit.saved(reference_from(record(), (1, 1)).fit))
    np.testing.assert_allclose(solution(entry)(x), wave(x) - 3.2, atol=1e-6)
    ref = reference_from(entry, (1, 1))
    np.testing.assert_allclose(ref.fit(x) + ref.shift, wave(x) - 3.2, atol=1e-6)


@pytest.mark.parametrize(("function", "order"), [("spline3", 1), ("spline3", 4),
                                                 ("spline1", 5), ("legendre", 4),
                                                 ("chebyshev", 5)])
def test_a_curve_saved_is_the_curve(function, order):
    x = np.linspace(1.0, 100.0, 60)
    fit = icfit.fit(x, 4000 + 3 * x + 20 * np.sin(x / 17), function=function, order=order)
    curve = dispcor.Curve.from_saved(icfit.saved(fit))
    np.testing.assert_allclose([curve(v) for v in x[:-1]], fit(x)[:-1], atol=1e-7)


def _record(aperture, low, shift):
    from harwood.core import database

    return database.Solution(image="x", pixel=np.zeros(1), wavelength=np.zeros(1),
                             aperture=aperture, extra={"aplow": low, "aphigh": low + 4,
                                                       "shift": shift})


@pytest.mark.parametrize("option, wanted", [("", 2.0), ("interp", 1.5), ("nearest", 1.0)])
def test_the_shift_of_another_spectrum(option, wanted):
    """dc_refshft: the mean, the line across the slit or the nearest aperture's."""
    from harwood.tasks import onedspec

    others = [_record(1, 0, 1.0), _record(9, 80, 3.0)]
    said = []
    shift = onedspec._refshift({"REFSHFT1": f"objarc.ms {option}"}, "REFSHFT1", "arc.ms",
                               [], None, {("db", "objarc.ms"): others}, said, "obj.ms")
    assert shift(_record(3, 20, 0.0)) == pytest.approx(wanted)
    assert "shift = 2., rms = 1." in said[0]


def test_a_curve_through_few_points_takes_one_place_too():
    """What dcvsolve leaves of an order its points cannot give: apall asks it line by line."""
    from harwood.core import icfit

    fit = icfit.fit(np.array([230.0, 250.0, 260.0]), np.array([-0.4, 0.0, -3.6]),
                    icfit.FitSpec(function="spline3", order=3), xrange=(1.0, 500.0))
    assert np.shape(fit(250.0)) == ()
    assert float(fit(250.0)) == pytest.approx(0.0, abs=1e-3)
    assert fit(np.array([230.0, 250.0])).shape == (2,)


def test_a_record_is_not_shared_between_readings(tmp_path):
    from harwood.core import database

    database.write(database.Solution(image="a", pixel=np.array([1.0]),
                                     wavelength=np.array([5.0]), extra={"x": [1]}), tmp_path)
    database.read("a", tmp_path).extra["x"].append(2)
    assert database.read("a", tmp_path).extra["x"] == [1]
