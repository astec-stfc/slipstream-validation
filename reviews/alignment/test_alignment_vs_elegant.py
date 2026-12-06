"""Alignment errors of quadrupoles, sextupoles, octupoles and bends: Slipstream against a frozen elegant table.

A drift, an element with ``DX``, ``DY`` and ``TILT`` errors, and a drift: five particles through ``LinacTracker``, compared with
elegant's WATCH output after the element and after the last drift (``evidence/TAG/elegant.json``, made by
``alignment_generate.py``). The table is frozen so that the gate needs no elegant; the second test runs elegant when it is
installed and checks that the table is what it gives.
"""
import json
import math
import pathlib
import sys
import tempfile
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("slipstream")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import alignment_cases as cases  # noqa: E402
from slipstream.constants import C_LIGHT, ELECTRON_MASS_EV  # noqa: E402
from slipstream.tracking.native import elements  # noqa: E402
from slipstream.tracking.native.errors import SampledError  # noqa: E402
from slipstream.tracking.native.lattice_import import parse_elegant_lattice  # noqa: E402
from slipstream.tracking.native.linac import LinacTracker  # noqa: E402

pytestmark = pytest.mark.slipstream
HERE = pathlib.Path(__file__).resolve().parent
FROZEN = HERE / "evidence" / "2026-12-06_A1" / "elegant.json"
TABLE = json.loads(FROZEN.read_text())
BG0 = cases.P_MEV / (ELECTRON_MASS_EV * 1e-6)

# Largest absolute difference over the five particles, per quantity: position [m], slope, delta, arrival times relative to the
# first particle [s], and the change that the alignment makes to the mean arrival time [s]. All are ratchets, set on 6 December
# 2026 (elegant 2026.3.0, Slipstream with astec-stfc/slipstream#84 fixed) at 3 times the largest difference measured for that
# family: straight 3.4e-10 in slope, bends 8.4e-8 (the 0.4 rad bend; elegant and Slipstream also differ by this much with no
# error), spread and shift below 7e-20 s. The spread and shift limits are far above round-off and below the bug of #84:
# 3e-13 s for DX = 1 mm at 0.1 rad. The position limit of a bend is 20 times below the bug (5e-6 m).
LIMITS = {
    "straight": dict(position=1e-9, slope=1e-9, delta=1e-12, spread=1e-18, shift=1e-15),
    "bend": dict(position=2.5e-7, slope=2.5e-7, delta=1e-12, spread=1e-18, shift=1e-15),
}

# A bend that is displaced in x has the wrong exit position and time of flight in a Slipstream without the fix of #84.
BEND_DX_BEFORE_84 = pytest.mark.xfail(
    not hasattr(elements, "_bend_exit_drift"), strict=True, raises=AssertionError,
    reason="astec-stfc/slipstream#84: this Slipstream adds the whole offset of a displaced bend on leaving, not cos(angle) of it, "
           "and misses the drift to the exit plane: x is off by DX * angle**2 / 2 and the time of flight by DX * sin(angle)")


def family(element):
    return "bend" if element in cases.BENDS else "straight"


def run_slipstream(element, alignment):
    """``{stage: array (5, 6)}`` of x, x', y, y', t and delta in elegant's variables, from ``LinacTracker``."""
    text = cases.lattice(element)   # no alignment attributes: the importer ignores most of them, so they go in as errors
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "t.lte"
        path.write_text(text, newline="\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            specs = parse_elegant_lattice(path, "BL")
    errors = [SampledError("E", 1, parameter, value) for parameter, value in cases.ALIGNMENTS[alignment].items()]
    energy = math.hypot(1.0, BG0) * ELECTRON_MASS_EV
    tracker = LinacTracker(specs, energy_eV=energy, dtype=torch.float64, device="cpu", always_change_p0=False,
                           n_kicks=200, n_kicks_bend=200, errors=errors)
    beam = np.array(cases.BEAM)
    state = torch.zeros(len(beam), 6, dtype=torch.float64)
    xp, yp = torch.from_numpy(beam[:, 1]), torch.from_numpy(beam[:, 3])
    pz = 1.0 / torch.sqrt(1.0 + xp**2 + yp**2)   # delta is zero
    state[:, 0], state[:, 1], state[:, 2], state[:, 3] = (torch.from_numpy(beam[:, 0]), xp * pz,
                                                          torch.from_numpy(beam[:, 2]), yp * pz)
    state[:, 4] = torch.from_numpy(beam[:, 4]) * C_LIGHT
    trajectory = tracker.track(state, return_trajectory=True)[2]
    names = [spec.name for spec in specs]
    after_element = names.index("E") + 1
    after_drift = names.index("D", after_element) + 1
    out = {}
    for stage, index in zip(cases.STAGES, (after_element, after_drift)):
        s = trajectory[index].numpy()
        ps = np.sqrt((1.0 + s[:, 5]) ** 2 - s[:, 1] ** 2 - s[:, 3] ** 2)
        out[stage] = np.column_stack([s[:, 0], s[:, 1] / ps, s[:, 2], s[:, 3] / ps, s[:, 4] / C_LIGHT, s[:, 5]])
    return out


def differences(element, alignment, stage, elegant):
    """The largest differences, by quantity, between Slipstream and elegant for one case and stage."""
    ours, theirs = run_slipstream(element, alignment)[stage], np.array(elegant["cases"][cases.key(element, alignment)][stage])
    base_ours, base_theirs = run_slipstream(element, "none")[stage], np.array(elegant["cases"][cases.key(element, "none")][stage])
    delta = theirs[:, 5] / BG0 - 1.0
    spread = lambda a: a[:, 4] - a[0, 4]  # noqa: E731  (arrival times relative to the first particle)
    # Slipstream's tau starts from the arrival times as given and elegant's t accumulates absolute times, so only a change of
    # the mean arrival time caused by the alignment is comparable: the same difference without the error is subtracted.
    shift = (ours[:, 4] - theirs[:, 4]).mean() - (base_ours[:, 4] - base_theirs[:, 4]).mean()
    return dict(
        position=np.abs(ours[:, [0, 2]] - theirs[:, [0, 2]]).max(), slope=np.abs(ours[:, [1, 3]] - theirs[:, [1, 3]]).max(),
        delta=np.abs(ours[:, 5] - delta).max(), spread=np.abs(spread(ours) - spread(theirs)).max(), shift=abs(shift))


def marks(element, alignment):
    """The expected failure of a displaced bend, for a Slipstream without the fix of #84."""
    if element in cases.BENDS and alignment in ("DX", "DX and DY"):
        return [BEND_DX_BEFORE_84]
    return []


PARAMETERS = [pytest.param(e, a, marks=marks(e, a), id=f"{e}-{a.replace(' ', '_')}") for e in cases.ELEMENTS for a in cases.ALIGNED]


@pytest.mark.parametrize("element,alignment", PARAMETERS)
@pytest.mark.parametrize("stage", cases.STAGES)
def test_slipstream_agrees_with_elegant(element, alignment, stage, record_property):
    got = differences(element, alignment, stage, TABLE)
    limits = LIMITS[family(element)]
    for name, value in got.items():
        record_property(name, float(value))
    assert {k: v for k, v in got.items() if v > limits[k]} == {}, f"limits {limits}; got {got}"


def test_the_frozen_table_is_what_this_elegant_gives():
    """Needs elegant: runs two cases again. A different elegant that gives different numbers fails here, and gets a new tag."""
    import alignment_generate as generate
    exe = generate.executable()
    if exe is None:
        pytest.skip("elegant is not installed (set BENCH_ELEGANT_EXE or put it on the PATH): the frozen table is not rechecked")
    for element, alignment in (("quadrupole", "DX and DY"), ("sector_bend", "DX")):
        again = generate.run_case(exe, element, cases.ALIGNMENTS[alignment])
        frozen = TABLE["cases"][cases.key(element, alignment)]
        for stage in cases.STAGES:
            np.testing.assert_allclose(np.array(again[stage]), np.array(frozen[stage]), rtol=0, atol=1e-12)
