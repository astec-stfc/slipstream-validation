"""Fiducial arrival time and RF errors in a ring: Slipstream's ``NativeTracker`` against a frozen elegant table.

A ring of eight FODO cells with one RF cavity, a bunch of 400 particles with a momentum or arrival-time offset, 60 turns. elegant
refers the phase of the cavity to the mean arrival time of the bunch at the cavity on the first pass (``FIDUCIAL="tmean"``);
Slipstream does the same with ``fiducialize()`` and ``fiducial=``. The mean and the spread of the arrival time and of delta
after each turn are compared (``evidence/TAG/elegant.json``, made by ``ring_generate.py``). The table is frozen so that the gate
needs no elegant; the last test runs elegant when it is installed and checks that the table is what it gives.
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
import ring_cases as cases  # noqa: E402
from slipstream.constants import C_LIGHT, ELECTRON_MASS_EV  # noqa: E402
from slipstream.lattice.lattice import Lattice  # noqa: E402
from slipstream.tracking.native.errors import SampledError  # noqa: E402
from slipstream.tracking.native.lattice_import import ElementSpec, parse_elegant_lattice  # noqa: E402
from slipstream.tracking.native.tracker import NativeTracker  # noqa: E402

pytestmark = pytest.mark.slipstream
HERE = pathlib.Path(__file__).resolve().parent
TABLE = json.loads((HERE / "evidence" / "2026-12-06_R1" / "elegant.json").read_text())
ENERGY_EV = math.hypot(1.0, cases.BG0) * ELECTRON_MASS_EV

# Largest absolute difference over the 60 turns, per quantity: the mean and the standard deviation of the arrival time [s] and of
# delta. Ratchets, set on 6 December 2026 (elegant 2026.3.0, Slipstream with astec-stfc/slipstream#86 fixed) at about 3 times the
# largest difference measured: mean_tau 5.4e-13, mean_delta 1.2e-6, std_tau 1.4e-13, std_delta 2.8e-7. What is left is the transport
# alone: with a negligible voltage the mean arrival time differs by 8e-13 s after 60 turns, and the cavity turns that into energy.
# Without the fiducial, or with the lumped kick of #86, mean_delta is off by 1e-4 and mean_tau by 1e-10 s: 25 to 70 times these.
LIMITS = dict(mean_tau=1.6e-12, mean_delta=4e-6, std_tau=4e-13, std_delta=1e-6)


def lumped_rf_keeps_the_design_loss():
    """False for a Slipstream that moves the radiation-loss baseline with a phase error (astec-stfc/slipstream#86)."""
    ring = Lattice(10.0, 1.0e8, 1.0e-4, 1.0e5, 5.0e8, 1.0e4, math.inf, 0.0)
    tracker = NativeTracker([ElementSpec("D", "drift", length=0.0)], ring, dtype=torch.float64, device="cpu",
                            errors=[SampledError("D", 0, "PHASE", 0.05)])
    return abs(float(tracker.track(torch.zeros(1, 6, dtype=torch.float64), 1)[0][0, 5])) > 1e-9


LUMPED_BEFORE_86 = pytest.mark.xfail(
    not lumped_rf_keeps_the_design_loss(), strict=True, raises=AssertionError,
    reason="astec-stfc/slipstream#86: the lumped ring RF kick subtracts a loss that follows the fiducial and the RF errors, so "
           "a fiducial has almost no effect and a phase error is cancelled: delta is off by 2e-4 after 60 turns")


def run_slipstream(bunch, error, mode):
    """``{quantity: array (turns,)}`` from ``NativeTracker`` with ``fiducial=`` of the bunch, as ``ring_generate.py`` makes them."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "ring.lte"
        path.write_text(cases.lattice(watch=False, cells="list"), newline="\n")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            specs = parse_elegant_lattice(path, "RING")
    ring = Lattice(cases.CIRCUMFERENCE_M, ENERGY_EV, cases.ALPHA_C, cases.VOLT_V, cases.FREQ_HZ, 0.0, math.inf, 0.0)
    kwargs = dict(dtype=torch.float64, device="cpu", rf=mode, n_kicks=8, n_kicks_bend=16)
    x, xp, y, yp, t, delta = np.array(TABLE["bunches"][bunch]).T
    nz = (1.0 + delta) / np.sqrt(1.0 + xp**2 + yp**2)
    state = torch.tensor(np.column_stack([x, xp * nz, y, yp * nz, t * C_LIGHT, delta]), dtype=torch.float64)
    fiducial = NativeTracker(specs, ring, **kwargs).fiducialize(state)
    phase_deg, volt = cases.ERRORS[error]
    errors = [SampledError("RF", 1, name, value) for name, value in (("PHASE", math.radians(phase_deg)), ("VOLT", volt)) if value]
    tracker = NativeTracker(specs, ring, fiducial=fiducial, errors=errors or None, **kwargs)
    turns = []
    for _ in range(cases.N_TURNS):
        state = tracker.track(state, 1)[0]
        turns.append(np.stack([state[:, 4].numpy() / C_LIGHT, state[:, 5].numpy()]))
    turns = np.array(turns)   # (turns, 2, particles)
    return dict(mean_tau=turns[:, 0].mean(1), mean_delta=turns[:, 1].mean(1), std_tau=turns[:, 0].std(1), std_delta=turns[:, 1].std(1))


def marks(mode):
    return [LUMPED_BEFORE_86] if mode == "lumped" else []


PARAMETERS = [pytest.param(m, b, e, marks=marks(m), id=f"{m}-{b.replace(' ', '_')}-{e.replace(' ', '_')}")
              for m in cases.MODES for b in cases.BUNCHES for e in cases.ERRORS]


@pytest.mark.parametrize("mode,bunch,error", PARAMETERS)
def test_slipstream_agrees_with_elegant(mode, bunch, error, record_property):
    ours, theirs = run_slipstream(bunch, error, mode), TABLE["cases"][cases.key(bunch, error)]
    got = {q: float(np.abs(ours[q] - np.array(theirs[q])).max()) for q in cases.QUANTITIES}
    for name, value in got.items():
        record_property(name, value)
    assert {k: v for k, v in got.items() if v > LIMITS[k]} == {}, f"limits {LIMITS}; got {got}"


def test_the_frozen_table_is_what_this_elegant_gives():
    """Needs elegant: runs one case again. A different elegant that gives different numbers fails here, and gets a new tag."""
    import ring_generate as generate
    exe = generate.executable()
    if exe is None:
        pytest.skip("elegant is not installed (set BENCH_ELEGANT_EXE or put it on the PATH): the frozen table is not rechecked")
    bunch, error = "both", "phase error"
    phase_error_deg, volt_error = cases.ERRORS[error]
    reference = generate.run(exe, np.zeros((1, 6)), 0.0, cases.PHASE_DEG)["t"][:, 0]
    again = generate.statistics(generate.run(exe, np.array(TABLE["bunches"][bunch]), cases.VOLT_V + volt_error,
                                             cases.PHASE_DEG + phase_error_deg), reference)
    for quantity in cases.QUANTITIES:
        np.testing.assert_allclose(again[quantity], TABLE["cases"][cases.key(bunch, error)][quantity], rtol=0, atol=1e-15)
