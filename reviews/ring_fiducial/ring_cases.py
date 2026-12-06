"""The cases of the ring fiducial review: lattice, bunches and RF errors, shared by the gate and by ``ring_generate.py``.

A ring of eight FODO cells with sector bends and one RF cavity at the end of the line. elegant tracks it with ``RFCA``
(``FIDUCIAL="tmean"``, ``CHANGE_P0=0``) and a WATCH after the cavity; Slipstream's ``NativeTracker`` tracks the same lattice
with the RF once per turn (``rf="lumped"``) and with the cavity in the line (``rf="per_element"``). Slipstream's lattice importer
has no repeat count yet (slipstream issue 32), so its lattice file lists the cells.
"""
import math

import numpy as np

P_MEV = 100.0        # elegant's p_central_mev, a momentum
CIRCUMFERENCE_M = 41.6
HARMONIC = 10
N_TURNS = 60
N_PARTICLES = 400
ALPHA_C = 0.2378793018974681   # elegant's momentum compaction of the lattice (twiss output)
VOLT_V = 1.0e5
PHASE_DEG = 180.0              # above transition, the zero crossing that is stable: no energy gain for the reference particle
MASS_EV = 0.51099895e6         # elegant's electron mass; Slipstream's constant has the same value
C_LIGHT = 299792458.0
BG0 = P_MEV / (MASS_EV * 1e-6)
BETA0 = BG0 / math.hypot(1.0, BG0)
FREQ_HZ = HARMONIC * BETA0 * C_LIGHT / CIRCUMFERENCE_M

# name: (mean delta, mean arrival time [s]) of the bunch
BUNCHES = {
    "momentum offset": (1.5e-3, 0.0),
    "time offset": (0.0, 30e-12),
    "both": (1.5e-3, 30e-12),
}
# name: (PHASE error [degrees], VOLT error [V]); Slipstream gets them as SampledError values, elegant in the element
ERRORS = {
    "none": (0.0, 0.0),
    "phase error": (3.0, 0.0),
    "voltage error": (0.0, -1.0e4),
}
MODES = ("lumped", "per_element")
QUANTITIES = ("mean_tau", "mean_delta", "std_tau", "std_delta")


def key(bunch, error):
    return f"{bunch}|{error}"


def make_bunch(delta0, tau0, seed=1):
    """x, x', y, y', t [s] and delta of ``N_PARTICLES`` particles; the table stores them, so numpy's stream does not matter."""
    g = np.random.default_rng(seed)
    x, xp, y, yp = (g.normal(0.0, s, N_PARTICLES) for s in (3e-4, 3e-5, 3e-4, 3e-5))
    t = tau0 + g.normal(0.0, 15e-12, N_PARTICLES)
    delta = delta0 + g.normal(0.0, 4e-4, N_PARTICLES)
    return np.column_stack([x, xp, y, yp, t, delta])


def lattice(volt=VOLT_V, phase_deg=PHASE_DEG, watch=True, cells="repeat"):
    """The ``.lte`` text. ``cells="list"`` writes the eight cells out, for Slipstream's importer."""
    ring = "8*CELL" if cells == "repeat" else ", ".join(["CELL"] * 8)
    return "\n".join([
        "QF: KQUAD, L=0.3, K1=1.6, N_KICKS=8",
        "QD: KQUAD, L=0.3, K1=-1.6, N_KICKS=8",
        "D: DRIF, L=0.4",
        "B: CSBEND, L=1.5, ANGLE=0.39269908169872414, E1=0, E2=0, HGAP=0, FINT=0, N_KICKS=16",
        f'RF: RFCA, L=0, VOLT={volt!r}, PHASE={phase_deg!r}, FREQ={FREQ_HZ!r}, CHANGE_P0=0, FIDUCIAL="tmean"',
        'W: WATCH, FILENAME="w.sdds", MODE=coordinate, INTERVAL=1',
        "CELL: LINE=(QF, D, B, D, QD, D, B, D)",
        f"RING: LINE=({ring}, RF{', W' if watch else ''})",
    ]) + "\n"
