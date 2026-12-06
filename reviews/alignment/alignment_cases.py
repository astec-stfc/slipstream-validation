"""The cases of the alignment review: element lines, error sets and the beam, shared by the gate and by
``alignment_generate.py``.

Each case is a drift, one element and a drift. elegant gets the alignment errors as element attributes. Slipstream's lattice
importer does not read ``DX``, ``DY`` or ``TILT`` of a quadrupole, sextupole or bend (it warns), and reads those of an octupole,
so the errors are added to a Slipstream lattice without them as ``SampledError`` values, exactly as an error study would.
"""
P_MEV = 100.0       # elegant's p_central_mev, a momentum
DRIFT_M = 0.7

# x, x', y, y' [m, rad] and t [s] of five particles; the arrival times average to zero. delta is zero.
BEAM = [
    [0.0, 0.0, 0.0, 0.0, 0.0],
    [1e-3, 0.0, 0.0, 0.0, 1e-11],
    [0.0, 0.0, -1e-3, 0.0, -1e-11],
    [-5e-4, 1e-4, 3e-4, -2e-4, 2e-11],
    [2e-4, -1e-4, -4e-4, 1e-4, -2e-11],
]

# name: elegant element line without the alignment errors
ELEMENTS = {
    "quadrupole": "KQUAD, L=0.2, K1=6.0, N_KICKS=200",
    "sextupole": "KSEXT, L=0.2, K2=40.0, N_KICKS=200",
    "octupole": "KOCT, L=0.2, K3=2000.0, N_KICKS=200",
    "sector_bend": "CSBEND, L=0.5, ANGLE=0.1, E1=0, E2=0, HGAP=0, FINT=0, N_KICKS=200",
    "rectangular_bend": "CSBEND, L=0.5, ANGLE=0.1, E1=0.05, E2=0.05, HGAP=0.02, FINT=0.5, N_KICKS=200",
    "combined_function_bend": "CSBEND, L=0.5, ANGLE=0.1, E1=0, E2=0, K1=1.5, HGAP=0, FINT=0, N_KICKS=200",
    "large_angle_bend": "CSBEND, L=0.5, ANGLE=0.4, E1=0, E2=0, HGAP=0, FINT=0, N_KICKS=200",
}
BENDS = [name for name in ELEMENTS if "bend" in name]

# name: elegant attributes. A bend that is displaced and rolled is left out: elegant's default method adds the offset to the
# exit frame without the roll, which is off by about DX * angle**2 / 2 from the rigid-body geometry (Slipstream's own lab-frame
# test, tests/test_bend_alignment.py, covers that case).
ALIGNMENTS = {
    "none": {},
    "DX": {"DX": 1e-3},
    "DY": {"DY": -5e-4},
    "TILT": {"TILT": 0.02},
    "DX and DY": {"DX": 1e-3, "DY": -5e-4},
}
ALIGNED = [name for name in ALIGNMENTS if name != "none"]
STAGES = ("after_element", "after_drift")


def key(element, alignment):
    return f"{element}|{alignment}"


def lattice(element, attributes=None):
    """The ``.lte`` text of drift, element, drift with a WATCH point after the element and after the last drift."""
    extra = "".join(f", {k}={v!r}" for k, v in (attributes or {}).items())
    return "\n".join([
        f"D: DRIF, L={DRIFT_M}",
        f"E: {ELEMENTS[element]}{extra}",
        'W0: WATCH, FILENAME="w0.out", MODE=coordinate',
        'W1: WATCH, FILENAME="w1.out", MODE=coordinate',
        "BL: LINE=(D, E, W0, D, W1)",
    ]) + "\n"
