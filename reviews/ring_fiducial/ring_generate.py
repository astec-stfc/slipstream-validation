"""Run elegant on the cases of ``ring_cases.py`` and write the frozen table that the gate compares Slipstream with.

    python reviews/ring_fiducial/ring_generate.py TAG    # writes reviews/ring_fiducial/evidence/TAG/elegant.json

elegant comes from ``BENCH_ELEGANT_EXE`` or the PATH; ``RPN_DEFNS`` from the environment or the folder of the executable. The
``sdds2stream`` of the same SDDS toolkit has to be on the PATH. A new number needs a new TAG: the files of a tag are never edited.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ring_cases as cases  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


def executable():
    """Path of elegant, or None."""
    exe = os.environ.get("BENCH_ELEGANT_EXE") or shutil.which("elegant")
    return pathlib.Path(exe) if exe else None


def environment(exe):
    """The environment of elegant: ``RPN_DEFNS`` if it names a file, else ``defns.rpn`` next to the executable."""
    defns = os.environ.get("RPN_DEFNS", "")
    return dict(os.environ, RPN_DEFNS=defns if pathlib.Path(defns).is_file() else str(exe.parent / "defns.rpn"))


def write_beam(path, beam):
    """The bunch as an ascii SDDS file: x, xp, y, yp, t and p (in m c), then the particle ID."""
    names, units = ("x", "xp", "y", "yp", "t", "p"), dict(x="m", y="m", t="s", p="m$be$nc")
    head = "".join(f"&column name={n}, type=double" + (f', units="{units[n]}"' if n in units else "") + " &end\n" for n in names)
    rows = "".join(" ".join(f"{v:.17g}" for v in [*row[:5], cases.BG0 * (1.0 + row[5])]) + f" {i + 1}\n"
                   for i, row in enumerate(beam))
    path.write_text(f"SDDS1\n{head}&column name=particleID, type=long &end\n&data mode=ascii &end\n{len(beam)}\n{rows}", newline="\n")


def run(exe, beam, volt, phase_deg):
    """``{"t": (turns, particles), "delta": (turns, particles)}`` from elegant's WATCH after the cavity, sorted by particle ID."""
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        (folder / "ring.lte").write_text(cases.lattice(volt, phase_deg), newline="\n")
        write_beam(folder / "beam.sdds", beam)
        (folder / "ring.ele").write_text(
            f'&run_setup lattice="ring.lte", use_beamline=RING, p_central_mev={cases.P_MEV}, always_change_p0=0, '
            f'default_order=2, concat_order=0 &end\n&run_control n_passes={cases.N_TURNS} &end\n'
            '&sdds_beam input="beam.sdds", input_type="elegant" &end\n&track &end\n', newline="\n")
        done = subprocess.run([str(exe), "ring.ele"], cwd=folder, env=environment(exe), capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(done.stdout[-1500:] + done.stderr[-1500:])
        dump = subprocess.run(["sdds2stream", "w.sdds", "-col=particleID,t,p"], cwd=folder, env=environment(exe),
                              capture_output=True, text=True, check=True).stdout
        rows = np.array([line.split() for line in dump.splitlines() if len(line.split()) == 3], dtype=float)
        rows = rows.reshape(cases.N_TURNS, len(beam), 3)
        rows = np.take_along_axis(rows, np.argsort(rows[:, :, 0], axis=1)[:, :, None], axis=1)
        return {"t": rows[:, :, 1], "delta": rows[:, :, 2] / cases.BG0 - 1.0}


def statistics(out, reference_t):
    """Per turn: the mean and standard deviation of the arrival time (relative to the reference particle) and of delta."""
    tau = out["t"] - reference_t[:, None]
    return {"mean_tau": tau.mean(1).tolist(), "mean_delta": out["delta"].mean(1).tolist(),
            "std_tau": tau.std(1).tolist(), "std_delta": out["delta"].std(1).tolist()}


def version(exe):
    done = subprocess.run([str(exe)], capture_output=True, text=True, env=environment(exe))
    banner = next((line for line in (done.stdout + done.stderr).splitlines() if line.startswith("This is elegant")), "unknown")
    return ",".join(banner.split(",")[:2]).strip()   # "This is elegant 2026.3.0, Jul 1 2026", without the authors


def generate(exe):
    """The table: the bunches, the reference arrival time per turn, and the statistics of every case."""
    # one on-axis particle with the cavity off: when the design particle arrives after each turn
    reference_t = run(exe, np.zeros((1, 6)), 0.0, cases.PHASE_DEG)["t"][:, 0]
    bunches, table = {}, {}
    for bunch, (delta0, tau0) in cases.BUNCHES.items():
        bunches[bunch] = cases.make_bunch(delta0, tau0).tolist()
        for error, (phase_error_deg, volt_error) in cases.ERRORS.items():
            out = run(exe, np.array(bunches[bunch]), cases.VOLT_V + volt_error, cases.PHASE_DEG + phase_error_deg)
            table[cases.key(bunch, error)] = statistics(out, reference_t)
    return bunches, table


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    exe = executable()
    if exe is None:
        raise SystemExit("elegant not found: set BENCH_ELEGANT_EXE or put it on the PATH")
    target = HERE / "evidence" / sys.argv[1]
    if (target / "elegant.json").exists():
        raise SystemExit(f"{target / 'elegant.json'} exists: use a new tag for a new number")
    target.mkdir(parents=True, exist_ok=True)
    bunches, table = generate(exe)
    lines = [f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in table.items()]   # one case per line
    beams = [f'  {json.dumps(k)}: {json.dumps(v)}' for k, v in bunches.items()]
    text = (f'{{\n "elegant": {json.dumps(version(exe))},\n "p_central_mev": {cases.P_MEV},\n "n_turns": {cases.N_TURNS},\n'
            ' "bunches": {\n' + ",\n".join(beams) + '\n },\n "cases": {\n' + ",\n".join(lines) + "\n }\n}\n")
    (target / "elegant.json").write_text(text, newline="\n")
    print(f"{len(table)} cases written to {target / 'elegant.json'}")
