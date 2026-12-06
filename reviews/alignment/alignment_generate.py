"""Run elegant on the cases of ``cases.py`` and write the frozen table that the gate compares Slipstream with.

    python reviews/alignment/alignment_generate.py TAG   # writes reviews/alignment/evidence/TAG/elegant.json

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
import alignment_cases as cases  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
MASS_EV = 0.51099895e6   # elegant's electron mass; Slipstream's constant has the same value
BG0 = cases.P_MEV / (MASS_EV * 1e-6)


def executable():
    """Path of elegant, or None."""
    exe = os.environ.get("BENCH_ELEGANT_EXE") or shutil.which("elegant")
    return pathlib.Path(exe) if exe else None


def environment(exe):
    """The environment of elegant: ``RPN_DEFNS`` if it names a file, else ``defns.rpn`` next to the executable."""
    defns = os.environ.get("RPN_DEFNS", "")
    return dict(os.environ, RPN_DEFNS=defns if pathlib.Path(defns).is_file() else str(exe.parent / "defns.rpn"))


def write_beam(path):
    """The five particles as an ascii SDDS file: x, xp, y, yp, t and p (in m c), then the particle ID."""
    head = "".join(f"&column name={n}, type=double" + (f', units="{u}"' if u else "") + " &end\n"
                   for n, u in zip(("x", "xp", "y", "yp", "t", "p"), ("m", None, "m", None, "s", "m$be$nc")))
    body = "".join(" ".join(f"{v:.17g}" for v in [*row, BG0]) + f" {i + 1}\n" for i, row in enumerate(cases.BEAM))
    path.write_text(f"SDDS1\n{head}&column name=particleID, type=long &end\n&data mode=ascii &end\n{len(cases.BEAM)}\n{body}",
                    newline="\n")


def run_case(exe, element, attributes):
    """``{stage: [[x, xp, y, yp, t, p], ...]}`` for the five particles, from elegant."""
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder)
        (folder / "t.lte").write_text(cases.lattice(element, attributes), newline="\n")
        write_beam(folder / "beam.sdds")
        (folder / "t.ele").write_text(
            f'&run_setup lattice="t.lte", use_beamline=BL, p_central_mev={cases.P_MEV} &end\n&run_control &end\n'
            '&sdds_beam input="beam.sdds", input_type="elegant" &end\n&track &end\n', newline="\n")
        run = subprocess.run([str(exe), "t.ele"], cwd=folder, env=environment(exe), capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(run.stdout[-1500:] + run.stderr[-1500:])
        out = {}
        for stage, name in zip(cases.STAGES, ("w0.out", "w1.out")):
            dump = subprocess.run(["sdds2stream", name, "-col=particleID,x,xp,y,yp,t,p"], cwd=folder, env=environment(exe),
                                  capture_output=True, text=True, check=True).stdout
            rows = np.array([line.split() for line in dump.splitlines() if len(line.split()) == 7], dtype=float)
            out[stage] = rows[np.argsort(rows[:, 0]), 1:].tolist()
        return out


def version(exe):
    run = subprocess.run([str(exe)], capture_output=True, text=True, env=environment(exe))
    banner = next((line for line in (run.stdout + run.stderr).splitlines() if line.startswith("This is elegant")), "unknown")
    return ",".join(banner.split(",")[:2]).strip()   # "This is elegant 2026.3.0, Jul 1 2026", without the authors


def generate(exe):
    return {cases.key(element, name): run_case(exe, element, attributes)
            for element in cases.ELEMENTS for name, attributes in cases.ALIGNMENTS.items()}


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
    table = generate(exe)
    lines = [f'  {json.dumps(key)}: {json.dumps(value)}' for key, value in table.items()]   # one case per line
    text = (f'{{\n "elegant": {json.dumps(version(exe))},\n "p_central_mev": {cases.P_MEV},\n'
            f' "beam": {json.dumps(cases.BEAM)},\n "cases": {{\n' + ",\n".join(lines) + "\n }\n}\n")
    (target / "elegant.json").write_text(text, newline="\n")
    print(f"{len(table)} cases written to {target / 'elegant.json'}")
