"""Assess the declared CLARA screening matrix; this does not certify physical convergence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

REQUIRED = ("base", "particles", "cells", "time", "mesh", "model", "backend", "cutoff", "joint")
NUMERICAL = ("particles", "cells", "time", "mesh", "joint")


def estimate(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()),
            "standard_error": float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None}


def core_values(case):
    edges = case["slice_edges_m"]
    if not edges[0] < 0 < edges[-1]:
        raise ValueError("slice edges must contain the central coordinate zero")
    center = int(np.searchsorted(edges, 0, side="right") - 1)
    off = case["runs"][0]["slices"][center]["sigma_E_dechirped_eV"]
    on = {r["collision_seed"]: r["slices"][center]["sigma_E_dechirped_eV"] for r in case["runs"][1:]}
    if len(on) != len(case["runs"]) - 1:
        raise ValueError("duplicate collision seeds cannot estimate uncertainty")
    return off, on


def usable(case):
    off, on = core_values(case)
    values = [off, *on.values()]
    return len(on) >= 3 and all(v is not None for v in values) and bool(np.isfinite(values).all())


def compare(base, fine):
    """Require the complete mean-plus-three-SE bound to fit the predeclared target."""
    for key in ("plane_m", "slice_edges_m", "source_seed"):
        if base[key] != fine[key]:
            raise ValueError(f"cannot compare cases with different {key}")
    for key in ("inputs", "study_sha256", "slipstream", "generator_seed", "generator_sequence", "generator_overrides"):
        if base["provenance"][key] != fine["provenance"][key]:
            raise ValueError(f"cannot compare cases with different provenance {key}")
    for key in ("max_impact_parameter_m", "coulomb_log", "model", "backend"):
        if base["settings"][key] != fine["settings"][key]:
            raise ValueError(f"cannot treat changed {key} as numerical refinement")
    off0, on0 = core_values(base)
    off1, on1 = core_values(fine)
    if set(on0) != set(on1):
        raise ValueError("paired comparisons require the same collision seeds")
    if len(on0) < 3:
        return {"within_screening_targets": False, "reason": "fewer than three collision seeds"}
    if not usable(base) or not usable(fine):
        return {"within_screening_targets": False, "reason": "missing central-slice measurement"}
    seeds = sorted(on0)
    change = estimate([(on1[s] - off1) - (on0[s] - off0) for s in seeds])
    total = estimate([on1[s] - on0[s] for s in seeds])
    increment0 = estimate([v-off0 for v in on0.values()])
    increment1 = estimate([v-off1 for v in on1.values()])
    resolved = all(abs(r["mean"]) > 3*r["standard_error"] for r in (increment0, increment1))
    increment_target = .10 * abs(increment1["mean"])
    increment_bound = abs(change["mean"]) + 3*change["standard_error"]
    total_target = .01 * abs(np.mean(list(on1.values())))
    total_bound = abs(total["mean"]) + 3*total["standard_error"]
    return {"increment_change_eV": change, "increment_change_bound_eV": increment_bound,
            "reference_increment_eV": increment1, "increment_resolved": resolved,
            "increment_target_eV": float(increment_target), "total_off_change_eV": off1-off0,
            "total_on_change_bound_eV": total_bound, "total_on_target_eV": float(total_target),
            "total_off_target_eV": .01*abs(off1),
            "within_screening_targets": bool(resolved and increment_target > 0 and increment_bound <= increment_target
                                              and total_bound <= total_target and abs(off1-off0) <= .01*abs(off1))}


def analyse(cases):
    missing = sorted(set(REQUIRED) - cases.keys())
    unusable = sorted(name for name in REQUIRED if name in cases and not usable(cases[name]))
    comparisons = {name: compare(cases["base"], cases[name]) for name in NUMERICAL if "base" in cases and name in cases}
    rows = {}
    for name, case in cases.items():
        off, on = core_values(case)
        if not usable(case):
            rows[name] = {"state": "insufficient_measurements"}
        else:
            rows[name] = {"particles": case["n_particles_requested"], "off_eV": off,
                          "on_eV": estimate(list(on.values())), "increment_eV": estimate([v-off for v in on.values()])}
    return {"state": "incomplete" if missing or unusable else "screening_complete",
            "missing_cases": missing, "unusable_cases": unusable,
            "convergence_state": "not_established", "cases": rows, "comparisons": comparisons,
            "numerical_targets_met": bool(not missing and not unusable
                                           and all(r["within_screening_targets"] for r in comparisons.values())),
            "limitations": ["Collision-seed errors condition on one source realization.",
                            "The cathode-image longitudinal mesh was not refined.",
                            "No matched external reference input is available."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, help="directory containing line-CASE/study.json")
    parser.add_argument("--output", type=Path, help="new JSON file; existing evidence is never overwritten")
    args = parser.parse_args(argv)
    cases = {p.parent.name.removeprefix("line-"): json.loads(p.read_text(encoding="utf-8"))
             for p in sorted(args.campaign.glob("line-*/study.json"))}
    if not cases:
        parser.error("no line-CASE/study.json results found")
    assessed = analyse(cases)
    assessed["provenance"] = {"assessment_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              "numpy": np.__version__}
    result = json.dumps(assessed, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
