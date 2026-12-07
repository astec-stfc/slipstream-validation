"""Matched injector IBS off/on measurements at a fixed screen plane; see README.md."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, replace
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

if os.environ.get("SSV_SLIPSTREAM"):
    sys.path.insert(0, str(Path(os.environ["SSV_SLIPSTREAM"]) / "src"))

import slipstream  # noqa: E402
import torch  # noqa: E402
from slipstream import Injector, InjectorIBSSettings  # noqa: E402
from slipstream.constants import C_LIGHT  # noqa: E402
from slipstream.tracking.native import injector as injector_module, warp_kernels  # noqa: E402
from slipstream_validation.runner import git_state  # noqa: E402

BEAM_KEYS = ("x", "y", "z", "ux", "uy", "uz", "q", "emission_time_s")
SCREEN_KEYS = ("x", "y", "z", "ux", "uy", "uz", "q", "t_s")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def beam_hash(beam):
    """Fingerprint the actual initial particles, charges and emission times in their order."""
    digest = hashlib.sha256()
    for key in BEAM_KEYS:
        value = np.asarray(beam[key].detach().cpu(), dtype="<f8")
        digest.update(key.encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def screen_arrays(screen):
    """Select charged screen crossings; zero-charge reference probes are not beam particles."""
    if screen["n_unobserved_alive"]:
        raise ValueError("screen has surviving particles that have not crossed the observation plane")
    selected = screen["crossed"] & (screen["q"] != 0)
    values = {k: np.asarray(screen[k].detach().cpu()[selected.cpu()], dtype=np.float64) for k in SCREEN_KEYS}
    if len(values["q"]) < 4 or any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError("screen requires at least four finite charged particles")
    if not np.allclose(values["q"], values["q"][0], rtol=1e-8, atol=0):
        raise ValueError("screen requires equal signed macro charges for this IBS study")
    return values


def moments(values, rest_eV):
    """Population moments; normalized transverse emittances use kinetic u/c, in metres."""
    n = len(values["q"])
    out = dict(n_particles=n, charge_C=float(np.abs(values["q"]).sum()))
    keys = ("sigma_E_eV", "variance_E_eV2", "sigma_E_dechirped_eV", "eps_nx_kinetic_m", "eps_ny_kinetic_m")
    out.update(dict.fromkeys(keys))
    if n < 2:
        return out
    energy = rest_eV * np.sqrt(1 + sum((values[k] / C_LIGHT)**2 for k in ("ux", "uy", "uz")))
    de = energy - energy.mean()
    variance = float(np.mean(de**2))
    out.update(sigma_E_eV=math.sqrt(variance), variance_E_eV2=variance)
    if n < 3:
        return out
    dt = values["t_s"] - values["t_s"].mean()
    var_t = np.mean(dt**2)
    if var_t > 0:
        residual = de - (np.mean(dt * de) / var_t) * dt
        out["sigma_E_dechirped_eV"] = float(np.sqrt(np.mean(residual**2)))
    for axis in ("x", "y"):
        x = values[axis] - values[axis].mean()
        p = (values["u" + axis] - values["u" + axis].mean()) / C_LIGHT
        var_x = np.mean(x*x)
        residual_p = p - (np.mean(x*p) / var_x) * x if var_x > 0 else p
        out[f"eps_n{axis}_kinetic_m"] = float(np.sqrt(var_x * np.mean(residual_p**2)))
    return out


def observe(values, rest_eV, edges_m, reference_time_s):
    """Use the off-run mean clock and identical late-positive c*dt edges for every run."""
    tau = C_LIGHT * (values["t_s"] - reference_time_s)
    index = np.searchsorted(edges_m, tau, side="right") - 1
    index[tau == edges_m[-1]] = len(edges_m) - 2
    rows = [moments({k: v[index == i] for k, v in values.items()}, rest_eV) for i in range(len(edges_m) - 1)]
    outside = (tau < edges_m[0]) | (tau > edges_m[-1])
    return dict(projected=moments(values, rest_eV), slices=rows,
                n_outside_slices=int(outside.sum()), outside_charge_C=float(np.abs(values["q"][outside]).sum()),
                mean_time_s=float(values["t_s"].mean()), tau_centroid_m=float(tau.mean()))


def difference_statistics(off, on):
    """On-minus-off means and sample standard errors over independent collision seeds."""
    found = {}
    for key in ("sigma_E_eV", "variance_E_eV2", "sigma_E_dechirped_eV", "eps_nx_kinetic_m", "eps_ny_kinetic_m"):
        deltas = [row[key] - off[key] for row in on if off[key] is not None and row[key] is not None]
        found[key] = dict(n_seeds=len(deltas), mean=float(np.mean(deltas)) if deltas else None,
                          standard_error=float(np.std(deltas, ddof=1) / math.sqrt(len(deltas))) if len(deltas) > 1 else None)
    return found


def run_study(machine, config, n_particles, plane_m, edges_m, seeds, *, device="cpu", use_compile=False, source_seed=0):
    """Run one numerical setting, keeping actual source draws and observation bins fixed."""
    edges = np.asarray(edges_m, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or not np.all(np.diff(edges) > 0):
        raise ValueError("edges_m must be finite, strictly increasing slice edges in metres")
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**63 for s in seeds):
        raise ValueError("seeds must contain distinct nonnegative collision seeds below 2**63")
    if n_particles < 4 or not math.isfinite(plane_m):
        raise ValueError("n_particles must be at least four and plane_m must be finite")
    runs, snapshots, hashes = [], {}, []
    reference_time = None
    for label, seed in [("off", seeds[0]), *((f"on_{seed}", seed) for seed in seeds)]:
        candidate = copy.deepcopy(machine)
        candidate.ibs = replace(config, enabled=label != "off", seed=seed)
        original = candidate.initial_beam

        def initial_beam(*args, _original=original, **kwargs):
            beam = _original(*args, **kwargs)
            hashes.append(beam_hash(beam))
            return beam

        candidate.initial_beam = initial_beam
        start = time.perf_counter()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(source_seed)
            result = candidate.track(n_particles=n_particles, device=device, dtype=torch.float64,
                                     use_compile=use_compile, record_every=0, verbose=False,
                                     screen_z_m=plane_m, z_stop_m=plane_m)
        if len(hashes) != len(runs) + 1 or hashes[-1] != hashes[0]:
            raise ValueError("actual initial beam differs between IBS off/on runs")
        values = screen_arrays(result["screen"])
        if reference_time is None:
            reference_time = float(values["t_s"].mean())
        measured = observe(values, machine.mc2_eV, edges, reference_time)
        measured.update(label=label, collision_seed=seed if label != "off" else None,
                        source_sha256=hashes[-1], wall_s=time.perf_counter()-start,
                        endpoint_z_m=result["z_centroid_m"], n_alive=result["n_particles_alive"],
                        n_lost_before_screen=result["screen"]["n_lost_before_screen"], n_steps=result["n_steps"],
                        sc_image_steps=result["sc_image_steps"],
                        dt_min_s=float(np.min(result["dt_steps_s"])), dt_max_s=float(np.max(result["dt_steps_s"])),
                        cavity_phases_deg=[c.crest_deg + c.phase_deg for c in candidate.cavities],
                        ibs=result.get("ibs"))
        runs.append(measured)
        snapshots[label] = values
        print(f'{label}: {measured["projected"]["n_particles"]} charged crossings, '
              f'{measured["n_steps"]} steps, {measured["wall_s"]:.2f} s', flush=True)
    off, on = runs[0], runs[1:]
    differences = dict(projected=difference_statistics(off["projected"], [r["projected"] for r in on]),
                       slices=[difference_statistics(row, [r["slices"][i] for r in on]) for i, row in enumerate(off["slices"])])
    field_backend = "torch_eager"
    if use_compile and device == "cuda":
        field_backend = "warp" if warp_kernels.available(device, torch.float64) else "torch_compile"
    return dict(schema_version=1, validation_state="not_assessed", plane_m=plane_m, slice_edges_m=edges.tolist(),
                reference_time_s=reference_time, source_seed=source_seed, n_particles_requested=n_particles,
                settings=asdict(config), space_charge=asdict(machine.space_charge), dt_s=machine.dt_s,
                field_backend=field_backend, runs=runs, differences=differences), snapshots


def input_hashes(machine, machine_path):
    """Hash consumed machine/source/field inputs without publishing host paths."""
    files = {"machine": Path(machine_path)}
    files["generator" if machine.generator else "distribution"] = machine.resolve(machine.generator or machine.distribution)
    for kind in ("cavities", "solenoids", "wakes"):
        for i, element in enumerate(getattr(machine, kind)):
            files[f"{kind}_{i}"] = machine.resolve(element.file)
    for i, element in enumerate(machine.quadrupoles):
        if element.profile:
            files[f"quadrupoles_{i}"] = machine.resolve(element.profile)
    return {key: dict(name=path.name, sha256=sha256(path)) for key, path in files.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("machine", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new campaign directory; existing directories are rejected")
    parser.add_argument("--particles", type=int, required=True)
    parser.add_argument("--plane-m", type=float, required=True)
    parser.add_argument("--cell-size-m", type=float, nargs=3, required=True)
    parser.add_argument("--max-impact-parameter-m", type=float, required=True)
    parser.add_argument("--coulomb-log", type=float, help="fixed log overrides the automatic cutoff; zero is a null control")
    parser.add_argument("--model", choices=("nanbu", "takizuka-abe"), default="nanbu")
    parser.add_argument("--backend", choices=("torch", "warp", "auto"), default="torch")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--source-seed", type=int, default=0)
    parser.add_argument("--generator", type=Path)
    parser.add_argument("--sequence", choices=("sobol", "halton", "random"))
    parser.add_argument("--time-scale", type=float, default=1.0, help="scale emission and adaptive time steps together")
    parser.add_argument("--nr", type=int)
    parser.add_argument("--nz", type=int)
    parser.add_argument("--mesh", choices=("fixed", "adaptive"))
    parser.add_argument("--slice-half-width-m", type=float, required=True)
    parser.add_argument("--n-slices", type=int, default=21)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args(argv)
    if (not math.isfinite(args.time_scale) or args.time_scale <= 0 or args.particles < 4 or args.n_slices < 1
            or not math.isfinite(args.slice_half_width_m) or args.slice_half_width_m <= 0):
        parser.error("positive finite time scale/slice width, at least four particles and one slice are required")
    if not math.isfinite(args.plane_m):
        parser.error("plane-m must be finite")
    if (len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**63 for s in args.seeds)
            or not 0 <= args.source_seed < 2**63):
        parser.error("use distinct nonnegative collision seeds and a source seed below 2**63")
    if args.max_impact_parameter_m > min(args.cell_size_m[:2]):
        parser.error("hold max-impact-parameter-m at or below both transverse cell sizes")
    machine = Injector.load(args.machine)
    if machine.photocathode is not None or machine.dipoles:
        parser.error("this study requires fixed source charges and a straight injector")
    if args.generator:
        machine.generator = str(args.generator.resolve())
    machine.generator_seed = args.source_seed
    if args.sequence:
        machine.generator_sequence = args.sequence
    overrides = {key: getattr(args, key) for key in ("nr", "nz", "mesh") if getattr(args, key) is not None}
    sc = machine.space_charge
    if (args.nr is not None or args.nz is not None) and (overrides.get("mesh", sc.mesh) != "fixed" or sc.geometry != "cylindrical"):
        parser.error("nr/nz overrides require --mesh fixed and cylindrical space charge")
    if any(v is not None and v < 4 for v in (args.nr, args.nz)):
        parser.error("nr/nz must be at least four")
    scale = args.time_scale
    machine.dt_s *= scale
    machine.space_charge = replace(sc, dt_floor_s=sc.dt_floor_s*scale, dt_ceiling_s=sc.dt_ceiling_s*scale,
                                   dt_safety=sc.dt_safety*scale,
                                   emission_steps=math.ceil(sc.emission_steps/scale), **overrides)
    config = InjectorIBSSettings(enabled=True, cell_size_m=tuple(args.cell_size_m), model=args.model,
                                 backend=args.backend, max_impact_parameter_m=args.max_impact_parameter_m,
                                 coulomb_log=args.coulomb_log)
    inputs = input_hashes(machine, args.machine)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; use --device cpu")
        torch.cuda.set_per_process_memory_fraction(0.6)
        if torch.cuda.mem_get_info()[0] < 1024**3:
            parser.error("CUDA memory probe found less than 1 GiB free; no tracking started")
    edges = np.linspace(-args.slice_half_width_m, args.slice_half_width_m, args.n_slices+1)
    args.output.mkdir(parents=True, exist_ok=False)
    result, snapshots = run_study(machine, config, args.particles, args.plane_m, edges, args.seeds,
                                  device=args.device, use_compile=args.compile, source_seed=args.source_seed)
    slip_root = Path(slipstream.__file__).resolve().parents[2]
    state = {key: value for key, value in git_state(slip_root).items() if key != "path"}
    validation = {key: value for key, value in git_state(Path(__file__).resolve().parents[2]).items() if key != "path"}
    try:
        warp_version = importlib.metadata.version("warp-lang")
    except importlib.metadata.PackageNotFoundError:
        warp_version = None
    result["provenance"] = dict(inputs=inputs, study_sha256=sha256(__file__), slipstream=state,
                                validation=validation, numpy=np.__version__, warp=warp_version,
                                python=platform.python_version(), torch=torch.__version__, platform=platform.platform(),
                                device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
                                dtype="float64", use_compile=args.compile, generator_seed=machine.generator_seed,
                                generator_sequence=machine.generator_sequence,
                                generator_overrides=machine.generator_overrides, time_scale=scale,
                                image_nz_ref=injector_module.SC_IMAGE_NZ_REF,
                                image_nz_buckets=list(injector_module.SC_IMAGE_NZ_BUCKETS))
    for label, values in snapshots.items():
        np.savez_compressed(args.output / f"{label}.npz", **values)
    (args.output / "study.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output / 'study.json'}; external agreement and convergence are not assessed.", flush=True)


if __name__ == "__main__":
    main()
