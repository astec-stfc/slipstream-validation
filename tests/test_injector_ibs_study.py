"""Fixed-plane IBS study: independent moment oracles and actual small-machine runs."""
import importlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
slipstream = pytest.importorskip("slipstream")
Injector, InjectorIBSSettings = slipstream.Injector, slipstream.InjectorIBSSettings
C_LIGHT = importlib.import_module("slipstream.constants").C_LIGHT
write_astra_distribution = importlib.import_module("slipstream.tracking.native.astra_io").write_astra_distribution
SpaceChargeSettings = importlib.import_module("slipstream.tracking.native.injector").SpaceChargeSettings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reviews" / "injector_ibs"))
study = importlib.import_module("ibs_study")

pytestmark = pytest.mark.slipstream


def exact_sample():
    # Four times crossed with independent +/- residual energies and a square in each transverse plane.
    t = np.repeat([-2., -1., 1., 2.], 4) * 1e-12
    x = np.tile([-2., -2., 2., 2.], 4) * 1e-6
    px = np.tile([-1., 1., -1., 1.], 4) * .003
    y, py = x * 1.5, px * (4/3)
    noise = np.tile([-1., -1., 1., 1.], 4) * 2.
    energy = 2e6 + 2e12 * t + noise
    uz = C_LIGHT * np.sqrt((energy / 510998.95)**2 - 1 - px*px - py*py)
    return {"x": x, "y": y, "z": np.ones(16), "ux": C_LIGHT*px, "uy": C_LIGHT*py, "uz": uz,
            "t_s": t, "q": np.full(16, -1e-15)}


def test_population_energy_dechirping_and_kinetic_emittance_against_exact_moments():
    result = study.moments(exact_sample(), 510998.95)
    assert result["n_particles"] == 16
    assert result["charge_C"] == pytest.approx(16e-15)
    assert result["sigma_E_eV"] == pytest.approx(math.sqrt(14), abs=2e-9)
    assert result["variance_E_eV2"] == pytest.approx(14., abs=2e-8)
    assert result["sigma_E_dechirped_eV"] == pytest.approx(2., abs=2e-9)
    assert result["eps_nx_kinetic_m"] == pytest.approx(6e-9, rel=1e-12)
    assert result["eps_ny_kinetic_m"] == pytest.approx(12e-9, rel=1e-12)


def test_shared_clock_preserves_an_on_run_centroid_shift_and_counts_boundary_particles():
    off = exact_sample()
    edges = np.array([-2e-12, 0., 2e-12]) * C_LIGHT
    baseline = study.observe(off, 510998.95, edges, 0.)
    assert [r["n_particles"] for r in baseline["slices"]] == [8, 8]
    assert baseline["n_outside_slices"] == 0
    on = dict(off, t_s=off["t_s"] + .5e-12)
    shifted = study.observe(on, 510998.95, edges, 0.)
    assert shifted["tau_centroid_m"] == pytest.approx(C_LIGHT*.5e-12)
    assert shifted["n_outside_slices"] == 4
    assert sum(r["n_particles"] for r in shifted["slices"]) == 12


def test_sparse_slices_remain_missing_instead_of_reporting_zero_spread():
    values = exact_sample()
    for n in (0, 1, 2):
        found = study.moments({k: v[:n] for k, v in values.items()}, 510998.95)
        assert found["sigma_E_dechirped_eV"] is None
        assert found["eps_nx_kinetic_m"] is None
        if n < 2:
            assert found["sigma_E_eV"] is None


def test_difference_uncertainty_uses_sample_standard_error_and_requires_two_seeds():
    keys = ("sigma_E_eV", "variance_E_eV2", "sigma_E_dechirped_eV", "eps_nx_kinetic_m", "eps_ny_kinetic_m")
    off = dict.fromkeys(keys, 1.)
    on = [dict.fromkeys(keys, v) for v in (2., 4.)]
    result = study.difference_statistics(off, on)["sigma_E_eV"]
    assert result == {"n_seeds": 2, "mean": 2., "standard_error": 1.}
    assert study.difference_statistics(off, on[:1])["sigma_E_eV"]["standard_error"] is None


def test_screen_excludes_neutral_probes_and_rejects_incomplete_observation():
    values = exact_sample()
    screen = {k: torch.as_tensor(v) for k, v in values.items()}
    screen.update(crossed=torch.ones(16, dtype=torch.bool), n_unobserved_alive=0)
    screen["q"] = screen["q"].clone()
    screen["q"][0] = 0.
    assert len(study.screen_arrays(screen)["q"]) == 15
    screen["n_unobserved_alive"] = 1
    with pytest.raises(ValueError, match="not crossed"):
        study.screen_arrays(screen)


@pytest.fixture
def machine(tmp_path):
    rng = torch.Generator().manual_seed(6)
    n = 96
    x, y, z = (1e-6*torch.randn(n, dtype=torch.float64, generator=rng) for _ in range(3))
    px, py = (300*torch.randn(n, dtype=torch.float64, generator=rng) for _ in range(2))
    write_astra_distribution(tmp_path / "beam.astra", x, y, z, px, py, torch.full_like(x, 2e6),
                             torch.zeros_like(x), torch.full_like(x, -2e-15))
    return Injector("beam.astra", 3e-5, absolute_phases=True, dt_s=1e-14, base_dir=tmp_path,
                    space_charge=SpaceChargeSettings(enabled=False))


def test_actual_machine_has_identical_sources_and_saves_reproducible_outputs(machine, tmp_path):
    machine.save(tmp_path / "machine.yaml")
    output = tmp_path / "new-campaign"
    args = [str(tmp_path / "machine.yaml"), "--output", str(output), "--particles", "64", "--plane-m", "3e-5",
            "--cell-size-m", "1e-4", "1e-4", "1e-4", "--max-impact-parameter-m", "5e-5", "--seeds", "9", "10",
            "--slice-half-width-m", "4e-6", "--n-slices", "7"]
    study.main(args)
    result = json.loads((output / "study.json").read_text())
    assert result["validation_state"] == "not_assessed"
    assert len({r["source_sha256"] for r in result["runs"]}) == 1
    assert [r["projected"]["n_particles"] for r in result["runs"]] == [64, 64, 64]
    assert result["runs"][1]["ibs"]["pairs"] > 0
    for label in ("off", "on_9", "on_10"):
        screen = np.load(output / f"{label}.npz")
        np.testing.assert_allclose(screen["z"], 3e-5, rtol=0, atol=1e-18)
    assert str(tmp_path) not in (output / "study.json").read_text()
    with pytest.raises(FileExistsError):
        study.main(args)
    replay = tmp_path / "replay"
    args[args.index(str(output))] = str(replay)
    study.main(args)
    again = json.loads((replay / "study.json").read_text())
    for first, second in zip(result["runs"], again["runs"]):
        for key in ("source_sha256", "projected", "slices"):
            assert first[key] == second[key]
        label = first["label"]
        with np.load(output / f"{label}.npz") as a, np.load(replay / f"{label}.npz") as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("mesh,geometry", [("adaptive", "cylindrical"), ("fixed", "3d")])
def test_resolution_overrides_reject_meshes_that_ignore_them(machine, tmp_path, mesh, geometry):
    from dataclasses import replace

    machine.space_charge = replace(machine.space_charge, mesh=mesh, geometry=geometry)
    machine.save(tmp_path / "machine.yaml")
    output = tmp_path / "invalid-grid"
    with pytest.raises(SystemExit) as error:
        study.main([str(tmp_path / "machine.yaml"), "--output", str(output), "--particles", "64", "--plane-m", "3e-5",
                    "--cell-size-m", "1e-4", "1e-4", "1e-4", "--max-impact-parameter-m", "5e-5",
                    "--slice-half-width-m", "4e-6", "--nr", "16"])
    assert error.value.code == 2 and not output.exists()


@pytest.mark.parametrize("invalid", [["--seeds", "9", "9"], ["--seeds", "-1"], ["--plane-m", "nan"]])
def test_invalid_run_arguments_do_not_create_an_output_directory(machine, tmp_path, invalid):
    machine.save(tmp_path / "machine.yaml")
    output = tmp_path / "invalid-arguments"
    with pytest.raises(SystemExit) as error:
        study.main([str(tmp_path / "machine.yaml"), "--output", str(output), "--particles", "64", "--plane-m", "3e-5",
                    "--cell-size-m", "1e-4", "1e-4", "1e-4", "--max-impact-parameter-m", "5e-5",
                    "--slice-half-width-m", "4e-6", *invalid])
    assert error.value.code == 2 and not output.exists()


def test_source_guard_detects_changed_actual_on_run_input(machine, monkeypatch):
    original = Injector.initial_beam

    def changed(self, *args, **kwargs):
        beam = original(self, *args, **kwargs)
        if self.ibs.enabled:
            beam["x"] += 1e-8
        return beam

    monkeypatch.setattr(Injector, "initial_beam", changed)
    config = InjectorIBSSettings(enabled=True, cell_size_m=(1e-4,)*3, coulomb_log=7.)
    with pytest.raises(ValueError, match="initial beam differs"):
        study.run_study(machine, config, 64, 3e-5, [-4e-6, 0., 4e-6], [9])


def test_zero_coulomb_log_cli_is_a_transport_null_control(machine, tmp_path):
    machine.save(tmp_path / "machine.yaml")
    output = tmp_path / "null-control"
    study.main([str(tmp_path / "machine.yaml"), "--output", str(output), "--particles", "64", "--plane-m", "3e-5",
                "--cell-size-m", "1e-4", "1e-4", "1e-4", "--max-impact-parameter-m", "5e-5",
                "--slice-half-width-m", "4e-6", "--seeds", "9", "--coulomb-log", "0"])
    result = json.loads((output / "study.json").read_text())
    assert result["runs"][1]["ibs"]["pairs"] == result["runs"][1]["ibs"]["max_variance"] == 0
    with np.load(output / "off.npz") as off, np.load(output / "on_9.npz") as on:
        for key in off.files:
            np.testing.assert_array_equal(off[key], on[key])
