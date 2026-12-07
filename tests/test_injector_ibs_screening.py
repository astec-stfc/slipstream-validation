"""Tier 0: uncertainty cannot hide an unconverged or mismatched IBS screening point."""
import copy
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reviews" / "injector_ibs"))
screening = importlib.import_module("ibs_screening")

pytestmark = pytest.mark.tier0


def case(on, off=100.):
    def run(value, seed):
        return {"collision_seed": seed, "slices": [{"sigma_E_dechirped_eV": value}]}

    return {"plane_m": 1., "slice_edges_m": [-1e-3, 1e-3], "source_seed": 0, "n_particles_requested": 1000,
            "provenance": {"inputs": {"machine": "hash"}, "study_sha256": "worker", "slipstream": {"commit": "abc"},
                           "generator_seed": 0, "generator_sequence": "sobol", "generator_overrides": {}},
            "settings": {"max_impact_parameter_m": 1e-5, "coulomb_log": None, "model": "nanbu", "backend": "torch"},
            "runs": [run(off, None), *(run(v, i) for i, v in enumerate(on))]}


def test_a_quiet_refinement_with_a_small_change_fits_the_declared_targets():
    found = screening.compare(case([110., 110., 110.]), case([110.2, 110.2, 110.2]))
    assert found["increment_change_bound_eV"] == pytest.approx(.2)
    assert found["increment_target_eV"] == pytest.approx(1.02)
    assert found["within_screening_targets"]


def test_identical_means_with_large_seed_noise_do_not_count_as_convergence():
    found = screening.compare(case([110., 110., 110.]), case([100., 110., 120.]))
    assert found["increment_change_eV"]["mean"] == 0.
    assert found["increment_change_bound_eV"] > 17.
    assert not found["within_screening_targets"]


def test_correlated_refinement_noise_cannot_hide_an_unresolved_reference_increment():
    noisy = case([90., 110., 130.])
    found = screening.compare(noisy, noisy)
    assert found["increment_change_bound_eV"] == 0.
    assert found["reference_increment_eV"]["mean"] == 10.
    assert found["reference_increment_eV"]["standard_error"] > 11.
    assert not found["increment_resolved"] and not found["within_screening_targets"]


@pytest.mark.parametrize("on", [[110.], [110., 110.], [None, 110., 110.]])
def test_fewer_seeds_or_missing_values_do_not_pass(on):
    assert not screening.compare(case(on), case(on))["within_screening_targets"]


@pytest.mark.parametrize("change", ["plane", "source", "cutoff"])
def test_changed_physical_inputs_or_cutoffs_cannot_be_called_numerical_refinement(change):
    base = case([110., 110., 110.])
    different = copy.deepcopy(base)
    if change == "plane":
        different["plane_m"] = 2.
    elif change == "source":
        different["provenance"]["inputs"] = {"machine": "different hash"}
    else:
        different["settings"]["max_impact_parameter_m"] *= .5
    with pytest.raises(ValueError, match="different|changed"):
        screening.compare(base, different)


def test_incomplete_matrix_does_not_pass_even_if_every_available_point_matches():
    point = case([110., 110., 110.])
    result = screening.analyse({"base": point, "particles": point})
    assert result["state"] == "incomplete" and "cells" in result["missing_cases"]
    assert not result["numerical_targets_met"] and result["convergence_state"] == "not_established"


@pytest.mark.parametrize("name,on", [("model", [None, 110., 110.]), ("cutoff", [110.])])
def test_required_case_names_do_not_hide_missing_measurements(name, on):
    cases = {key: case([110., 110., 110.]) for key in screening.REQUIRED}
    cases[name] = case(on)
    result = screening.analyse(cases)
    assert result["state"] == "incomplete" and result["unusable_cases"] == [name]
    assert not result["numerical_targets_met"]


def test_complete_quiet_screening_still_does_not_claim_physical_convergence():
    result = screening.analyse({name: case([110., 110., 110.]) for name in screening.REQUIRED})
    assert result["state"] == "screening_complete" and result["numerical_targets_met"]
    assert result["convergence_state"] == "not_established"
