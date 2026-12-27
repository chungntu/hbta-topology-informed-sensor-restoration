"""Verify prepared inputs, response weights and physical consistency statistics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies" / "topology_sensor_placement_hbta"
DATA = ROOT / "data" / "derived" / "hbta"
BASE = json.loads((ROOT / "verification" / "accepted_results.json").read_text(encoding="utf-8"))
MULTISTATE = json.loads((ROOT / "verification" / "multistate_reference.json").read_text(encoding="utf-8"))
TOL = 1e-9


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual: float, expected: float, what: str) -> None:
    if not np.isclose(actual, expected, rtol=0.0, atol=TOL):
        raise AssertionError(f"{what}: {actual} != {expected}")


def verify() -> None:
    for name, expected in BASE["prepared_inputs"].items():
        if sha256_file(DATA / name).lower() != expected.lower():
            raise AssertionError(f"Prepared input hash mismatch: {name}")
    with np.load(STUDY / "outputs" / "virtual_damage_pareto" / "virtual_damage_sensitivity.npz") as bank:
        sensitivity = np.ascontiguousarray(bank["sensitivity"])
    if hashlib.sha256(sensitivity.tobytes()).hexdigest() != BASE["q_md"]["sensitivity_array_sha256"]:
        raise AssertionError("Response-weight bank changed")

    protocol = STUDY / "outputs/topology_coverage_restoration_10sensor/protocol.lock.json"
    cases = json.loads(protocol.read_text(encoding="utf-8"))["cases"]
    if {case["case_name"] for case in cases} != set(BASE["restoration_cases"]):
        raise AssertionError("Unexpected outage scenarios")
    for case in cases:
        name = case["case_name"]
        target = BASE["restoration_cases"][name]
        steps = case["restoration_steps"]
        if [s["restored_sensor_name"] for s in steps] != target["priority_path"]:
            raise AssertionError(f"{name} restoration order changed")
        close(case["initial_coverage"]["lower_tail_mean"],
              target["initial_lower_tail_coverage"], f"{name} initial coverage")
        close(steps[4]["coverage"]["lower_tail_mean"],
              target["five_action_lower_tail_coverage"], f"{name} five repairs")

    physical = json.loads((STUDY / "outputs" / "physical_consistency" / "physical_consistency_results.json")
                          .read_text(encoding="utf-8"))
    expected = BASE["physical_consistency"]
    close(physical["link_level"]["spearman_rho"], expected["link_spearman_rho"], "DS1 link rho (reference)")
    summaries = {row["companion_outage"]: row for row in physical["restoration_consistency"]["all_candidate_rank_results"]}
    for companion in ("AG05", "AG07"):
        close(summaries[companion]["spearman_rho"], expected[f"{companion}_spearman_rho"], f"{companion} rho")

    rows = json.loads((STUDY / "outputs" / "multistate_consistency" / "link_level_all_states.json")
                      .read_text(encoding="utf-8"))["rows"]
    got = {r["state"] + ("" if r["variant"] == "primary" else "/" + r["variant"]): r for r in rows}
    if set(got) != set(MULTISTATE["states"]):
        raise AssertionError("MULTISTATE link-level result set differs from the accepted set")
    for key, acc in MULTISTATE["states"].items():
        close(got[key]["spearman_rho"], acc["spearman_rho"], f"{key} rho")
        if got[key]["location_rank_of_122"] != acc["location_rank_of_122"]:
            raise AssertionError(f"{key} location rank changed")
        if "spearman_ci95" in acc:
            for a, b in zip(got[key]["spearman_ci95"], acc["spearman_ci95"]):
                close(a, b, f"{key} CI")
    close(got["DS1"]["spearman_rho"], expected["link_spearman_rho"], "DS1 across analyses")
    print("SCIENTIFIC_RESULTS_VERIFIED")


if __name__ == "__main__":
    verify()
