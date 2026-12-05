import numpy as np
import pytest

from chua_verification import DT, GRID, analyse_ensemble, analyse_paired, job_ensemble, planned_outputs


def test_paired_distances_distinguish_first_passage_from_median_curve():
    t = np.array([0.0, 1.0, 2.0, 3.0])
    distances = np.array([[0.0, 0.1, 0.2, 0.0],
                          [0.0, 0.0, 0.1, 0.2],
                          [0.0, 0.0, 0.0, 0.1]])
    initial = np.arange(9, dtype=float).reshape(3, 3)
    curves, passages, summary = analyse_paired(distances, t, initial)
    assert [r["median_distance"] for r in curves] == [0.0, 0.0, 0.1, 0.1]
    threshold = [r for r in passages if r["threshold"] == 0.1]
    assert [r["first_sample_above_tau"] for r in threshold] == [2.0, 3.0, None]
    assert [r["interpolated_passage_tau"] for r in threshold] == [1.0, 2.0, None]
    assert [r["right_censored"] for r in threshold] == [False, False, True]
    assert threshold[-1]["observation_end_tau"] == 3.0
    assert threshold[-1]["x0"] == 6.0
    result = next(r for r in summary if r["threshold"] == 0.1)
    assert result["median_curve_first_sample_above_tau"] is None
    assert result["median_interpolated_passage_tau"] == 2.0
    assert result["n_censored"] == 1


def test_paired_interpolation_and_even_sample_median():
    t = np.array([0.0, 1.0, 2.0])
    initial = np.zeros((2, 3))
    distances = np.array([[0.0, 0.2, 0.3], [0.0, 0.0, 0.4]])
    _, _, summary = analyse_paired(distances, t, initial)
    result = next(r for r in summary if r["threshold"] == 0.1)
    assert result["median_interpolated_passage_tau"] == pytest.approx(0.875)
    assert result["median_curve_interpolated_passage_tau"] == pytest.approx(1.0)
    distances[1] = 0.0
    _, _, summary = analyse_paired(distances, t, initial)
    assert next(r for r in summary if r["threshold"] == 0.1)["median_interpolated_passage_tau"] is None


def test_paired_solver_output_uses_ensemble_grid_and_is_planned(tmp_path):
    initial = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0]])
    cfg = {"ens_T": 12.0, "ens_tol": (1e-12,), "ens_rk4": (DT,)}
    parts = [job_ensemble(initial, cfg["ens_tol"], cfg["ens_T"], GRID, 0.005)]
    _, data, _ = analyse_ensemble(parts, initial, cfg)
    assert data["t"][1] == GRID
    assert data["paired_distances"].shape == (2, 301)
    assert np.array_equal(data["paired_distances"][:, 0], np.zeros(2))
    assert np.all(data["paired_distances"][:, -1] > 0)
    names = planned_outputs(tmp_path, ["png"])
    for suffix in ("curves.csv", "first_passage.csv", "summary.csv"):
        assert str(tmp_path / f"paired_rk4_dop853_{suffix}") in names
