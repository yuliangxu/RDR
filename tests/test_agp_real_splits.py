"""Synthetic checks for the AGP real-only reconstruction."""

from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from experiments.AGP import real_splits as splits


@pytest.fixture
def cohort(tmp_path, monkeypatch):
    # Repeated subjects on both sides, including two cross-split overlaps.
    train, test = train_test_split(np.arange(50), test_size=0.2, random_state=1)
    ids = [f"sample-{i}" for i in range(50)]
    subjects = np.array([f"person-{i:02d}" for i in range(50)])
    subjects[train[3]] = subjects[train[2]]
    subjects[test[3]] = subjects[test[0]]
    subjects[test[1]] = subjects[train[0]]
    subjects[test[-1]] = subjects[train[-1]]
    monkeypatch.setattr(splits, "EXPECTED_EXCLUSIONS", 2)
    metadata = pd.DataFrame({"#SampleID": ids, "HOST_SUBJECT_ID": subjects})
    metadata.iloc[::-1].to_csv(tmp_path / "yx2_metadata.csv")
    abundance = np.column_stack((np.arange(1, 51), np.arange(99, 49, -1)))
    pd.DataFrame(abundance.T, columns=ids).to_csv(tmp_path / "yx1_abundance.csv")
    values = abundance / 100
    np.savetxt(tmp_path / "yx1_xtrain_raw.csv", values[train], delimiter=",")
    np.savetxt(tmp_path / "yx1_xtest_raw.csv", values[test], delimiter=",")
    return values.astype("<f4")


def test_exact_membership_order_and_no_extra_files(tmp_path, cohort, monkeypatch):
    # Positions in the original abundance table, before the seed-1 split.
    order = {
        "selection/train_p.npy": [32, 39, 21, 36, 42, 49, 26, 22, 13, 41, 17, 45, 24, 33,
                                  14, 30, 18, 20, 7, 11, 9, 43, 23, 28, 25, 16, 0, 5],
        "selection/stopping_p.npy": [19, 6, 47, 37],
        "selection/calibration_p.npy": [4, 10, 34, 8],
        "selection/evaluation_p.npy": [1, 15, 12, 44],
        "final/train_p.npy": [32, 39, 21, 36, 19, 42, 49, 26, 22, 13, 41, 17, 45, 24,
                              4, 33, 14, 30, 10, 34, 18, 20, 6, 7, 47, 1, 15, 11, 9,
                              12, 43, 37, 28, 25, 8],
        "final/stopping_p.npy": [23, 44, 16, 0, 5],
        "final/test_p.npy": [27, 40, 38, 48, 2, 3, 29, 46],
    }
    assert order.keys() == splits.EXPECTED.keys()
    for name, rows in order.items():
        buf = BytesIO()
        np.save(buf, cohort[rows], allow_pickle=False)
        monkeypatch.setitem(splits.EXPECTED, name, sha256(buf.getvalue()).hexdigest())
    output = tmp_path / "split"
    splits.rebuild(tmp_path, output)
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == set(order)
    for name, rows in order.items():
        np.testing.assert_array_equal(np.load(output / name), cohort[rows])
    with pytest.raises(FileExistsError):
        splits.rebuild(tmp_path, output)


@pytest.mark.parametrize("fault", ["metadata", "order", "hash"])
def test_reject_bad_inputs_without_publishing_partial_results(tmp_path, cohort, fault):
    if fault == "metadata":
        path = tmp_path / "yx2_metadata.csv"
        metadata = pd.read_csv(path, index_col=0)
        metadata.iloc[0, 0] = metadata.iloc[1, 0]
        metadata.to_csv(path)
        expected = "Duplicate metadata"
    elif fault == "order":
        path = tmp_path / "yx1_xtrain_raw.csv"
        np.savetxt(path, np.loadtxt(path, delimiter=",")[::-1], delimiter=",")
        expected = "original abundance split"
    else:
        # Synthetic values do not match the historical study hashes.
        expected = "SHA-256 mismatch"
    output = tmp_path / "split"
    with pytest.raises(ValueError, match=expected):
        splits.rebuild(tmp_path, output)
    assert not output.exists()
