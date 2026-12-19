"""Reconstruct the seven real (P) arrays for AGP model selection and final fits.

Input is the four preprocessed real CSVs. No generated samples, checkpoints,
or row-level manifests are needed. Keep the output outside the repository.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .selection_data import EXPECTED_EXCLUSIONS, ORIGINAL_SEED, STUDY_ROLES, _subject_parts
from .AGP_712_data import _nearest_prefix
from .AGP_ci_data import _file_sha256


# SHA-256 of the original fixed_width_selection_20261003/data NumPy files,
# including the header, row order and little-endian float32 representation.
EXPECTED = {
    "selection/train_p.npy": "4f13d0ac334831426f2c0e6e914795731799fff01cc7cba0ffb4e3b3f9ab2c2a",
    "selection/stopping_p.npy": "8780d35a56a9e0d5fdbf2745dbc592e3514654f6c00285580557cea060ffb21b",
    "selection/calibration_p.npy": "78bb959bb8912eeff894ac2c5ea87c5893d0cfff12a6856b6d8142567fa4a1de",
    "selection/evaluation_p.npy": "ddd41906078439d957eae0e59713d207a29dccc12d708e11f3fab65cf80e362d",
    "final/train_p.npy": "0092f192cf13d1c687e2692078eb32def4f120f93c81d0103499878c3ee1788f",
    "final/stopping_p.npy": "e1fa7433398e59f6969b85a7472be80fc579840064ee00b4fd576a81b03982ba",
    "final/test_p.npy": "bf63be3108874ccd738df02e30e7f18e207bda4f68dcabd2906a297e8db7bf5c",
}


def _load(root):
    # Read IDs before pandas can silently rename duplicate columns.
    with (root / "yx1_abundance.csv").open(newline="") as stream:
        ids = pd.Index(next(csv.reader(stream))[1:])
        if not ids.is_unique or (ids.str.strip() == "").any():
            raise ValueError("Abundance sample IDs must be nonempty and unique.")
        reference = pd.read_csv(stream, header=None, index_col=0).to_numpy().T / 100

    metadata = pd.read_csv(root / "yx2_metadata.csv", dtype=str, keep_default_na=False,
                           usecols=["#SampleID", "HOST_SUBJECT_ID"], index_col="#SampleID")
    if not metadata.index.is_unique:
        raise ValueError("Duplicate metadata sample IDs.")
    subjects = metadata.HOST_SUBJECT_ID.reindex(ids).fillna("").str.strip()
    if subjects.str.lower().isin(["", "na", "nan", "none", "unknown", "unspecified",
                                  "not provided", "not applicable", "missing", "no_data", "null"]).any():
        raise ValueError("Missing or ambiguous subject IDs.")

    partitions = train_test_split(np.arange(len(ids)), test_size=0.2, random_state=1)
    for name, rows in zip(("yx1_xtrain_raw.csv", "yx1_xtest_raw.csv"), partitions):
        raw = np.loadtxt(root / name, delimiter=",", ndmin=2)
        if (raw.shape != (len(rows), reference.shape[1]) or not np.isfinite(raw).all()
                or (raw < 0).any() or not np.allclose(raw, reference[rows], atol=1e-14, rtol=1e-13)):
            raise ValueError(f"{name} disagrees with the original abundance split.")
        yield raw.astype("<f4"), pd.DataFrame({"subject_id": subjects.to_numpy()[rows]})


def _first(frame, subjects):
    """Put these subjects first, preserving CSV order within each block."""
    mask = frame.subject_id.isin(subjects)
    return pd.concat([frame[mask], frame[~mask]])


def _arrays(root):
    (train, development), (test, held) = _load(root)

    # AGP_ci_data grouped the development pool by historical train/validation
    # and the eligible test pool by calibration/query. Both orders survive.
    counts = development.groupby("subject_id", sort=True).size()
    order = np.random.default_rng(ORIGINAL_SEED + 1).permutation(counts.index.to_numpy())
    development = _first(development, order[:int(0.8 * len(order))])
    excluded = held.subject_id.isin(order)
    if excluded.sum() != EXPECTED_EXCLUSIONS:
        raise ValueError(f"Expected {EXPECTED_EXCLUSIONS} overlapping real test rows.")
    held = held[~excluded]
    unseen = np.random.default_rng(ORIGINAL_SEED).permutation(np.unique(held.subject_id))
    held = _first(held, unseen[:len(unseen) // 2])

    # Both stages reuse development, with different whole-subject allocations.
    parts = _subject_parts(development, [0.7, 0.1, 0.1, 0.1], 2026100401)
    for role, part in zip(STUDY_ROLES["selection"], parts):
        yield f"selection/{role}_p.npy", train[part.index]

    cut, _ = _nearest_prefix(counts.loc[order].to_numpy(), round(7 * len(train) / 8))
    fit = development.subject_id.isin(order[:cut])
    yield "final/train_p.npy", train[development.index[fit]]
    yield "final/stopping_p.npy", train[development.index[~fit]]
    yield "final/test_p.npy", test[held.index]


def rebuild(data_root: Path, output: Path):
    """Write only the verified arrays to a fresh private directory."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        built = {}
        for name, values in _arrays(data_root):
            path = Path(temporary) / name
            path.parent.mkdir(exist_ok=True)
            np.save(path, values, allow_pickle=False)
            built[name] = _file_sha256(path)
            if built[name] != EXPECTED[name]:
                raise ValueError(f"SHA-256 mismatch for {name}. Check inputs and environment.")
        if built != EXPECTED:
            raise ValueError("Incomplete AGP split reconstruction.")
        Path(temporary).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rebuild(args.data_root, args.output)
    print("Verified all seven AGP real-data arrays against the original SHA-256 hashes.")
