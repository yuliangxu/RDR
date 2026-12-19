"""Small, offline checks for the public AGP data reconstruction."""
import hashlib
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

# Preprocessing uses its own optional dependencies.
pytest.importorskip("biom")
pytest.importorskip("dendropy")
from experiments.AGP import AGP1_data_preprocessing as agp


def test_validate_member_before_processing(tmp_path, monkeypatch):
    assert agp.BASE_URL == "https://ftp.microbio.me/AmericanGut/ag-2017-12-04/"
    expected = hashlib.sha256(b"input").hexdigest()
    monkeypatch.setattr(agp, "MEMBERS", {"04-meta.zip": {"04-meta/example": expected}})
    for data in (b"input", b"other"):
        with ZipFile(tmp_path / "04-meta.zip", "w") as z:
            z.writestr("04-meta/example", data)
        if data == b"input":
            assert agp.read_inputs(tmp_path) == {"example": data}
        else:
            with pytest.raises(ValueError, match="SHA-256"):
                agp.read_inputs(tmp_path)


def test_taxonomy_collapse_and_read_depth_boundary():
    # Equal to 5,000 reads, above it, and above it without metadata.
    table = agp.biom.Table(
        np.array([[1000, 1600, 3000], [1000, 1400, 3000], [3000, 3000, 3000]]),
        ["1", "2", "3"], ["a", "b", "c"],
        observation_metadata=[{"taxonomy": [t]} for t in ("x", "x", "y")],
    )
    meta = pd.DataFrame({"#SampleID": ["b", "a"]})
    frame, matched, _ = agp.abundance_table(table, meta)
    assert frame.index.tolist() == ["x", "y"]
    assert frame.columns.tolist() == matched["#SampleID"].tolist() == ["b"]
    np.testing.assert_array_equal(frame.to_numpy(), [[50.0], [50.0]])


def test_tree_order_and_endpoint_smoothing():
    # Leaf order differs from the source order. Node 4 is the parent of node 5.
    inputs = np.array([[0., 1., 3.], [0., 0., 2.]])
    result = agp.log_tree(inputs, pd.Index(["b", "a", "c"]), ["a", "b", "c"],
                          np.array([[5, 3], [1, 2]]))
    np.testing.assert_allclose(result, np.log([[1/3, .25/1e-7], [1e-7/(1-1e-7), 1.]]))


def test_invalid_outputs_are_not_published(tmp_path, monkeypatch):
    output = tmp_path / "new"
    monkeypatch.setattr(agp, "read_inputs", lambda _: {})
    monkeypatch.setattr(agp, "write_tables",
                        lambda _, d: (d / "yx1_abundance.csv").write_text("changed"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        agp.prepare(output)
    assert not output.exists()
    with pytest.raises(FileExistsError):
        agp.prepare(tmp_path)
