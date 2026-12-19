"""Rebuild the historical American Gut inputs from the dated public snapshot.

Preprocessing credit: Ganchao Wei (https://weigcdsb.github.io/).
Run with --output NEW_DIRECTORY. The tables contain participant metadata.
"""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import biom
import dendropy
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import train_test_split


BASE_URL = "https://ftp.microbio.me/AmericanGut/ag-2017-12-04/"
OTU = "03-otus/100nt/gg-13_8-97-percent/"
MEMBERS = {
    "03-otus.zip": {
        OTU + "otu_table.biom": "d6530cc713c316fb5f1419ef5cdbf7e43cad8f5cab12d6b3239d00fd9a9801ca",
        OTU + "97_otus.tree": "9be30491a7cfe3c75832faef7c2e4e3bcdac390bce6148d1cc6845738bb6c1fb",
    },
    "04-meta.zip": {
        "04-meta/ag-cleaned.txt": "db64b01cfb274a430a7f2ce1d4c039289ca0935d5669ba31ca6d675c903e0383",
    },
}

# Checksums of the four original inputs used in the subject-level study audit.
INPUT_SHA256 = {
    "yx1_abundance.csv": "a893f7080f11b82b8e5616e1390f36ef9b2381da1290165691c9d761f9d2ce1e",
    "yx1_xtrain_raw.csv": "eb8e82007e7c6836f58fb95f3519167973480b04a0ee99961d4c2cb79c6c1078",
    "yx1_xtest_raw.csv": "cbaf6fcdb98f6ca52a1eb069cf8693334b36df7b3254ef3366fd950c72aabadf",
    "yx2_metadata.csv": "54077cd9c186e90003d1b73b23ebf64ba4646c6134f0c58fd672d0a9ae6a30d1",
}


def read_inputs(archive_dir=None):
    """Check extracted member bytes before parsing either public or local ZIPs."""
    inputs = {}
    for filename, members in MEMBERS.items():
        if archive_dir is None:
            import fsspec
            # Range reads avoid downloading the entire 3.8 GB OTU archive.
            source = fsspec.open(BASE_URL + filename, "rb")
        else:
            source = (archive_dir / filename).open("rb")
        with source as stream, ZipFile(stream) as archive:
            for member, expected in members.items():
                data = archive.read(member)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Unexpected SHA-256 for {filename} member {member}")
                inputs[Path(member).name] = data
    return inputs


def abundance_table(table, metadata):
    """Sum counts for duplicate taxonomy strings before filtering samples."""
    ids = table.ids(axis="observation")
    names = ["; ".join(md["taxonomy"]) if md and "taxonomy" in md else str(otu)
             for otu, md in zip(ids, table.metadata(axis="observation"))]
    # Sparse summation preserves the original sorted groupby order without
    # materializing the full 36,405 by 19,524 dense count matrix.
    labels, index = np.unique(np.asarray(names, dtype=object), return_inverse=True)
    collapse = sparse.csr_matrix((np.ones(len(ids)), (index, np.arange(len(ids)))),
                                 shape=(len(labels), len(ids)))
    counts = collapse @ table.matrix_data
    samples = table.ids(axis="sample")
    matched = np.isin(samples, metadata["#SampleID"])
    keep = matched & (np.asarray(counts.sum(axis=0)).ravel() > 5000)
    df = pd.DataFrame(counts[:, keep].toarray(), index=labels, columns=samples[keep])
    # Preserve the original order of operations and use percentage points.
    df = df.apply(lambda col: col / col.sum() * 100, axis=0)
    df = df.loc[df.sum(axis=1) > 10]
    df = df.loc[:, (df == 0).sum(axis=0) <= 0.9 * len(df)]
    means = df.mean(axis=0)
    df = df.loc[:, means >= means.mean()]
    return df, metadata[metadata["#SampleID"].isin(df.columns)], names


def tree_tables(newick, ids, names, retained):
    """Keep the smallest numeric OTU per retained taxonomy, in input order."""
    grouped = {}
    for otu, name in zip(ids, names):
        if name in retained:
            grouped.setdefault(name, []).append(otu)
    representatives = {min(otus, key=int): name for name, otus in grouped.items()}
    tree = dendropy.Tree.get(data=newick.decode("utf-8"), schema="newick")
    tree.retain_taxa_with_labels(list(representatives))
    tree.resolve_polytomies(limit=2, update_bipartitions=False)
    leaves = sorted(tree.leaf_node_iter(), key=lambda leaf: representatives[leaf.taxon.label])
    internal = [node for node in tree.postorder_node_iter() if not node.is_leaf()][::-1]
    numbers = {node: i for i, node in enumerate(leaves + internal, 1)}
    children = [[numbers[child] for child in node.child_nodes()] for node in internal]
    if len(leaves) != len(retained) or any(len(pair) != 2 for pair in children):
        raise ValueError("Unexpected taxon coverage or non-binary phylogenetic tree")
    tips = [representatives[leaf.taxon.label] for leaf in leaves]
    return tips, np.array(children)


def log_tree(train, columns, tips, children):
    """Vectorized microbiome_unet.smooth_transformation with zero added noise."""
    n = len(tips)
    # Axes are nodes and samples. The archived node numbers start at one.
    masses = np.empty((n + len(children) + 1, len(train)))
    closed = train / train.sum(axis=1, keepdims=True)
    masses[1:n + 1] = closed[:, columns.get_indexer(tips)].T
    # Internal nodes are numbered in reverse postorder, starting at the root.
    for node in range(n + len(children), n, -1):
        left, right = children[node - n - 1]
        masses[node] = masses[left] + masses[right]
    # Smooth endpoints only after computing all subtree sums.
    masses[0] = 0
    masses[masses == 0] = 1e-7
    masses[masses == 1] = 1 - 1e-7
    return np.log(masses[children[:, 0]] / masses[children[:, 1]]).T


def write_tables(inputs, output):
    with h5py.File(BytesIO(inputs["otu_table.biom"]), "r") as h5:
        table = biom.Table.from_hdf5(h5)
    meta = pd.read_table(BytesIO(inputs["ag-cleaned.txt"]), dtype=str)
    abundance, metadata, names = abundance_table(table, meta)
    if abundance.shape != (614, 13054) or metadata.shape != (13054, 528):
        raise ValueError("Unexpected dimensions after AGP preprocessing")
    tips, children = tree_tables(inputs["97_otus.tree"], table.ids(axis="observation"),
                                 names, abundance.index)
    # Preserve the historical generator split. Analysis metadata must be
    # joined by #SampleID, since the two original tables differ in row order.
    train, test = train_test_split(np.arange(abundance.shape[1]), test_size=0.2, random_state=1)
    x_train = abundance.values.T[train] / 100
    x_test = abundance.values.T[test] / 100
    abundance.to_csv(output / "yx1_abundance.csv")
    metadata.to_csv(output / "yx2_metadata.csv")
    np.savetxt(output / "yx1_xtrain_raw.csv", x_train, delimiter=",")
    np.savetxt(output / "yx1_xtest_raw.csv", x_test, delimiter=",")
    # These two historical files are retained only for legacy code.
    for role, rows in (("train", train), ("test", test)):
        metadata.iloc[rows].reset_index(drop=True).to_csv(output / f"yx2_metadata_{role}.csv")
    lt = log_tree(x_train, abundance.index, tips, children)
    np.savetxt(output / "yx1_abundance_lt_train.csv", lt, delimiter=",")
    nodes = [[f"Node_{left}", f"Node_{right}"] for left, right in children]
    labels = [f"Node_{i}" for i in range(len(tips) + 1, len(tips) + len(nodes) + 1)]
    pd.DataFrame(nodes, index=labels, columns=["Child.1", "Child.2"]).to_csv(
        output / "yx3_chid_node_df.csv")
    pd.DataFrame(tips, index=range(1, len(tips) + 1)).to_csv(output / "yx4_taxa_name_df.csv")
    np.save(output / "yx5_out_names.npy", abundance.index.to_numpy()[:, None])
    ranks = [(taxon.split("; ") + ["-"] * 7)[:7] for taxon in abundance.index]
    taxa = pd.DataFrame([["-" if v.endswith(("__", "__;")) else v for v in row] for row in ranks],
                        columns=[f"V{i}" for i in range(2, 9)])
    taxa.insert(0, "V1", np.arange(1, len(taxa) + 1))
    taxa.to_csv(output / "yx6_taxa_df.csv", index=False)


def prepare(output, archive_dir=None):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder)
        write_tables(read_inputs(archive_dir), stage)
        for name, expected in INPUT_SHA256.items():
            if hashlib.sha256((stage / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Study input SHA-256 mismatch for {name}. Check dependency versions.")
        stage.rename(output)
    print(f"Verified 3 source members and {len(INPUT_SHA256)} study inputs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New private output directory")
    parser.add_argument("--archive-dir", type=Path, help="Read 03-otus.zip and 04-meta.zip locally")
    args = parser.parse_args()
    prepare(args.output, args.archive_dir)
