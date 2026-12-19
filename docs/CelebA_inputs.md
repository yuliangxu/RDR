# CelebA data and reproduction

The [CelebA results](CelebA.md) include aggregate tables, figures, protocols
and source snapshots. A public checkout supports file verification and
redrawing [Figures 7 and S5](../results/CelebA/publication_figures_synthetic_only/README.md).
Recomputing the fitted scores requires additional inputs.

## Verify the public files

From the repository root, run the following with Python 3.9 or later.
It uses only the standard library and needs no network connection or GPU.

```bash
python3 -B experiments/CelebA/package_paper.py verify
```

The [original manifest](../results/CelebA/manifest.json) covers 302 files,
including 32 PNG/PDF pairs and four frozen source archives. The verifier
also checks the [separate record](../results/CelebA/publication_figures_synthetic_only/verification.json)
for the four synthetic-only PNG/PDF pairs and two tables. The earlier
[verification report](../results/CelebA/verification.json) describes the
checkout at the time of the original export. Its source hashes predate
the extension of the verifier to the synthetic gallery.

## Redraw Figures 7 and S5

The following commands use the versions tested with Python 3.9.25. They
create a temporary environment and write to a new directory without
modifying the checked-in figures.

```bash
work=$(mktemp -d)
python3 -m venv "$work/env"
"$work/env/bin/python" -m pip install numpy==1.26.4 matplotlib==3.9.4 PyMuPDF==1.26.5
"$work/env/bin/python" -B -m experiments.CelebA.synthetic_ranked_figures \
  --output "$work/figures"
diff -qr -x README.md results/CelebA/publication_figures_synthetic_only "$work/figures"
```

The renderer takes the generated portraits from the
[reference PDFs](../results/CelebA/publication_figures_20261003_v2/FIGURES.md#compact-image-samples)
and uses the saved rankings and score ranges. It neither generates new
portraits nor estimates new scores. A silent `diff` indicates that all
eleven generated files match, including the verification record.

## Inputs for additional analyses

| Task | Additional inputs |
| --- | --- |
| Check the displayed portraits against the original scores | Generated pixel arrays, row manifests and repeat-0 predictions for both final roles, both truncations and both representations. The [reference protocol](../results/CelebA/publication_figures_20261003_v2/protocol.json) records the input hashes. |
| Recompute the merged test summaries and null controls | The original final and null runs, including predictions, manifests and completion records for 20 selected fits and 25 null fits. The [archived commands](CelebA.md#reproducible-expanded-data-pipeline) identify their directory layout. |
| Rescore or refit the models | Aligned CelebA images, identity and attribute metadata, exact research split manifests, generated pools and seed lists, Inception features and fitted preprocessing. Rescoring additionally needs the trained checkpoints. The [reproduction guide](../results/CelebA/REPRODUCTION.md#recorded-environment-and-fixed-inputs) lists the versions and stage-specific requirements. |

The [generator record](../results/CelebA/expanded_fid_20260929/provenance/generator_assets.json)
and [FID plan](../results/CelebA/expanded_fid_20260929/plan.json) give the
external model locations and weight checksums. The official CelebA partitions
differ from the research split. Counts alone cannot recover its membership.
The original `/cwork` paths are local to the research cluster. This checkout
does not distribute the full role manifests, image pools, per-image
predictions or trained checkpoints.

With access to the archived final evaluation, set `CELEBA_FINAL_RUN` to
the directory containing `data/` and `evaluation/` for
`final_evaluation_expanded_20261003`. In the same shell as the public redraw,
run the additional check below.

```bash
"$work/env/bin/python" -B -m experiments.CelebA.synthetic_ranked_figures \
  --archive "${CELEBA_FINAL_RUN:?Set the archived final run directory}" \
  --output "$work/checked"
diff -qr "$work/figures" "$work/checked"
```

This checks the 480 displayed entries against the original generated
images, row identities and fitted scores. It leaves the model weights fixed.
