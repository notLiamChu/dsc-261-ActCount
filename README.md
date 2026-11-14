# SD3.5 numeracy data generation

This repository contains the code for a 600-generation study of whether early
SD3.5 Medium features can help predict **numerical correctness**. The design is
10 object classes x requested counts 3-6 x 15 independently seeded generations
per class/count pair. It saves final images, scheduler latents, and intermediate
denoiser features. Numerical correctness is assessed from the final image; the
PCA figures below are visualizations, not a trained detector.

## What each generation saves

| File | Contents |
| --- | --- |
| `ID.png` | Final 1024 x 1024 generation for human count annotation. |
| `ID.safetensors` | Latents (`16 x 128 x 128`) at 0, 10, 20, 30, 40, 50, 100%; prompt-conditioned Block 20 image-token features (`1536 x 48 x 48`) at 0, 10, 20, 30, 40, 50%. |
| `ID.json` | Prompt, hashed seed, model settings, tensor shapes, and scheduler timing. |

The latent at 0% is initial noise. The **Block 20 feature at 0%** is captured
inside the first denoiser call, after that block has processed the prompt and
noise. The code preserves the raw feature channels; PCA is a separate analysis.

The prompts, object/count cells, IDs, and unique seeds are defined in
[`make_manifest_v3.py`](make_manifest_v3.py). Generation and feature capture
are in [`generate_v3.py`](generate_v3.py). The full Delta job uses
[`delta_smoke_v3_full.sbatch`](delta_smoke_v3_full.sbatch): 120 array tasks,
five images per task, and up to three single-A100 tasks at once. See
[`docs/DELTA_SETUP.md`](docs/DELTA_SETUP.md) for setup and run commands and
[`TEAM_WALKTHROUGH.md`](TEAM_WALKTHROUGH.md) for a file-by-file explanation.

## What appears in the early features

These two figures show five **apple/count-5 prompts**. Each row is one seed;
columns show the saved Block 20 features over denoising time and the final
generated image. The maps have a shared color scale across stages and PCA
cutoffs, so the two figures can be compared. Object-like spatial patterns are
visible by 10% in these examples, but brightness does not measure count
correctness or prove that an early count is fixed.

![Five apple/count-5 samples at six denoising checkpoints, showing cumulative Block 20 PCA energy for PCs 1-3 beside final images.](docs/figures/block20-cumulative-pc1-3.png)

![The same five samples and checkpoints, showing cumulative Block 20 PCA energy for PCs 1-48 on the same color scale.](docs/figures/block20-cumulative-pc1-48.png)

To make the viewer, [`visualize_block20_v3.py`](visualize_block20_v3.py) fits a
**48-component PCA basis** using 55 *other* generations: five seeds from each
of 11 completed object/count cells, excluding the displayed apple/count-5
cell. From each reference image it samples 128 positions at 0%, 10%, and 20%:
`55 x 3 x 128 = 21,120` vectors of 1,536 channels. The script subtracts their
mean and fits PCA across channels. It freezes that basis before projecting all
six stages of the five displayed generations.

At each 48 x 48 position, the projection produces 48 signed PCA scores. The
cumulative heat map for PCs 1 through `k` is
`sqrt(score_1^2 + ... + score_k^2)`. Thus the first figure uses `k=3`, and the
second uses `k=48`. Those cutoffs capture **54.8%** and **82.9%** of variance
in the sampled reference features, respectively. The heat map is a spatial
summary of projected feature magnitude. It is not an image decoded from the
features. The saved [example fit metadata](examples/block20-cell02-cumulative.pca48.json)
records the reference IDs, fit settings, and variance at every three-PC cutoff.

The interactive HTML viewer additionally offers cutoffs 3, 6, ..., 48,
per-cutoff contrast, and an RGB view of signed PCs 1-3. It is generated from
[`block20_viewer_template.html`](block20_viewer_template.html) by the PCA
script. The figures above were exported from that viewer using
[`tools/export_readme_figures.ps1`](tools/export_readme_figures.ps1). The
self-contained viewer and fitted basis are distributed as a separate small
archive; generated images and raw feature packets remain on Delta.

## Evaluation boundary

This reference PCA fit was made for exploration before the new dataset was
annotated. It is **not** a fold-safe preprocessing fit or an estimate of probe
performance. A numerical-correctness experiment must first annotate the final
images, exclude ambiguous examples, hold out test data, and fit any PCA or
learned probe using training data only. [`make_review_sheet_v3.py`](make_review_sheet_v3.py)
creates a blank review sheet; [`verify_v3.py`](verify_v3.py) checks generated
packet integrity.

The repository intentionally excludes the 600-image output, raw tensors,
model weights, Hugging Face credentials, and Delta caches.
