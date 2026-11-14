# SD3.5 numeracy v3: code walkthrough

This is the source for the 600-image SD3.5 Medium numeracy run and the Block 20
PCA viewer. The generated images and raw feature packets live on Delta and are
not in this code archive. The separate viewer tar contains the five-image HTML
viewer and its saved PCA basis.

## What was generated

`make_manifest_v3.py` defines 10 classes (apple, cup, bottle, book, chair,
backpack, umbrella, cat, dog, toy car), requested counts 3-6, and 15 replicates
per class/count pair. This makes 600 prompts. Each prompt gets a distinct,
deterministically hashed seed. The prompt asks for a studio photograph with
exactly the requested number of separated, countable objects.

`generate_v3.py` uses `stabilityai/stable-diffusion-3.5-medium` at 1024 x 1024,
40 denoising steps, guidance scale 4.5, and bfloat16. It writes, for each ID:

| File | Contents |
| --- | --- |
| `ID.png` | Final generated image. |
| `ID.safetensors` | Scheduler latents (`16 x 128 x 128`) at 0, 10, 20, 30, 40, 50, 100%; prompt-conditioned Block 20 features (`1536 x 48 x 48`) at 0, 10, 20, 30, 40, 50%. |
| `ID.json` | Prompt, seed, model/settings, feature keys and shapes, step/timestep metadata. |

The latent at 0% is initial noise. The Block 20 feature at 0% comes *during*
the first denoiser call, after the prompt-conditioned branch has passed through
Block 20. The code takes that branch's image tokens, restores their spatial
grid, and bilinearly resizes it to 48 x 48. Those 1,536 feature channels are
saved without PCA so later analyses can choose their own training-only basis.

## How the Delta job is split

`delta_smoke_v3_full.sbatch` creates 120 array tasks, with at most three running
at once. Each task requests one A100 and processes five replicates of one
class/count cell. Task IDs 0-39 process replicates 0-4, IDs 40-79 process 5-9,
and IDs 80-119 process 10-14. The script currently requests 45 minutes per
task. The live job was initially submitted with 90 minutes and its pending
tasks were changed to 45 minutes after observed runtimes; this change affects
scheduling, not image-generation settings.

The generator skips packets with compatible metadata, a readable PNG, and the
expected tensor keys, so a failed array task can be resubmitted without
regenerating finished images. `verify_v3.py` additionally checks packet shapes
and metadata after generation.

## How the cumulative PCA HTML was made

`delta_block20_viewer.sbatch` runs `visualize_block20_v3.py`, which loads five
apple/count-5 generations (IDs `0002`, `0042`, `0082`, `0122`, `0162`). It fits
PCA on *different* samples: the first five replicates from completed cells
0-11, excluding cell 2. These 55 references cover apples at counts 3, 4, 6;
cups at 3-6; and bottles at 3-6.

For each reference image, the script reads its 0%, 10%, and 20% Block 20 maps.
It samples 128 spatial positions from each map, giving
`55 x 3 x 128 = 21,120` vectors of 1,536 channel values. It computes their
channel-wise mean, fits approximate low-rank PCA (`q=56`, `niter=3`, seed 42),
and keeps 48 ordered components. No displayed image, reference stage after
20%, or final PNG enters this fit. The basis is then frozen.

For each displayed image and stage, every 1,536-channel feature vector is
centered with that reference mean and projected onto the 48 components. This
creates 48 signed score maps, each 48 x 48. For a cutoff `k` in 3, 6, ..., 48,
the default heat map at each position is

`energy_k = sqrt(score_1^2 + ... + score_k^2)`.

The default color ramp uses one scale: the 99th percentile of 48-PC energy in
the reference pixels. It is shared across stages and cutoffs. The optional
per-cutoff mode uses each cutoff's own reference 99th percentile to reveal
weaker structure. The optional PC 1-3 RGB mode maps three signed scores to
colors. The percentage shown in the HTML is *cumulative variance of reference
feature vectors*, not energy at a pixel, a correctness score, or a probability.

`block20_viewer_template.html` supplies the HTML/CSS/JavaScript. The Python
script embeds all rendered maps and downsampled final-image previews as PNG
data URLs, so the HTML can be opened without a web server. It also writes
`.pca48.safetensors` (mean, component vectors, color scales) and `.pca48.json`
(fit metadata and reference IDs). The viewer tar contains these three files.
`examples/block20-cell02-cumulative.pca48.json` is a copy of the fit metadata
for the viewer you saw.

This PCA fit is for exploratory visualization. It uses a small, convenient
reference subset and was not fitted inside a training fold. It does not train
or test a numeracy predictor. For a held-out probe experiment, fit compression
on each fold's training data only, then apply the fixed transform to validation
or test data. The final PNGs still need human count annotations.

## File map

| File | Role |
| --- | --- |
| `make_manifest_v3.py` | Prompts, cells, IDs, unique seeds. |
| `generate_v3.py` | Diffusion run and Block 20 capture. |
| `delta_smoke_v3_full.sbatch` | Full array scheduling. |
| `delta_smoke_v3.sbatch` | Small-run scheduling. |
| `verify_v3.py` | Integrity check. |
| `make_review_sheet_v3.py` | Blank human-annotation sheet. |
| `visualize_block20_v3.py` | PCA fit, projection, map rendering. |
| `block20_viewer_template.html` | Interactive viewer template. |
| `delta_block20_viewer.sbatch` | Viewer job scheduling. |
| `package_block20_share_v3.py` | Optional archive including the five raw feature packets. |
| `requirements-delta-v3.txt` | Delta Python dependencies. |
| `README.md` | Setup and execution commands. |

The manifest is regenerated deterministically with
`.venv-sd35/bin/python make_manifest_v3.py`. See `README.md` for Delta setup,
job submission, and verification commands.
