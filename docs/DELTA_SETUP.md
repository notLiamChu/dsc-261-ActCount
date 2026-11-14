# SD3.5 Medium numeracy smoke test v3

This source package generates 600 images: 10 object classes x requested counts 3-6 x 15 independent seeds. It uses the official `stabilityai/stable-diffusion-3.5-medium` Diffusers pipeline at 1024 x 1024, 40 steps, guidance 4.5, and bfloat16. These sampling settings follow the [model card](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium). The class list lives in `make_manifest_v3.py`. This document records the Delta setup and the original archive-based upload workflow; a Git clone of this repository can supply the same source files.

Each generation saves its final PNG and a safetensors bundle with scheduler latents at 0, 10, 20, 30, 40, 50, and 100% and **prompt-conditioned image-token features from transformer block 20** at 0, 10, 20, 30, 40, and 50%. The block feature is taken *before* the next denoising step at that checkpoint; `block20_000` is from the first denoiser call, while `latent_000` is the initial noise. For the features, the image-token grid is reshaped to a spatial map and bilinearly resized to 48 x 48. The raw channel dimension is retained. The matching JSON records the exact step, scheduler timestep, settings, tensor shapes, prompt, and seed.

Block 20 follows [Probe-Select's SD3.5 Medium choice](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Guo_Toward_Early_Quality_CVPR_2026_supplemental.pdf). Its paper used PCA to reduce these features to 48 channels. V3 stores the resized **raw** block features so that a PCA basis can later be fitted using training data only and applied to validation/test data. Expect roughly 25-30 GiB of tensor data for all 600 generations; leave it on Delta's work filesystem. The final PNG is not duplicated as a raw RGB tensor.

## Upload from Windows PowerShell

From the `Diffusion Steering` workspace, upload the source archive supplied with this package:

```powershell
scp .\sd35-numeracy-smoke-v3-source.tar.gz lchu4@login.delta.ncsa.illinois.edu:~/
```

## Set up on Delta

The SD3.5 Medium model has a [separate Hugging Face access gate](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium). Accept it with the account already used for the v2 model before the first GPU job. The scripts use `/work/hdd/bbjr/$USER` because `$SCRATCH` was unset in the earlier Delta session.

Run these from your Delta login shell:

```bash
mkdir -p "$HOME/sd35-numeracy-v3"
tar -xzf "$HOME/sd35-numeracy-smoke-v3-source.tar.gz" -C "$HOME/sd35-numeracy-v3" --strip-components=1
cd "$HOME/sd35-numeracy-v3"
module load pytorch-conda/2.8
python -m venv --system-site-packages .venv-sd35
.venv-sd35/bin/python -m pip install -r requirements-delta-v3.txt
.venv-sd35/bin/python make_manifest_v3.py
```

The manifest command prints `600 rows, 600 unique seeds`. Re-running it is deterministic. Each array task handles one object/count cell on the full 40-task run. A smaller pilot can use four tasks, distributing cells across them without changing output paths. Output IDs are `0000` through `0599` and remain stable on resubmission.

## Technical pilot, then full run

The first command runs four images, one each at counts 3-6 for the first class. It uses the same output root as the full run, which will skip valid pilot images.

```bash
sbatch --account=bbjr-delta-gpu --array=0-3%1 --time=01:00:00 --export=ALL,V3_LIMIT=4,V3_NUM_SHARDS=4 delta_smoke_v3.sbatch
```

After the pilot job completes, check its `sacct` state and verify all four image/tensor bundles:

```bash
sacct -j JOB_ID -X --format=JobID,State,ExitCode,Elapsed
.venv-sd35/bin/python verify_v3.py --output-root "/work/hdd/bbjr/$USER/sd35-numeracy-v3" --limit 4
```

Inspect the four PNGs and the log. For a broader class/count pilot, generate the first two replicates of every cell with four workers:

```bash
sbatch --account=bbjr-delta-gpu --array=0-3%2 --export=ALL,V3_LIMIT=80,V3_NUM_SHARDS=4 delta_smoke_v3.sbatch
```

After that job completes, run `verify_v3.py` with `--limit 80` and inspect the PNGs for class ambiguity before launching the full array. For the 600-image run, use the checkpointed script. It creates 120 array tasks: each task generates five replicates of one object/count cell, and three tasks together complete that cell's 15 images. At most three one-A100 tasks run simultaneously; each requests 45 minutes, following the observed full-run task times. Existing valid image packets are skipped on resubmission:

```bash
sbatch --account=bbjr-delta-gpu delta_smoke_v3_full.sbatch
```

Task IDs `0-39`, `40-79`, and `80-119` cover replicates `0-4`, `5-9`, and `10-14`, respectively. If a task times out or fails, the images it saved remain usable. Resubmit the failed task ID with `sbatch --account=bbjr-delta-gpu --array=TASK_ID delta_smoke_v3_full.sbatch`; the generator skips its already valid packets.

After completion:

```bash
sacct -j JOB_ID -X --format=JobID,State,ExitCode,Elapsed
.venv-sd35/bin/python verify_v3.py --output-root "/work/hdd/bbjr/$USER/sd35-numeracy-v3"
```

The model checkpoint and Hugging Face cache default to `/work/hdd/bbjr/$USER/hf-cache/hub`. Override `HF_HUB_CACHE`, `V3_VENV`, or `V3_OUTPUT_ROOT` in the submitted environment if needed. Use a **new output root** when changing the model, block, sampling settings, or prompt manifest.

## Block-20 PCA viewer for one five-image batch

Once full-run array tasks `0-11` complete, the first five `apple`/count-5 packets (`0002`, `0042`, `0082`, `0122`, `0162`) and 55 separate reference packets are available. Submit a visualization job from the unpacked directory:

```bash
sbatch --account=bbjr-delta-gpu delta_block20_viewer.sbatch
```

It fits one 48-component PCA basis to sampled Block 20 pixels at 0%, 10%, and 20% from completed cells `0-11`, excluding the displayed cell. It freezes that basis before projecting the five count-5 examples at every stage. Thus, neither later stages nor final images enter the fit, and none of the displayed seeds enters the reference set. The HTML shows cumulative spatial energy from PCs 1-3, 1-6, ..., 1-48 and the corresponding cumulative explained variance from the reference fit. The default heat map uses one reference-based scale across stages and cutoffs; a per-cutoff scale and the PC 1-3 RGB view are optional. This is a small independent reference set for visualization, not the final train-fold PCA basis for probe training. The job writes `block20-cell02-cumulative.html`, `.pca48.safetensors`, and `.pca48.json` in the same directory. To inspect another completed cell, set `V3_VIEWER_CELL` to `0-39`; `V3_VIEWER_REPLICATE_START` selects any five consecutive replicates between 0 and 14.

Download from Windows PowerShell and open the file:

```powershell
scp lchu4@login.delta.ncsa.illinois.edu:~/sd35-numeracy-v3/block20-cell02-cumulative.html .\
Start-Process .\block20-cell02-cumulative.html
```

To share the raw five-image batch with the HTML viewer, upload `package_block20_share_v3.py` to the same Delta directory and run:

```bash
.venv-sd35/bin/python package_block20_share_v3.py --output-root "/work/hdd/bbjr/$USER/sd35-numeracy-v3"
```

This writes `sd35-block20-cell02-share.tar.gz` with `viewer.html`, its frozen PCA48 basis, all five full-size PNGs, JSON metadata, raw safetensors packets, a five-row manifest, a short README, and SHA-256 hashes. The standalone HTML remains the convenient viewing copy; the archive includes the raw features for later analysis.

## Annotation and evaluation

The generated data is unlabeled until the final PNGs are reviewed. For each image, record `observed_count` when countable, a separate `ambiguous/unusable` status when it is not, and a note explaining border, overlap, partial-object, or class errors. Binary numeracy correctness is `observed_count == target_count` for clear images. Keep a held-out set and fit any feature compression or learned probe only on the training side. The primary evaluation should compare candidate seeds within each identical object/count prompt.

To make a blank review CSV after generating the manifest, run `.venv-sd35/bin/python make_review_sheet_v3.py`. Its `image_path` values are relative to the output root. It refuses to overwrite a sheet that may contain annotations.
