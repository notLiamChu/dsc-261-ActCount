# Experimental procedures

The [DSC 261 final report](DSC_261_Final_Report.pdf) defines the experimental methods described here. Commands point to existing supplied implementations. Historical output files are preserved as artifacts. Some teammate experiments and their full execution environments are outside the supplied workspace.

Run Bash commands on the original Linux/Delta GPU environment or an equivalent system. PowerShell commands are for Windows annotation and packaging. Original launchers contain allocation and filesystem settings; use an appropriate account, matching layout, or supported environment overrides.

## 1. Dataset generation and feature capture

Report Section 2.1 constructs 600 generations: ten object classes, requested counts three through six, and 15 generations per class/count cell against a simple background. Alongside final images, it records conditional image-token activations from transformer block 20 at 0-50% progress in 10% increments.

Use `Data Generation/smoke-v3/make_manifest_v3.py`, `generate_v3.py`, and `verify_v3.py`. Copy that component to `~/sd35-numeracy-v3` on Delta. From the copied directory:

```bash
module load pytorch-conda/2.8
python -m venv --system-site-packages .venv-sd35
.venv-sd35/bin/python -m pip install -r requirements-delta-v3.txt
.venv-sd35/bin/python make_manifest_v3.py
```

The generator captures resized raw Block-20 features and scheduler latents with matching metadata. Model access for `stabilityai/stable-diffusion-3.5-medium` is required. The supplied launchers provide pilot and full-run entry points:

```bash
sbatch --account=YOUR_DELTA_ACCOUNT --array=0-3%1 --time=01:00:00 --export=ALL,V3_LIMIT=4,V3_NUM_SHARDS=4 delta_smoke_v3.sbatch
# After successful pilot completion, inspect the images and verify packets:
.venv-sd35/bin/python verify_v3.py --output-root "/work/hdd/bbjr/$USER/sd35-numeracy-v3" --limit 4
sbatch --account=YOUR_DELTA_ACCOUNT delta_smoke_v3_full.sbatch
# After all tasks finish successfully:
.venv-sd35/bin/python verify_v3.py --output-root "/work/hdd/bbjr/$USER/sd35-numeracy-v3"
```

Use `V3_OUTPUT_ROOT`, `V3_VENV`, and supported cache overrides when needed. `Archive/share-legacy/v3-transfer/package_v3_data.sbatch` packages verified generation packets into class archives. It assumes the original `~/sd35-numeracy-v3` environment and `/work/hdd/bbjr/$USER` layout; inspect its paths before submission.

## 2. Final-image annotation and PCA heatmaps

Record the observed number of requested objects in each final image and whether that count matches the request. Exclude images whose counts cannot be verified from supervised evaluation, as described in the paper.

`Shares/v3-annotation/index.html` provides the final-image viewer. Restore PNGs at `Shares/v3-annotation/images/cell-XX/NNNN.png` before opening it. The original workspace contains this PNG tree outside the consolidated folder. Edits are saved in browser storage; export JSON to preserve them. The existing PowerShell packaging entry point is:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\Shares\v3-annotation\prepare_annotated_share.ps1' -ExportedReviews '.\Shares\v3-annotation\completed-reviews.json'
```

The paper uses a 48-component channel-wise PCA representation of Block-20 activations, yielding spatial representations of shape `(48, 48, 48)`. `Data Generation/smoke-v3/visualize_block20_v3.py` and its viewer template provide the supplied visualization tooling; `delta_block20_viewer.sbatch` launches it on Delta.

For blinded counting at 20% progress, use `Hallucination Detection/v3-heatmap-annotations/heatmap-20-full/index.html`. Its rendered maps, basis, and annotation tools are included. Count objects from early heatmaps without viewing corresponding final images, following the paper's manual-counting procedure. The root `sd35-block20-20pct-all-annotations.json` is the supplied exported annotation file.

## 3. CNN/SAM environment and data preparation

Keep generation, CNN/SAM, and Molmo environments separate. Their supplied dependency records belong to different execution environments:

| Component | Dependency record |
| --- | --- |
| Generation | `Data Generation/smoke-v3/requirements-delta-v3.txt` with the original Delta PyTorch module |
| CNN/SAM | `cnn_sam_repro/requirements.txt`, the supplied Python 3.14 environment freeze with CUDA-specific Torch packages |
| Molmo2 | Separate environment using `transformers==4.57.1`, `accelerate`, `einops`, `decord2`, and `molmo_utils` |

The original CNN freeze is preserved as supplied. Installation depends on Python, operating system, CUDA, and package availability. No replacement pins or combined lockfile were introduced. Full dependency installation and GPU experiments were not performed during consolidation.

Obtain the ten original `sd35-v3-<class>.tar.gz` archives and place them under `cnn_sam_repro/data/sd35-numeracy-v3-share/`. Verify their hashes against the included `SHA256SUMS`. These raw v3 archives and extracted arrays were not present in the supplied inputs. They can also be produced by the generation and packaging procedures above. Preserve four-digit sample IDs when joining files.

Activate a compatible CNN/SAM environment and run from `cnn_sam_repro/`:

```bash
mkdir -p out-rerun
python -I src/extract.py data/sd35-numeracy-v3-share data
python -I src/extract_timesteps.py data/sd35-numeracy-v3-share data
```

These scripts restore final PNGs and intermediate arrays. Use completed review labels at `data/sd35-numeracy-v3-share/sd35-v3-reviews.json` instead of blank sheets inside generation archives. Reserve sufficient disk space for raw packets and all-stage feature arrays.

## 4. SAM supervision and center-peak CNN

Report Section 2.2 prompts SAM 3 with each final image's object class. Instance masks supply generated counts and object centers. Gaussian peaks at those centers define CNN supervision. Final images create labels and are not CNN inputs.

Supplied SAM outputs are in `cnn_sam_repro/data/sam3/`. To regenerate them in a separate location, run from `cnn_sam_repro/`:

```bash
python -I src/sam3_run.py data/sd35-numeracy-v3-share/sd35-v3-reviews.json data/images data/sam3-rerun
```

The script loads `facebook/sam3`; obtain its model access and compatible environment first. It skips existing outputs for resumability.

The paper's CNN receives the 48-channel Block-20 representation at 20% denoising, object class, and requested count. It predicts a center map; counting peaks produces an object count. A mismatch with the request flags a possible failed generation.

Using the bundled SAM targets, run the supplied training entry point:

```bash
python -I src/probe_centers.py data data/sd35-numeracy-v3-share/sd35-v3-reviews.json data/sam3 out-rerun block20_020
```

Use the existing positional feature argument and a separate output directory to keep reruns apart from supplied artifacts. Internal model and training settings remain unchanged.

## 5. Five-fold evaluation

The paper stratifies by object class and requested count. Each fold has 378 training, 54 validation, and 108 test images, with every eligible image tested once. Evaluate predicted counts against manual final-image counts. Exact-count evaluation compares predicted and human counts; failure detection evaluates flags on generations that fail the requested count.

Existing split records are in `cnn_sam_repro/out/splits/`. `src/export_splits.py` exports the implementation's split assignments and expects the baseline prediction file produced by `src/probe.py`. To execute those supporting entry points from `cnn_sam_repro/`:

```bash
python -I src/probe.py data data/sd35-numeracy-v3-share/sd35-v3-reviews.json data/sam3 out-rerun
python -I src/export_splits.py data data/sd35-numeracy-v3-share/sd35-v3-reviews.json out-rerun
```

`src/sweep_timesteps.py` runs the supplied center-peak implementation across stored checkpoints. It uses fixed `data/` and `out/` paths and skips existing outputs, so use a separate working copy when rerunning that helper. Figure scripts retain usage instructions in their docstrings.

## 6. Zero-shot Molmo2 counting

The paper supplies Molmo2-4B with an early PCA heatmap and the object class, asks for the visible instance count, and compares the prediction with the manual final-image count. Use `Hallucination Detection/v3-vlm-timecourse/run_stage.py`, `timecourse_common.py`, scorers, and launchers for the supplied implementation of this procedure. The preserved executable prompt and parsing behavior are in `timecourse_common.py`.

Create the separate Molmo environment on Delta:

```bash
module load pytorch-conda/2.8
python -m venv --system-site-packages .venv-vlm
.venv-vlm/bin/python -m pip install 'transformers==4.57.1' accelerate einops decord2 molmo_utils
```

Copy the time-course component to a working directory. Set `VLM_PYTHON` to the absolute `.venv-vlm/bin/python` path and `V3_DATA_ROOT` to the restored v3 directory containing `cell-XX/*.safetensors`. From that component:

```bash
"$VLM_PYTHON" run_stage.py --stage 20 --fold 0 --validate-only
sbatch --account=YOUR_DELTA_ACCOUNT --export=ALL,VLM_FOLD=0 run_timecourse_array.sbatch
sbatch --account=YOUR_DELTA_ACCOUNT run_remaining_folds.sbatch
# After successful inference-job completion:
for fold in 0 1 2 3 4; do
  "$VLM_PYTHON" score_timecourse.py --run-dir "runs/molmo2-timecourse-fold-$fold" --fold "$fold"
done
"$VLM_PYTHON" merge_all_folds.py --runs-root runs --output-dir runs/molmo2-timecourse-all-folds
"$VLM_PYTHON" plot_timecourse.py --run-dir runs/molmo2-timecourse-all-folds
```

Molmo uses frozen pretrained inference. Shared fold assignments select evaluation images; they do not train the VLM. Keep the paper's experimental description authoritative when using historical supporting scripts or artifacts. This guide does not infer missing teammate procedures from workspace outputs.
