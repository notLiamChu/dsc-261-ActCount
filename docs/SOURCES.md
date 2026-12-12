# Sources and assembly

This repository combines existing code from the supplied ZIP and `Diffusion Steering` workspace. The final report defines the experimental narrative. New documentation describes procedures without deriving research conclusions from historical workspace outputs.

| Source | Destination |
| --- | --- |
| `cnn_sam_repro.zip` | `cnn_sam_repro/` |
| `sd35-numeracy-data-generation/` | `Data Generation/smoke-v3/` |
| `Hallucination Detection/v3-*` | Corresponding original relative directories |
| `Shares/v3-annotation/` | Viewer code, labels, manifest, CSVs, and packaging scripts at the same paths |
| `Archive/annotation-history/` | Retained annotation exports and manifests |
| `Archive/share-legacy/v3-transfer/package_v3_data.sbatch` | Same relative path |
| `sd35-block20-20pct-all-annotations.json` | Repository root |
| `DSC_261_Final_Report (1).pdf` | Unchanged copy at `docs/DSC_261_Final_Report.pdf` |

The executable files in the workspace's `Data Generation/smoke-v3/` match the canonical generation copy and were consolidated into one component. All imported executable code remains byte for byte unchanged. New files provide documentation, repository configuration, and provenance.

`provenance/source-manifest.csv` records every imported file's source, byte count, and SHA-256. `provenance/input-archives.json` records archive hashes. Superseded component prose is listed in `provenance/excluded-prose.json`; the central procedural guide replaces it so older narratives do not become repository documentation.

Supplied output files and figures are retained as original artifacts, including intermediate work. Some paper experiments were performed separately by teammates. Their complete code and execution records cannot be reconstructed from the supplied workspace.

## Data and exclusions

Original v3 class archives and extracted feature arrays were not supplied. Restore them or use the existing generation, packaging, and extraction scripts. The original final-image PNG tree remains elsewhere in the workspace and is excluded from Git; restore it to `Shares/v3-annotation/images/` for that viewer.

Downloaded weights, environments, caches, duplicate distributions, and redundant transfer archives are excluded. Small frozen PCA bases, annotations, rendered heatmaps, SAM outputs, and supplied artifacts are retained. Update archives contain code already present as loose scripts; small Molmo ZIPs duplicate retained CSVs. Their hashes remain in the archive inventory.

Smoke-v2 code/data and superseded generic model scaffolding are outside the paper's v3 procedure and are not included. Original inputs elsewhere in the workspace remain untouched.

## Repository practices

The consolidation preserves Git history and records the previous `main` on a backup branch. `.gitattributes` prevents automatic text normalization so imported hashes remain valid. Slurm scripts retain LF line endings. `.gitignore` excludes future compute output; supplied historical run records are explicitly tracked.

Packaging checks cover source hashes, Python/JSON parsing, launcher syntax, manifest generation, and source entry-point validation. They do not assert experimental results or rerun GPU experiments. The record is `provenance/packaging-checks.json`.

No license was supplied with the inputs. No new license or replacement dependency pins were added.
