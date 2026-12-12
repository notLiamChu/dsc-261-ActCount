# ActCount

Consolidated code and experimental procedures for **ActCount: Reliable Early Diffusion Model Numeracy Error Detection**, the DSC 261 final report by Andrew Pearce, Benjamin Crawford, and Liam Chu.

Experimental descriptions follow the [final report](docs/DSC_261_Final_Report.pdf). The workspace includes intermediate experiments and historical artifacts, while some reported experiments were run separately by teammates. The paper is the authority for the research narrative.

ActCount examines early Stable Diffusion 3.5 Medium Block-20 activations to predict whether the final image will contain the requested number of objects. The report studies human counting of PCA heatmaps, zero-shot Molmo2 counting, and a small center-peak CNN supervised with SAM 3 centers from final images.

## Experimental workflow

1. Generate the numeracy dataset and save final images, intermediate activations, and latents.
2. Annotate final-image counts and create PCA heatmaps for blinded counting.
3. Run frozen Molmo2 on the early heatmaps.
4. Use SAM 3 on final images to construct object-center supervision.
5. Train and evaluate the center-peak CNN using the report's stratified five-fold protocol.

See [PROCEDURES.md](docs/PROCEDURES.md) for source entry points, environment setup, and commands. [SOURCES.md](docs/SOURCES.md) describes the assembly and external data requirements. Documentation focuses on experimental procedures.

## Layout

| Directory | Purpose |
| --- | --- |
| `Data Generation/smoke-v3/` | Manifest generation, SD3.5 feature capture, verification, PCA visualization, and Delta launchers |
| `cnn_sam_repro/` | Extracted CNN/SAM implementation and supplied metadata, SAM outputs, splits, and artifacts |
| `Hallucination Detection/v3-vlm-timecourse/` | Molmo2 time-course inference, shared sample selection, scoring, and plotting |
| `Hallucination Detection/v3-heatmap-annotations/` | Blinded heatmap viewer, PCA basis, annotation tools, and exports |
| `Hallucination Detection/v3-density-count/` | Shared baseline selection and supporting density/counting scripts |
| Other `Hallucination Detection/v3-*` folders | Additional supplied v3 experiment code |
| `Shares/v3-annotation/` | Final-image annotation viewer, completed labels, and packaging tools |
| `Archive/` | Annotation history and the original dataset packaging launcher |
| `provenance/` | Source paths, hashes, packaging checks, and archive inventory |

All imported executable code is unchanged. New files provide repository organization, procedural documentation, and provenance. Supplied artifacts are retained in their original form. Large raw v3 archives, extracted feature arrays, pretrained weights, and final-image PNGs are external to Git.

No license was supplied with the inputs; this consolidation does not assign one. Third-party models retain their respective access requirements and terms.
