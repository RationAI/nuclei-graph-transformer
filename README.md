# Nuclei Graph Transformer

Code of the master's thesis *Nuclei-based Point Cloud Transformers for Carcinoma Classification in Histopathology*.

A whole-slide image is represented by its segmented cell nuclei instead of pixels. Each nucleus is a point with a position and a descriptor, and a transformer classifies the nuclei (and, optionally, whole slides or tiles) as carcinoma or benign. The learned representation is then explained by concepts found with sparse autoencoders.

**Contents:** [Overview](#overview) · [Datasets](#datasets) · [Setup](#setup) · [How to run](#how-to-run) · [Exploration](#exploration) · [Preprocessing](#preprocessing) · [Model and training](#model-and-training) · [Postprocessing](#postprocessing) · [Concept-based explanations](#concept-based-explanations) · [Visualization](#visualization) · [Configuration](#configuration) · [Scripts](#scripts) · [Tests](#tests)

## Overview

```text
exploration ──> preprocessing ──> nuclei_graph ──> postprocessing
 slide tables    nuclei, labels,    training and     metrics, thesis tables,
                 masks, splits      inference        error analyses
                                        │
                                        ├────────> xai            concepts of the trained model
                                        └────────> visualization  masks for the slide viewer
```

| Folder | Contents |
|---|---|
| [`exploration/`](exploration) | Slide tables and statistics of each dataset |
| [`preprocessing/`](preprocessing) | From slides and annotations to nuclei, nucleus labels and data splits |
| [`nuclei_graph/`](nuclei_graph) | The Python package: data loading, model, training and inference |
| [`postprocessing/`](postprocessing) | Evaluation of stored predictions: metrics, statistical tests, error analyses |
| [`xai/`](xai) | Concept-based explanations with sparse autoencoders |
| [`visualization/`](visualization) | Rasterization of nuclei and predictions into slide-level masks |
| [`configs/`](configs) | Hydra configuration of everything above |
| [`scripts/`](scripts) | Kubernetes jobs and helper scripts |
| [`tests/`](tests) | Unit tests |

## Datasets

| Dataset | Organ | Config | Role |
|---|---|---|---|
| PANDA, Radboud subset (public) | prostate | `panda` | main dataset; comparison of model variants and concept analysis |
| MMCI (in-house) | prostate | `prostate_cancer_mmci_tl` | comparison with pixel-based models trained on the same data |
| iCAIRD (public) | cervix | `icaird_cervix` | the approach on a second organ |

Models are trained and evaluated on each dataset separately. The files in [`configs/data/sources/`](configs/data/sources) list the inputs and intermediate outputs of each dataset, with a comment naming the script that produced them.

## Setup

Requires Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). Some dependencies are installed from RationAI Git repositories.

```bash
uv sync
```

- **Tracking.** Runs, artifacts and most intermediate tables are stored in MLflow. Set `MLFLOW_TRACKING_URI` and, if the server needs it, `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`.
- **Paths.** The data and project folders are set in [`configs/base.yaml`](configs/base.yaml) (`data_path`, `project_path`). The defaults are the mounts of the RationAI cluster.
- **Hardware.** Training and inference need a GPU; a few other steps (nuclei segmentation, autoencoder training and evaluation) use one as well.

## How to run

Every step is a Python module configured by [Hydra](https://hydra.cc); values are changed on the command line. Most modules load their own config, some also need the dataset (`+data=sources/<dataset>`) or an experiment (`+experiment=<path>`).

```bash
# a preprocessing step
uv run -m preprocessing.nuclei_standardization +data=sources/panda

# training
uv run -m nuclei_graph experiment/modeling/training=nuclei_level/radboud

# prediction with a trained model (likewise `validation` and `testing`)
uv run -m nuclei_graph '~experiment/modeling/training' \
    '+experiment/modeling/prediction=nuclei_level/radboud' \
    'checkpoint="mlflow-artifacts:/<experiment>/<run>/artifacts/checkpoints/<name>/checkpoint.ckpt"'

# evaluation of the stored predictions
uv run -m postprocessing.crop.metrics +experiment=postprocessing/crop/metrics/radboud \
    'predictions_uri=mlflow-artifacts:/<experiment>/<run>/artifacts/predictions'
```

Values that have to be supplied, such as the checkpoint, are marked `???` in the configs. The model settings of an evaluation config (`k`, `context`, `embedding_mode`, `attention_variant`, ...) must match those of the training run.

## Exploration

One script per dataset lists the slides, checks that they are readable and collects their metadata (labels, annotations, resolution) in a table used by the later steps. `nuclei_counts.py` counts the nuclei per dataset and split.

Output formats: [`exploration/README.md`](exploration/README.md).

## Preprocessing

| Purpose | Modules |
|---|---|
| Slide conversion and quality control | `isyntax2tif.py`, `qc_analysis.py`, `tissue_masks/` |
| Nuclei | `nuclei_segmentation.py` (segmentation), `nuclei_standardization.py` (conversion of existing segmentations), `nuclei_patches.py` (image patches of nuclei) |
| Masks | `annotation_masks/` (pathologists' annotations), `merge_cam_masks.py` (class activation maps) |
| Nucleus labels | `unipolar_heatmap_labels.py` (from any mask), `cam_labels.py`, `ignore_labels_mmci.py`, `reannotation_labels_icaird_cervix.py` |
| Re-annotation | `roi_sampling/` (regions for the pathologist) |
| Splits and slide tables | `data_split.py`, `metadata_mapping/` (links each slide to its nuclei; the input of training) |

The order of the steps for each dataset and the output formats: [`preprocessing/README.md`](preprocessing/README.md).

## Model and training

The package [`nuclei_graph/`](nuclei_graph) is started with `uv run -m nuclei_graph`.

| Part | Contents |
|---|---|
| `data/` | Datasets and data modules for crops, whole slides and tiles; shape descriptors, augmentations, samplers, nucleus supervision and the attention mask |
| `modeling/` | The transformer and its layers |
| `meta_archs/` | Training logic: `nuclei.py` for nucleus-level models, `crop.py` for slide- and tile-level models |
| `callbacks/` | Saving of predictions, masks, curves, activations and feature importances ([README](nuclei_graph/callbacks/README.md)) |
| `xai/` | Building blocks of the concept analysis: autoencoders, metrics, sampling |

The main options of a model:

| Option | Values |
|---|---|
| Nucleus descriptor (`embedding_mode`) | `efd` – shape (elliptic Fourier descriptors); `bbox` – texture (image patch); `blank` – position only |
| Context (`context`) | `none` – each nucleus alone; `knn` – its `k` nearest nuclei; `dense` – all nuclei of the crop |
| Positions (`use_rope`, `attention_variant`) | rotary encoding on or off; `standard`, `vrope` (values rotated as well) or `rel_value` |
| Training labels (`data/supervision`) | `annotation`, `annotation_sparse` (non-exhaustive annotations), `cam`, `agreement` (annotation and CAM agree), `prediction` (another model), `slide_label` |

Experiments are grouped by level: `nuclei_level`, `graph_level` (whole slides) and `tile_level`. The folder `nuclei_level/small_foci` holds the training variants aimed at small carcinoma foci.

## Postprocessing

Evaluates predictions stored by the prediction runs. Most modules do not run the model; the few that re-run inference do so in the code version of the original run (`*_at_commit.py`).

| Purpose | Modules |
|---|---|
| General metrics | `crop/` (nuclei and slides), `tile/` (pooling of nuclei into tiles, thresholds, metrics, heatmaps) |
| Main results | `nucleus_results.py` (Radboud), `nucleus_results_mmci.py`, `icaird_test_results.py`, `case_balanced.py` |
| Comparison with pixel-based models | `tile/bootstrap_pixel_vs_nuclei.py`, `tile/per_patient_breakdown.py`, `tile/case_balanced_tile.py` |
| Shape, texture, position and context | `bootstrap_sources.py`, `results_sources.py`, `results_sources_epithelium.py`, `results_context.py`, `disagreement_groups.py` |
| Error analyses | `slide_error_analysis_*.py`, `patient_*_mmci.py`, `icaird_zone_inspection.py` |
| Small carcinoma foci | `focus_*_radboud.py`, `small_foci_*.py`, `receptive_field_*.py`, `homophily_*.py`, `appendix_e_additions.py` |
| Concepts and predictions | `gleason_concepts.py`, `logit_gap_*.py`, `share_discrepancy.py` |

The config of each analysis in [`configs/postprocessing/`](configs/postprocessing) lists the runs it evaluates, and the docstring of each module describes its method and outputs.

## Concept-based explanations

Explains a trained nucleus-level model by decomposing its last representation into a small set of concepts.

| Purpose | Modules |
|---|---|
| Activations | `prepare_nuclei.py`, `check_activations.py` |
| Autoencoders and their faithfulness | `train_sae.py`, `evaluate_sae.py`, `refit_magnitudes.py`, `faithfulness_flips.py` |
| Interpretation and pathologist review | `concept_material.py`, `session_material.py`, `concept_masks.py`, `concept_display_layers.py` |
| Meaning of the concepts | `morphometry_*.py`, `concept_morphometry.py`, `concept_perturbation.py`, `epithelium_separation.py` |
| Role of the concepts in the prediction | `concept_subsets.py`, `concept_bottleneck.py`, `bottleneck_removal.py` |
| Other model seeds and larger autoencoders | `cross_model_*.py`, `*_topk_*.py` |

The steps in order, with commands and outputs: [`xai/README.md`](xai/README.md).

## Visualization

Creates pyramidal TIFF masks that can be opened over the slide in a viewer.

- `polygons2raster.py` – nuclei outlines, labels or predictions
- `prediction_mask.py` – predictions of one model
- `prediction_diff_mask.py`, `prediction_diff_stats.py` – disagreement between two models
- `small_foci_figures.py` – plots used by `postprocessing/small_foci_radboud.py`

## Configuration

The files directly in [`configs/`](configs) are the entry points, one per part of the pipeline (`ml.yaml` for `nuclei_graph`). They share `base.yaml`, which sets paths, MLflow servers and run metadata.

| Folder | Contents |
|---|---|
| `data/` | Dataset sources, dataset classes, samplers, augmentations, supervision |
| `model/` | Network and training logic |
| `callbacks/` | Optional outputs of a run |
| `experiment/` | Complete settings of individual runs, by pipeline part, level and dataset |
| `exploration/`, `preprocessing/`, `postprocessing/`, `visualization/`, `xai/` | Settings of the individual modules |
| `logger/`, `hydra/` | Logging |

## Scripts

Files named `run_*.py` submit a pipeline step as a job to the RationAI Kubernetes cluster; `...` marks values to fill in. They follow the folder structure of the modules they run. The remaining scripts are helpers:

- `scripts/preprocessing/nuclei_segmentation/` – cleaning and review of the iCAIRD nuclei segmentation
- `scripts/preprocessing/quality_control/` – exclusion of blurred iCAIRD slides
- `scripts/reporting/` – inputs of some postprocessing analyses
- `scripts/xai/cross_model_seeds.sh` – the concept analysis repeated for other model seeds

## Tests

```bash
uv run --group tests python -m pytest tests
```

## License

[MIT](LICENSE)
