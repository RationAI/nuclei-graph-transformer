# Nuclei Graph Transformer

Code of the master's thesis *Nuclei-based Point Cloud Transformers for Carcinoma Classification in Histopathology*.

A whole-slide image is represented by its segmented cell nuclei instead of pixels. Each nucleus is a point with a position and a descriptor, and a transformer classifies the nuclei (and, optionally, whole slides or tiles) as carcinoma or benign. The learned representation is then explained by concepts found with sparse autoencoders.

**Contents:** [Overview](#overview) · [Datasets](#datasets) · [Setup](#setup) · [How to run](#how-to-run) · [Exploration](#exploration) · [Preprocessing](#preprocessing) · [Model and training](#model-and-training) · [Postprocessing](#postprocessing) · [Concept-based explanations](#concept-based-explanations) · [Visualization](#visualization) · [Configuration](#configuration) · [Scripts](#scripts) · [Tests](#tests)

## Overview

```text
exploration ──> preprocessing ──> nuclei_graph ──> postprocessing
 slide tables    nuclei, labels,    training and     metrics, statistical tests,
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
| [`scripts/`](scripts) | Kubernetes jobs |
| [`tests/`](tests) | Unit tests |

## Datasets

| Dataset | Organ | Config | Role |
|---|---|---|---|
| PANDA, Radboud subset (public) | prostate | `panda` | main dataset; comparison of model variants and concept analysis |
| MMCI (in-house) | prostate | `prostate_cancer_mmci_tl` | comparison with pixel-based models trained on the same data |
| iCAIRD (public) | cervix | `icaird_cervix` | the approach on a second organ |
| HunCRC (public) | colorectum | `huncrc` | prepared only (slide table); no models are trained on it |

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
uv run -m preprocessing.nuclei.standardization +data=sources/panda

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

One script per dataset lists the slides, checks that they are readable and collects their metadata (labels, annotations, resolution) in a table used by the later steps. `nuclei_counts.py` counts the nuclei per dataset and split, and `nuclei_crop_radius.py` measures how far a training crop reaches around a nucleus.

Output formats: [`exploration/README.md`](exploration/README.md).

## Preprocessing

| Purpose | Modules |
|---|---|
| Slide conversion and quality control | `slides/isyntax2tif.py`, `slides/quality_control.py`, `slides/blur_exclusion_icaird_cervix.py`, `slides/tissue_masks_icaird_cervix.py` |
| Nuclei | `nuclei/segmentation.py` (segmentation), `nuclei/icaird_cervix_cellpose/` (clean-up of the iCAIRD segmentation), `nuclei/standardization.py` (conversion of existing segmentations), `nuclei/patches.py` (image patches of nuclei) |
| Masks | `masks/annotation_masks/` (pathologists' annotations), `masks/merge_cam_masks.py` (class activation maps), `masks/roi_sampling_icaird_cervix.py` (regions for re-annotation) |
| Nucleus labels | `labels/unipolar_heatmap.py` (from any mask), `labels/cam.py`, `labels/ignore_mmci.py`, `labels/reannotation_icaird_cervix.py` |
| Splits and slide tables | `metadata/data_split.py`, `metadata/mapping/` (links each slide to its nuclei; the input of training) |

The order of the steps for each dataset and the output formats: [`preprocessing/README.md`](preprocessing/README.md).

## Model and training

The package [`nuclei_graph/`](nuclei_graph) is started with `uv run -m nuclei_graph`.

| Part | Contents |
|---|---|
| `data/` | Datasets and data modules for crops and whole slides, and the tiles of the tile-level evaluation; shape descriptors, augmentations, samplers, nucleus supervision and the attention mask |
| `modeling/` | The transformer and its layers |
| `meta_archs/` | Training logic: `nuclei.py` for nucleus-level models, `crop.py` for slide-level models, both on `base.py` |
| `callbacks/` | Saving of predictions, masks, curves and activations ([README](nuclei_graph/callbacks/README.md)) |
| `xai/` | Building blocks of the concept analysis: autoencoders, metrics, sampling |

The main options of a model:

| Option | Values |
|---|---|
| Nucleus descriptor (`embedding_mode`) | `efd` – shape (elliptic Fourier descriptors); `bbox` – texture (image patch); `blank` – position only |
| Context (`context`) | `none` – each nucleus alone; `knn` – its `k` nearest nuclei; `dense` – all nuclei of the crop |
| Positions (`use_rope`, `attention_variant`) | rotary encoding on or off; `standard`, `vrope` (values rotated as well) or `rel_value` |
| Training labels (`data/supervision`) | `annotation`, `annotation_sparse` (non-exhaustive annotations), `cam`, `agreement` (annotation and CAM agree), `prediction` (another model) |

Experiments are grouped by level: `nuclei_level` and `graph_level` (whole slides). Tile-level results come from pooling the nucleus predictions (`postprocessing/tile`).

## Postprocessing

Evaluates predictions stored by the prediction runs. Most modules do not run the model; the few that re-run inference do so in the code version of the original run (`workers/`).

| Folder | Contents |
|---|---|
| `crop/`, `tile/` | General metrics of nuclei and slides; pooling of nuclei into tiles, with thresholds, metrics, heatmaps and the comparison with pixel-based models |
| `test_results/` | Nucleus-level results on the test sets: one script per dataset (`radboud.py`, `mmci.py`, `icaird.py`) and `case_balanced.py`, where every slide or patient of all three counts equally. `results.py` collects the metrics of many runs into CSVs |
| `comparisons/` | Shape, texture, position and context: bootstrap comparisons of the model variants and the nuclei on which they disagree |
| `error_analysis/` | Errors per slide, patient and iCAIRD zone, and how well the attention of the slide-level model localizes carcinoma |
| `foci/` | Small carcinoma foci: their geometry and size, and the receptive field around them |
| `transplants/` | Context transplants around small foci |
| `foci_training/` | Training interventions for small foci |
| `concepts/` | Concepts and predictions: Gleason patterns, context, linear probes and the logit gap of small foci |
| `checks/` | Checks of single thesis numbers (MMCI slides missed by the slide-label model, MMCI slide AUROC by carcinoma share, small foci without a threshold) |
| `workers/` | Scripts that the analyses start to run a model with the code of an earlier commit |
| `log_artifact.py` | Logs a local file to MLflow |
| `stats.py`, `predictions.py`, `privacy.py`, `run_at_commit.py`, `common.py` | Shared by the analyses: metrics, bootstrap intervals and thresholds; loading of stored predictions and labels; the check that no slide or patient id is logged; running a worker with the code of an earlier commit; code version and checksums |

The config of each analysis in [`configs/postprocessing/`](configs/postprocessing) lists the runs it evaluates, and the docstring of each module describes its method and outputs.

## Concept-based explanations

Explains a trained nucleus-level model by decomposing its last representation into a small set of concepts.

| Folder | Purpose |
|---|---|
| `sae/` | Activations, the autoencoders and their faithfulness |
| `review/` | Material for interpreting the concepts, the blinded pathologist review and concept masks |
| `morphometry/` | Shape, staining and tissue context of the nuclei of each concept |
| `prediction/` | Role of the concepts in the prediction, and input perturbations |
| `topk/` | Larger TopK autoencoders |
| `seeds/` | Concepts in other training seeds of the model |

The steps in order, with commands and outputs: [`xai/README.md`](xai/README.md).

## Visualization

Creates pyramidal TIFF masks that can be opened over the slide in a viewer.

- `polygons2raster.py` – nuclei outlines, labels or predictions
- `prediction_mask.py` – predictions of one model
- `prediction_diff_mask.py`, `prediction_diff_stats.py` – disagreement between two models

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

Files named `run_*.py` submit a pipeline step as a job to the RationAI Kubernetes cluster; `...` marks values to fill in. They follow the folder structure of the modules they run.

## Tests

```bash
uv run --group tests python -m pytest tests
```

## License

[MIT](LICENSE)
