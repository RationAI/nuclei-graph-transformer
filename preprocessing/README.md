## Preprocessing Workflow

| Folder | Contents |
|---|---|
| `slides/` | Conversion, quality control and tissue masks of the slides |
| `nuclei/` | Segmentation of the nuclei, its clean-up or conversion, and their image patches |
| `masks/` | Masks of the annotations and class activation maps, and regions for re-annotation |
| `labels/` | Nucleus labels |
| `metadata/` | Data split and slide tables |

The steps of each dataset, in order. The configs (`configs/preprocessing/`) and job scripts (`scripts/preprocessing/`) have the same folders.

<a id="mmci-workflow"></a>
### MMCI Tile Level Annotations Data

1. **Nuclei Segmentation** (`nuclei/segmentation.py`, [output structure](#nuclei-segmentation-output))  
   Segments nuclei in whole-slide images and stores the outputs as partitioned Parquet tables.

2. **Annotation Masks** (`masks/annotation_masks/prostate_cancer_mmci_tl.py`, [output structure](#annotation-masks-output))  
   Generates binary masks of the annotated carcinoma regions, and of *Another pathology* regions, from the XML annotation files of expert pathologists.

3. **CAM Masks Preparation** (`masks/merge_cam_masks.py`, [output structure](#cam-masks-output))  
   Aggregates generated CAM masks from multiple MLflow runs into a single location for convenience.

4. **Map Slides to Nuclei** (`metadata/mapping/prostate_cancer_mmci_tl.py`, [output structure](#metadata-mapping-mmci-output))  
   Creates a mapping of slides' metadata necessary for downstream modeling.

5. **Unipolar Heatmap-based Nuclei Labeling** (`labels/unipolar_heatmap.py`, [output structure](#unipolar-labels-output))  
   Assigns labels to segmented nuclei by checking polygon overlap with the provided (thresholded) unipolar heatmap.

6. **CAM-based Nuclei Labeling** (`labels/cam.py`, [output structure](#cam-labels-output))  
   Computes CAM pseudo labels by thresholding positive/negative regions and storing the average CAM intensity for each nucleus.

7. **Ignored Nuclei** (`labels/ignore_mmci.py`)  
   Marks the nuclei of *Another pathology* and *Exclude* regions, which are left out of the supervision and the metrics.

<a id="panda-workflow"></a>
### PANDA Challenge Dataset (Radboud)

1. **Nuclei Data Standardization** (`nuclei/standardization.py`, [output structure](#nuclei-standardization-output))  
   Standardizes nuclei segmentation files provided by a different project to match the expected structure.

2. **Train-Test Split** (`metadata/data_split.py`, [output structure](#data-split-output))  
   Performs train-test split stratified by Gleason scores.

3. **Map Slides to Nuclei** (`metadata/mapping/panda.py`, [output structure](#metadata-mapping-panda-output))  
   Creates a mapping of slides' metadata necessary for downstream modeling.

4. **Unipolar Heatmap-based Nuclei Labeling** (`labels/unipolar_heatmap.py`, [output structure](#unipolar-labels-output))  
   Labels the nuclei with the carcinoma (Gleason 3-5) masks.

5. **Nuclei Patches** (`nuclei/patches.py`)  
   Extracts an image patch of each nucleus, used by the texture descriptor (`embedding_mode: bbox`).

<a id="icaird-cervix-workflow"></a>
### iCAIRD Cervix

1. **iSyntax to TIFF Conversion** (`slides/isyntax2tif.py`)  
   Converts iSyntax slides to pyramidal OpenSlide-compatible TIFF.

2. **Quality Control** (`slides/quality_control.py`)  
   Computes masks and statistics of artifacts such as blur and folds. Blurred slides are then selected for exclusion by `slides/blur_exclusion_icaird_cervix.py`, after step 4, since its rule also uses the nuclei.

3. **Tissue Masks** (`slides/tissue_masks_icaird_cervix.py`)  
   Generates tissue masks with a fixed saturation threshold suited to the lightly stained slides.

4. **Nuclei Segmentation** (`nuclei/segmentation.py`, [output structure](#nuclei-segmentation-output))  
   Segments nuclei. The Cellpose output (`cervix_cellpose_original`) is then cleaned of red blood cells by `nuclei/icaird_cervix_cellpose/` (the modules and their order are listed in `configs/preprocessing/nuclei/icaird_cervix_cellpose.yaml`).

5. **Annotation Masks** (`masks/annotation_masks/icaird_cervix_carcinoma.py`, `masks/annotation_masks/icaird_cervix_per_class.py`, [output structure](#icaird-annotation-masks-output))  
   Generates binary masks from the QuPath GeoJSON annotations: one carcinoma mask (high grade and malignant merged), and one mask per annotation class.

6. **Unipolar Heatmap-based Nuclei Labeling** (`labels/unipolar_heatmap.py`, [output structure](#unipolar-labels-output))  
   Labels the training and validation nuclei with the carcinoma masks.

7. **Regions for Re-annotation** (`masks/roi_sampling_icaird_cervix.py`)  
   Draws random regions inside the positive annotations, in which a pathologist re-annotates the positive test slides precisely.

8. **Re-annotation Labels** (`labels/reannotation_icaird_cervix.py`)  
   Labels the test nuclei that lie inside the regions drawn by the pathologist.

9. **Map Slides to Nuclei** (`metadata/mapping/icaird_cervix.py`, [output structure](#metadata-mapping-icaird-output))  
   Creates one slide table per split and leaves out the excluded slides. `metadata/mapping/check_icaird_cervix.py` checks the tables against the labels and slides.

## Output Structure Overview

<a id="nuclei-segmentation-output"></a>
### Nuclei Segmentation: `nuclei/segmentation.py`

**Location**: Disk

**Output layout**:
```text
<DATASET_NAME>/
   <BATCH_NAME>/
      slide_id=<SLIDE_NAME>/
         *.parquet (segmented nuclei)
```
`<BATCH_NAME>` is the `batch_name` config value, or by default the folder holding the metadata CSV (a CSV at the root of a run's artifacts has to set `batch_name`).
**Parquet row schema (one row = one nucleus)**:
- `id` (`str`): Unique nucleus hash ID.
- `polygon` (`np.ndarray[float]`): Flattened polygon coordinates (64 points × 2 coordinates).
- `centroid` (`np.ndarray[float]`): Nucleus centroid `(x, y)`. 
<p align="right"><a href="#mmci-workflow">↑ back</a></p>

---

<a id="annotation-masks-output"></a>
### Annotation Masks: `masks/annotation_masks/prostate_cancer_mmci_tl.py`

**Location**: MLflow artifacts

**Output layout**:
```text
annotation_masks/
  <SLIDE_NAME>.tiff (single-channel binary mask for carcinoma regions)
another_pathology_masks/
  <SLIDE_NAME>.tiff (the same for *Another pathology* regions; only slides that have them)
missing_annotations.csv (slide paths of positive slides without annotation files)
```
<p align="right"><a href="#mmci-workflow">↑ back</a></p>

---

<a id="cam-masks-output"></a>
### CAM Masks Preparation: `masks/merge_cam_masks.py`

**Location**: MLflow artifacts

**Output layout**:
```text
cam_masks/
  <SLIDE_NAME>.tiff (bipolar heatmap of CAM intensities in [0, 255])
missing_cam_masks.csv (all slides without a CAM mask, with `is_carcinoma` and `has_annotation`)
```
<p align="right"><a href="#mmci-workflow">↑ back</a></p>

---

<a id="icaird-annotation-masks-output"></a>
### Annotation Masks: `masks/annotation_masks/icaird_cervix_carcinoma.py`, `masks/annotation_masks/icaird_cervix_per_class.py`

**Location**: MLflow artifacts

**Output layout**:
```text
carcinoma/           (high grade and malignant merged; `icaird_cervix_carcinoma.py`)
low_grade/           (CIN1, HPV)
high_grade/          (CIN2, CIN3)
malignant/           (squamous carcinoma, adenocarcinoma, ...)
normal_inflammation/ (normal regions annotated within abnormal slides)
  <SLIDE_NAME>.tiff (binary mask: 255 = annotated region, 0 = background)
```

Slides without an annotation file are skipped.
<p align="right"><a href="#icaird-cervix-workflow">↑ back</a></p>

---

<a id="metadata-mapping-mmci-output"></a>
### Metadata Mapping: `metadata/mapping/prostate_cancer_mmci_tl.py`

**Location**: MLflow artifacts

**Output layout**:
```text
<DATASET_NAME>/
  slides_mapping.parquet
```

**Parquet row schema (one row = one slide)**:
- `slide_id` (`str`)
- `patient_id` (`str`): 4-digit unique patient identifier.
- `slide_path` (`str`)
- `slide_nuclei_path` (`str`): Path to partitioned nuclei parquet slide folder.
- `nuclei_count` (`int`)
- `is_carcinoma` (`bool`)
- `mpp_x` (`float`)
- `mpp_y` (`float`)
<p align="right"><a href="#mmci-workflow">↑ back</a></p>

---

<a id="unipolar-labels-output"></a>
### Unipolar Heatmap-based Nuclei Labels: `labels/unipolar_heatmap.py`

**Location**: Disk

**Output layout**:
```text
<OUTPUT_PATH>/
  <SLIDE_NAME>.parquet
```

**Parquet row schema (one row = one nucleus)**:
- `slide_id` (`str`)
- `id` (`str`): Nucleus identifier.
- `<LABEL_COLUMN>` (`int`): Binary label produced from overlap with thresholded mask.
<p align="right"><a href="#mmci-workflow">↑ back</a></p>

---

<a id="cam-labels-output"></a>
### CAM-based Nuclei Labels: `labels/cam.py`

**Location**: Disk

**Output layout**:
```text
<OUTPUT_PATH>/
  <SLIDE_NAME>.parquet 
```

**Parquet row schema (one row = one nucleus)**:
- `slide_id` (`str`)
- `id` (`str`)
- `cam_label` (`int`):
  - `1` = positive CAM region overlap above positive threshold,
  - `0` = negative CAM region overlap below negative threshold,
  - `-1` = uncertain.
- `cam_score` (`float`): Mean CAM intensity sampled over nucleus polygon vertices and centroid.

<p align="right"><a href="#mmci-workflow">↑ back</a></p>

---

<a id="nuclei-standardization-output"></a>
### Nuclei Standardization: `nuclei/standardization.py`

**Location**: Disk

**Output layout**:
```text
<DATASET_NAME>/
   slide_id=<SLIDE_NAME>/ (renamed folder, matches the original slide name)
      nuclei.parquet (segmented nuclei)
```

**Parquet row schema (one row = one nucleus)**:
- `id` (`str`): Newly generated unique nucleus hash ID.
- `polygon` (`np.ndarray[float]`): Flattened polygon coordinates, converted from the radial distances of the input.
- `centroid` (`np.ndarray[float]`): Mean of the polygon vertices `(x, y)`.
<p align="right"><a href="#panda-workflow">↑ back</a></p>

---

<a id="data-split-output"></a>
### Train-Test Split: `metadata/data_split.py`

**Location**: MLflow artifacts

**Output layout**:
```text
<mlflow_artifact_path>/   (default: "<DATASET_NAME>_split"; "radboud_split" in the Radboud experiment)
  split.csv
  summary.csv (table with aggregate statistics)
  total_counts.csv (table with slide counts for each set)
```

**CSV row schema of `split.csv`**:
- `slide_id` (`str`)
- `set` (`str`): "train" or "test"
<p align="right"><a href="#panda-workflow">↑ back</a></p>

---

<a id="metadata-mapping-panda-output"></a>
### Metadata Mapping: `metadata/mapping/panda.py`

**Location**: MLflow artifacts

**Output layout**:
```text
panda/
  slides_mapping_test.parquet
  slides_mapping_train.parquet
```

**Parquet row schema (one row = one slide)**:
- `slide_id` (`str`)
- `gleason_score` (`str`)
- `slide_path` (`str`)
- `slide_nuclei_path` (`str`): Path to partitioned nuclei parquet slide folder.
- `nuclei_count` (`int`)
- `is_carcinoma` (`bool`): True if ISUP grade is > 0.
- `mpp_x` (`float`)
- `mpp_y` (`float`)
<p align="right"><a href="#panda-workflow">↑ back</a></p>

---

<a id="metadata-mapping-icaird-output"></a>
### Metadata Mapping: `metadata/mapping/icaird_cervix.py`

**Location**: MLflow artifacts

**Output layout**:
```text
icaird_cervix/
  slides_mapping_train.parquet
  slides_mapping_valid.parquet
  slides_mapping_test.parquet
  excluded_slides.csv (slides left out, with the reason)
```

**Parquet row schema (one row = one slide)**:
- `slide_id` (`str`)
- `slide_path` (`str`)
- `slide_nuclei_path` (`str`): Path to partitioned nuclei parquet slide folder.
- `nuclei_count` (`int`)
- `is_carcinoma` (`bool`): True for high grade and malignant slides.
- `category`, `subcategory` (`str`): diagnosis given by the dataset.
- `mpp_x` (`float`)
- `mpp_y` (`float`)
<p align="right"><a href="#icaird-cervix-workflow">↑ back</a></p>
