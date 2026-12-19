# Data Exploration

## Output Structure Overview

### MMCI Tile-Level Annotations Data

**Location**: MLflow artifacts

**Output layout**:
```text
<DATASET_NAME>/
  slides_metadata.csv
  summary.csv (aggregate statistics)
```

**CSV metadata row schema (one row = one slide)**:
- `slide_path` (`str`)
- `is_carcinoma` (`bool`)
- `has_annotation` (`bool`): True if the slide's XML annotation file exists.
- `patient_id` (`str`): 4-digit unique patient identifier.
- `case_id` (`str`): A combination of year and patient_id.

### PANDA Challenge Dataset

**Location**: MLflow artifacts

**Output layout**:  
```text
panda/
  errors.log (invalid slides or label masks — empty, corrupted encoding...)
  slides_metadata.csv (metadata for the valid slides)
  summary.csv (aggregate statistics)
```

**CSV metadata row schema (one row = one slide)**:  
- `slide_id` (`str`): 32-character hex string identifier for each slide.
- `slide_path` (`str`)
- `segmentation_id` (`str`): Identifier of the slide in the parquet dataset with segmented nuclei.
- `data_provider` (`str`): "radboud" (the only provider kept).
- `isup_grade` (`int`)
- `gleason_score` (`str`)
- `has_segmentation` (`bool`): True if the segmentation file exists.
- `has_annotation` (`bool`): True if the annotation mask exists.
- `extent_x` (`float`)
- `extent_y` (`float`)
- `mpp_x` (`float`)
- `mpp_y` (`float`)

### iCAIRD Cervix Dataset

**Location**: MLflow artifacts

**Output layout**:
```text
icaird_cervix/
  errors.log (slides listed in index.csv but missing on disk, or unreadable by OpenSlide)
  slides_metadata.csv (metadata for the valid slides)
  summary.csv (aggregate statistics)
```

**CSV metadata row schema (one row = one slide)**:
- `slide_id` (`str`): matches the `slide` column of the dataset's `index.csv`.
- `slide_path` (`str`)
- `category` (`str`): e.g. "normal_inflammation", "low_grade", "high_grade", "malignant".
- `subcategory` (`str`): dataset-provided subcategory of `category`.
- `split` (`str`): the dataset-provided split ("train", "valid" or "test").
- `has_annotation` (`bool`): True if the slide's GeoJSON annotation file exists.

### HunCRC Dataset

**Location**: MLflow artifacts

**Output layout**:
```text
huncrc/
  slides_metadata.csv
  summary.csv (aggregate statistics)
```

**CSV metadata row schema (one row = one slide)**:
- `slide_id` (`str`): 3-digit number, an anonymous patient identifier.
- `slide_path` (`str`)
- `segmentation_id` (`str`): Identifier of the slide in the parquet dataset with segmented nuclei.
- `has_segmentation` (`bool`): True if the segmentation file exists.
- `has_zoom_1_annotations`, `has_zoom_2_annotations` (`bool`): True if patch annotations of that zoom level exist.
- `category`, `polyp_type`, `sample_origin`, `haggit_level`: dataset-provided slide labels.
- `extent_x`, `extent_y`, `mpp_x`, `mpp_y` (`float`): size and resolution of the slide.
- `seg_extent_x`, `seg_extent_y`, `seg_mpp_x`, `seg_mpp_y` (`float`): the same of the slide the nuclei were segmented on.

### Statistics

- `nuclei_counts.py` logs `nuclei_counts/nuclei_counts.csv` (per dataset and split) and `nuclei_counts/nuclei_counts_by_class.csv` (positive and negative slides) to MLflow.
- `nuclei_crop_radius.py` only prints its result.
