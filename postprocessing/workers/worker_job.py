"""The start that all workers share. Imported next to the worker, not from `postprocessing`."""

import json
from pathlib import Path


def load(config) -> tuple:
    """The job (with its number of shards) and its slides, once the commit's code is in use."""
    import pandas as pd
    import torch

    import nuclei_graph

    root = Path(config.code_root).resolve()
    assert Path(nuclei_graph.__file__).resolve().is_relative_to(root), (
        f"nuclei_graph imported from {nuclei_graph.__file__}, not {root}"
    )
    print(f"nuclei_graph from {root}")
    torch.set_float32_matmul_precision("high")
    job = json.loads(Path(config.job).read_text()) | {"n_shards": config.n_shards}
    return job, pd.read_parquet(job["slides"]).reset_index(drop=True)
