"""Benign-epithelium negatives of the training slides (study small_foci, Wave 2, A5).

A nucleus is benign epithelium if the vertex rule of the Radboud label masks gives it class 2
(benign epithelium; `postprocessing.small_foci_radboud`, stage `geometry`): on carcinoma slides
those with class 2 and no carcinoma label (`y_rule == 0`), on negative slides all with class 2.
The table lists them per slide with their position in the id-sorted nuclei (`index`, the order of
`BaseCropDataset.get_nuclei`) and the 64-bit prefix of their id (`key`); slides are keyed by
`slide_key` (a hash of the slide id), as the focus table (`nuclei_graph.data.foci`), and the keys
are kept only as a per-slide checksum. Built by `postprocessing.small_foci_w2_radboud` (stage
`benign_table`).

Used by `NucleiClassificationDataset` (training only) to flag each nucleus, for the
benign-epithelium negative weight of `NucleiModelMetaArch`. Loading it draws no random numbers.
"""

import numpy as np
import pandas as pd
from mlflow.artifacts import download_artifacts
from numpy.typing import NDArray

from nuclei_graph.data.foci import keys_checksum, nucleus_keys, slide_key


BENIGN_COLUMNS = ("slide_key", "slide_nuclei", "index", "key")


class BenignEpitheliumTable:
    """The benign-epithelium nuclei, per slide (checks as `FociTable`)."""

    def __init__(self, uri: str) -> None:
        path = download_artifacts(uri) if "://" in uri or ":/" in uri else uri
        df = pd.read_parquet(path, columns=list(BENIGN_COLUMNS))
        df = df.sort_values(["slide_key", "index"], ignore_index=True)
        self.index = df["index"].to_numpy(np.int32)
        skeys = df["slide_key"].to_numpy(np.uint64)
        starts = np.flatnonzero(np.r_[True, skeys[1:] != skeys[:-1]])
        ends = np.r_[starts[1:], len(skeys)]
        keys = df["key"].to_numpy(np.uint64)
        n = df["slide_nuclei"].to_numpy(np.int64)
        self.slides: dict[int, tuple[int, int, int, str]] = {
            int(skeys[s]): (int(s), int(e), int(n[s]), keys_checksum(keys[s:e]))
            for s, e in zip(starts, ends, strict=True)
        }
        self._checked: set[int] = set()

    def __len__(self) -> int:
        return len(self.slides)

    def get(
        self, slide_id: str, ids: NDArray[np.generic] | None = None
    ) -> NDArray[np.int32] | None:
        """Positions of the slide's benign-epithelium nuclei (None if the table has none for it).

        With `ids` (the slide's nuclei ids in `get_nuclei` order), asserts once per slide that
        the table was built for exactly these nuclei.
        """
        k = slide_key(slide_id)
        if k not in self.slides:
            return None
        s, e, n, checksum = self.slides[k]
        index = self.index[s:e]
        if ids is not None and k not in self._checked:
            assert len(ids) == n, (
                f"benign-epithelium table: {n} nuclei, the slide has {len(ids)}"
            )
            assert keys_checksum(nucleus_keys(ids[index])) == checksum, (
                "benign-epithelium table: the nuclei differ from the slide's"
            )
            self._checked.add(k)
        return index

    def mask(
        self, slide_id: str, n: int, ids: NDArray[np.generic] | None = None
    ) -> NDArray[np.bool_]:
        """Whether each of the slide's `n` nuclei is benign epithelium."""
        flags = np.zeros(n, bool)
        index = self.get(slide_id, ids)
        if index is not None:
            flags[index] = True
        return flags
