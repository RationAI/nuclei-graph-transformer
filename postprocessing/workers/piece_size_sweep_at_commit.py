"""Worker of `postprocessing.context_paper.piece_size_sweep`, run on a worktree of the evaluation commit.

One crop growth per candidate seed with the commit's code; the carcinoma nuclei of the growth, in
growth order, are the nested pieces of the seed (the piece of m nuclei is the first m of them).
The crops are built and predicted by the workers of the context transplants.
"""

import argparse
import json
from pathlib import Path

from context_transplant_at_commit import Geometry, arrays


def run_nested(job: dict, slides, shard: int) -> None:
    import numpy as np
    import pandas as pd
    from tqdm import tqdm

    geo = Geometry(job, slides)
    a = arrays(job, ("xy", "y", "starts"))
    cand = pd.read_parquet(job["candidates"]).iloc[shard :: job["n_shards"]]
    most, grow = int(job["max_size"]), int(job["grow_size"])
    rows, members = [], []
    for c in tqdm(cand.itertuples(), total=len(cand), desc=f"nested {shard}"):
        lo, hi = int(a["starts"][c.piece_row]), int(a["starts"][c.piece_row + 1])
        xy = np.asarray(a["xy"][lo:hi])
        y = np.asarray(a["y"][lo:hi])
        seed = int(c.piece_seed) - lo
        assert y[seed] == 1
        order = geo.crop(xy, seed, min(grow, hi - lo))
        car = np.flatnonzero(y[order] == 1)
        from_seed = bool(order[0] == seed)
        rows.append(
            {
                "seed_id": int(c.seed_id),
                "grown": len(order),
                "carcinoma": len(car) if from_seed else -1,
            }
        )
        if from_seed and len(car) >= most:
            car = car[:most]
            members.append(
                pd.DataFrame(
                    {
                        "seed_id": int(c.seed_id),
                        "rank": np.arange(most, dtype=np.int32),
                        "prefix": (car + 1).astype(np.int32),  # nuclei grown so far
                        "gid": (lo + order[car]).astype(np.int64),
                    }
                )
            )
    out = Path(job["out_dir"])
    pd.DataFrame(rows).to_parquet(out / f"nested_meta_{shard}.parquet")
    if members:
        pd.concat(members, ignore_index=True).to_parquet(
            out / f"nested_{shard}.parquet"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    parser.add_argument("--code-root", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    args = parser.parse_args()

    import pandas as pd

    import nuclei_graph

    root = Path(args.code_root).resolve()
    assert Path(nuclei_graph.__file__).resolve().is_relative_to(root), (
        f"nuclei_graph imported from {nuclei_graph.__file__}, not {root}"
    )
    job = json.loads(Path(args.job).read_text())
    job["n_shards"] = args.n_shards
    slides = pd.read_parquet(job["slides"]).reset_index(drop=True)
    run_nested(job, slides, args.shard)


if __name__ == "__main__":
    main()
