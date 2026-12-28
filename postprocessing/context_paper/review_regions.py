"""Places for a blinded review of mixed tissue, chosen from the annotation alone (context paper).

The readings on untouched slides lean on the label masks where carcinoma and benign epithelium
lie close together: a small tumour among benign glands, a benign gland inside a tumour, the two
side by side. A pathologist reviews such places without the masks and without any prediction.
The places are chosen here from the labels and the positions of the test nuclei; no prediction
is read.

A place is a circle around an epithelial nucleus in which every epithelial nucleus carries the
same label. Its surroundings are the epithelial nuclei between the circle and a larger distance.

    carcinoma among benign glands   carcinoma with nearly no carcinoma around, on a slide with
                                    more carcinoma elsewhere
    benign gland among carcinoma    benign epithelium with nearly all carcinoma around
    carcinoma beside benign         carcinoma, benign epithelium next to the circle, both around
    benign beside carcinoma         the same from the benign side
    little carcinoma                carcinoma on a slide whose whole carcinoma is as small as
                                    the pieces of the exchange test
    carcinoma only                  control: all carcinoma around
    benign only, slide without carcinoma   control
    benign only, slide with carcinoma      control: no carcinoma within a long distance

Per kind the slides are taken in a random order and each gives one of its places, drawn at
random; a slide holds few places and they lie far apart. Slides get aliases and the places
numbers, with one seed.

Writes to `private_dir`, which is never logged: `reviewer/` (the circles as GeoJSON, the empty
form and the instructions), `answer_key.csv` and `selection.json`.

    python -m postprocessing.context_paper.review_regions
"""

import json
import os
from itertools import pairwise
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args
from scipy.spatial import cKDTree

import postprocessing.context_paper.natural_foci as nf
import postprocessing.context_paper.separation_by_distance as sbd
import postprocessing.foci.receptive_field_radboud as rf


CARCINOMA, BENIGN = "carcinoma", "benign"
AMONG_BENIGN = "carcinoma among benign glands"
AMONG_CARCINOMA = "benign gland among carcinoma"
BESIDE_BENIGN = "carcinoma beside benign"
BESIDE_CARCINOMA = "benign beside carcinoma"
LITTLE_CARCINOMA = "little carcinoma"
ONLY_CARCINOMA = "carcinoma only"
ONLY_BENIGN_FREE = "benign only, slide without carcinoma"
ONLY_BENIGN = "benign only, slide with carcinoma"
KINDS = (
    AMONG_BENIGN,
    AMONG_CARCINOMA,
    BESIDE_BENIGN,
    BESIDE_CARCINOMA,
    LITTLE_CARCINOMA,
    ONLY_CARCINOMA,
    ONLY_BENIGN_FREE,
    ONLY_BENIGN,
)
EXACT = 1e-9  # shares are compared as counts, with this allowance for rounding
ANSWER = "carcinoma inside the circle (yes / no / both / cannot tell)"
FORM_COLUMNS = ["slide", "item", ANSWER, "certainty (1-5)", "comment"]
INSTRUCTIONS = (
    "Each slide file holds numbered circles of {diameter:g} um.\n"
    "For every item in review_form.csv, judge the epithelium inside the circle. Use the\n"
    "whole slide as you would at the microscope.\n"
    "  carcinoma inside the circle: yes (all of the epithelium is carcinoma) / no (none of\n"
    "    it is) / both / cannot tell\n"
    "  certainty: 1 (guess) - 5 (certain)\n"
    "  comment: free text, for example the Gleason pattern or why it cannot be told\n"
)


# --------------------------------------------------------------------------
# Places
# --------------------------------------------------------------------------


def centres(xy: NDArray, grid_um: float) -> NDArray[np.int64]:
    """One nucleus per square of the grid: the one nearest to the middle of its square."""
    cell = np.floor(xy / grid_um).astype(np.int64)
    off = ((xy - (cell + 0.5) * grid_um) ** 2).sum(1)
    order = np.lexsort((off, cell[:, 1], cell[:, 0]))
    first = np.ones(len(order), bool)
    first[1:] = (cell[order][1:] != cell[order][:-1]).any(1)
    return np.sort(order[first])


def within(points: NDArray, of: NDArray, radius: float) -> NDArray[np.int64]:
    """How many of the nuclei `of` lie within the radius of every point."""
    if not len(of) or not len(points):
        return np.zeros(len(points), np.int64)
    return np.asarray(
        cKDTree(of).query_ball_point(points, radius, return_length=True), np.int64
    )


def nearest(points: NDArray, of: NDArray) -> NDArray[np.float64]:
    """The distance from every point to the nearest of the nuclei `of` (inf: there are none)."""
    if not len(of) or not len(points):
        return np.full(len(points), np.inf)
    return cKDTree(of).query(points)[0]


def places_of(xy: NDArray, carcinoma: NDArray[np.bool_], r: DictConfig) -> pd.DataFrame:
    """The places of one slide, from its epithelial nuclei `xy` (um) and their label.

    `nucleus`: the row of the centre; `inside`: the epithelial nuclei of the circle; `around`
    and `carcinoma_around`: those of the surroundings; `other_um`: the distance from the centre
    to the nearest epithelial nucleus of the other label.
    """
    use = centres(xy, float(r.grid_um)) if len(xy) else np.zeros(0, np.int64)
    label = carcinoma[use]
    tumour = xy[carcinoma]
    inside = within(xy[use], xy, float(r.circle_um))
    of_tumour = within(xy[use], tumour, float(r.circle_um))
    one = (inside >= int(r.circle_nuclei)) & (of_tumour == np.where(label, inside, 0))
    use, label, inside = use[one], label[one], inside[one]
    p = xy[use]
    around = within(p, xy, float(r.around_um)) - inside
    carcinoma_around = within(p, tumour, float(r.around_um)) - np.where(
        label, inside, 0
    )
    other = np.where(label, nearest(p, xy[~carcinoma]), nearest(p, tumour))
    return pd.DataFrame(
        {
            "nucleus": use,
            "label": np.where(label, CARCINOMA, BENIGN),
            "x_um": p[:, 0],
            "y_um": p[:, 1],
            "inside": inside,
            "around": around,
            "carcinoma_around": carcinoma_around,
            "other_um": other,
        }
    )


def kind_of(p: pd.DataFrame, slide_kind: str | None, r: DictConfig) -> NDArray:
    """The kind of every place of a slide of `slide_kind` (empty: of no kind)."""
    tumour = (p["label"] == CARCINOMA).to_numpy()
    around = p["around"].to_numpy()
    of_tumour = p["carcinoma_around"].to_numpy()
    other = p["other_um"].to_numpy()
    enough, many = around >= int(r.around_nuclei), around >= int(r.control_nuclei)
    few = float(r.few_share) * around + EXACT
    lo, hi = (float(e) * around for e in r.mixed_share)
    mixed = enough & (of_tumour >= lo - EXACT) & (of_tumour <= hi + EXACT)
    mixed &= other <= float(r.beside_um)
    little, more, free = (slide_kind == k for k in (nf.LITTLE, nf.MORE, nf.NONE))
    far = other > float(r.far_um)
    of = {
        LITTLE_CARCINOMA: tumour & little,
        AMONG_BENIGN: tumour & enough & (of_tumour <= few) & more,
        AMONG_CARCINOMA: ~tumour & enough & (around - of_tumour <= few),
        BESIDE_BENIGN: tumour & mixed,
        BESIDE_CARCINOMA: ~tumour & mixed,
        ONLY_CARCINOMA: tumour & many & (of_tumour == around) & more,
        ONLY_BENIGN_FREE: ~tumour & many & free,
        ONLY_BENIGN: ~tumour & many & (of_tumour == 0) & far & more,
    }
    assert set(of) == set(KINDS)
    return np.select(list(of.values()), list(of), default="")


def slide_kind_names(kinds: dict[str, NDArray[np.bool_]]) -> NDArray[np.object_]:
    """The kind of every slide by its number of carcinoma nuclei (None: fewer than little)."""
    name = np.full(len(next(iter(kinds.values()))), None, object)
    for k, member in kinds.items():
        name[member] = k
    return name


def all_places(n: sbd.Nuclei, slide_kind: NDArray, r: DictConfig) -> pd.DataFrame:
    """The places of every slide that are of a kind, with the slide and the centre's key."""
    epithelium = (n.y == 1) | n.negatives[nf.EPITHELIUM]
    ends = np.searchsorted(n.slide, np.arange(len(slide_kind) + 1))
    parts = []
    for s, (lo, hi) in enumerate(pairwise(ends)):
        rows = lo + np.flatnonzero(epithelium[lo:hi])
        p = places_of(n.xy[rows], n.y[rows] == 1, r)
        p = p.assign(
            slide=s,
            kind=kind_of(p, slide_kind[s], r),
            key=n.key[rows[p["nucleus"].to_numpy()]],
        )
        parts.append(p[p["kind"] != ""].drop(columns="nucleus"))
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------
# The draw
# --------------------------------------------------------------------------


def draw(places: pd.DataFrame, r: DictConfig, rng: np.random.Generator) -> pd.DataFrame:
    """The reviewed places: per kind one of every slide in a random order, until it has enough.

    The kinds with places on the fewest slides draw first. A slide holds at most `per_slide`
    places, `apart_um` from each other; a kind goes through its slides again while it lacks
    places and a slide can still give one.
    """
    places = places.reset_index(drop=True)
    taken: dict[int, list[int]] = {}
    xy = places[["x_um", "y_um"]].to_numpy()
    by_kind = {k: part.index.to_numpy() for k, part in places.groupby("kind")}
    slides_of = {
        k: places["slide"].to_numpy()[rows] for k, rows in by_kind.items() if len(rows)
    }
    chosen = []
    for kind in sorted(slides_of, key=lambda k: (len(np.unique(slides_of[k])), k)):
        want = int(r.wanted[kind])
        order = rng.permutation(np.unique(slides_of[kind]))
        got, progress = 0, True
        while got < want and progress:
            progress = False
            for s in order:
                if got == want:
                    break
                mine = taken.setdefault(int(s), [])
                if len(mine) >= int(r.per_slide):
                    continue
                rows = by_kind[kind][slides_of[kind] == s]
                for i in rows[rng.permutation(len(rows))]:
                    apart = np.hypot(*(xy[mine] - xy[i]).T) >= float(r.apart_um)
                    if apart.all():
                        mine.append(int(i))
                        chosen.append(int(i))
                        got, progress = got + 1, True
                        break
    return places.loc[chosen].reset_index(drop=True)


def numbered(
    items: pd.DataFrame, slide_ids: list[str], rng: np.random.Generator
) -> pd.DataFrame:
    """Aliases of the slides and numbers of the places, both in a random order."""
    slides = items["slide"].unique()
    alias = dict(
        zip(
            slides[rng.permutation(len(slides))],
            (f"S{i + 1:03d}" for i in range(len(slides))),
            strict=True,
        )
    )
    out = items.assign(
        alias=items["slide"].map(alias),
        slide_id=[slide_ids[s] for s in items["slide"]],
        shuffle=rng.permutation(len(items)),
    ).sort_values(["alias", "shuffle"], ignore_index=True)
    out.insert(0, "item", np.arange(1, len(out) + 1))
    return out.drop(columns="shuffle")


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------


def circle(x: float, y: float, radius: float, vertices: int = 64) -> list[list[float]]:
    a = np.linspace(0, 2 * np.pi, vertices, endpoint=False)
    ring = np.stack([x + radius * np.cos(a), y + radius * np.sin(a)], axis=1).round(1)
    return [*ring.tolist(), ring[0].tolist()]


def geojson(items: pd.DataFrame) -> dict:
    """The circles of one slide in pixels of its full resolution, named by their number."""
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [circle(i.x_px, i.y_px, i.radius_px)],
                },
                "properties": {"name": str(i.item)},
            }
            for i in items.itertuples()
        ],
    }


def build(config: DictConfig) -> dict:
    r = config.review
    rng = np.random.default_rng(int(r.seed))
    test = rf.test_data(config)
    n = sbd.radboud_nuclei(config, test)
    total = np.bincount(n.slide[n.y == 1], minlength=len(n.slide_ids))
    slide_kind = slide_kind_names(nf.slide_kinds(config, total))
    places = all_places(n, slide_kind, r)
    items = numbered(draw(places, r, rng), n.slide_ids, rng)
    mpp = test[0]["slides"][["mpp_x", "mpp_y"]].to_numpy(float)[items["slide"]]
    assert np.allclose(mpp[:, 0], mpp[:, 1], rtol=1e-3), "pixels are not square"
    items["x_px"] = items["x_um"] / mpp[:, 0]
    items["y_px"] = items["y_um"] / mpp[:, 1]
    items["radius_px"] = float(r.circle_um) / mpp[:, 0]
    items["slide_kind"] = slide_kind[items["slide"]]
    items["key"] = [f"{int(k):016x}" for k in items["key"]]
    return {"items": items, "places": places}


def write(config: DictConfig, result: dict) -> Path:
    r = config.review
    out = Path(config.private_dir)
    (out / "reviewer").mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    items, places = result["items"], result["places"]
    for alias, part in items.groupby("alias"):
        (out / "reviewer" / f"{alias}.geojson").write_text(
            json.dumps(geojson(part), indent=1)
        )
    form = pd.DataFrame({"slide": items["alias"], "item": items["item"]})
    for c in FORM_COLUMNS[2:]:
        form[c] = ""
    form.to_csv(out / "reviewer" / "review_form.csv", index=False)
    (out / "reviewer" / "INSTRUCTIONS.txt").write_text(
        INSTRUCTIONS.format(diameter=2 * float(r.circle_um))
    )
    key = items[
        [
            "alias",
            "item",
            "kind",
            "label",
            "slide_kind",
            "inside",
            "around",
            "carcinoma_around",
            "other_um",
            "slide_id",
            "key",
            "x_px",
            "y_px",
            "radius_px",
        ]
    ].round({"other_um": 1, "x_px": 1, "y_px": 1, "radius_px": 1})
    key.to_csv(out / "answer_key.csv", index=False)
    selection = {
        "seed": int(r.seed),
        "places": {
            k: {
                "places": int((places["kind"] == k).sum()),
                "slides": int(places.loc[places["kind"] == k, "slide"].nunique()),
                "wanted": int(r.wanted[k]),
                "drawn": int((items["kind"] == k).sum()),
            }
            for k in KINDS
        },
        "items": len(items),
        "slides": int(items["slide"].nunique()),
    }
    (out / "selection.json").write_text(json.dumps(selection, indent=1))
    return out


@with_cli_args(["+postprocessing=context_paper/review_regions"])
@hydra.main(
    config_path="../../configs", config_name="postprocessing", version_base=None
)
def main(config: DictConfig) -> None:
    result = build(config)
    out = write(config, result)
    print(json.dumps(json.loads((out / "selection.json").read_text()), indent=1))
    print(out)


if __name__ == "__main__":
    main()
