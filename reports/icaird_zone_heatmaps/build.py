# ruff: noqa: ISC004
"""report_fast page: heatmaps of the iCAIRD zone inspection (4 positive test slides).

The slides of heatmap_selection.csv (postprocessing.icaird_zone_inspection): one where the
predictions follow the pathologist's regions, three where they spread. Layers (design.json):
predicted probability per nucleus (seed mean of the three shape + RoVE seeds; red, opacity ∝ p),
the coarse dataset annotation (blue outline) and the pathologist's regions (green outline). Masks
from render_masks.py, uploaded to the zone-inspection run under heatmaps/{prediction,coarse,
regions}/<name>.tiff (named by subcategory and index; the slide itself is opened from its data
path, which holds the file name).

Usage: python -m reports.icaird_zone_heatmaps.build <masks_dir> [--publish]
    run id = run_id.txt of the zone-inspection outputs; --publish uploads the masks and the page.
"""

import json
import sys
from pathlib import Path

import pandas as pd
from mlflow.tracking import MlflowClient
from report_fast import (
    Bullets,
    Mlflow,
    Prose,
    Report,
    Section,
    SlideGrid,
    XopatEndpoint,
    load_design,
)
from report_fast.provenance import for_page, logged_dir, write_for

from reports.icaird_zone_heatmaps.render_masks import ZONES_DIR, slug


D = Path(__file__).parent
SLOTS = {0: "slide", 1: "prediction", 2: "coarse", 3: "regions"}
ENDPOINT = XopatEndpoint(
    base_url="https://xopat.rationai.cloud.trusted.e-infra.cz/v3/",
    wsi_base_url="https://xopat.rationai.cloud.trusted.e-infra.cz/wsi-service/",
    image_protocol=None,
    mount_root="/mnt",
)
TITLE = "iCAIRD test: where the nucleus model calls carcinoma"
SUBTITLE = "Shape + RoVE + k-NN (k = 24), seed mean of three seeds; 4 re-annotated positive slides"
CSS = ".rf-root { color: var(--rf-fg); background: var(--rf-bg); min-height: 100vh; }"


def pct(v: float) -> str:
    return f"{100 * v:.0f} %"


def main() -> None:
    masks = Path(sys.argv[1])
    run = (ZONES_DIR / "run_id.txt").read_text().strip()
    chosen = pd.read_csv(ZONES_DIR / "heatmap_selection.csv")
    index = pd.read_csv(ZONES_DIR / "private" / "slide_index.csv")  # not logged
    t = json.loads((ZONES_DIR / "checks.json").read_text())["threshold"]
    design = load_design(D / "design.json", slots=SLOTS, endpoint=ENDPOINT)
    base = f"public_mlflow/37/{run}/artifacts/heatmaps"

    sections, all_sessions = [], []
    for kind in ("follows the regions", "spreads"):
        rows = chosen[chosen["kind"] == kind]
        sessions = []
        for r in rows.itertuples():
            path = index.loc[index["name"] == r.name, "slide_path"].item()
            name = slug(r.name)
            sessions.append(
                design.bind(
                    slide=path.removeprefix("/mnt/"),
                    prediction=f"{base}/prediction/{name}.tiff",
                    coarse=f"{base}/coarse/{name}.tiff",
                    regions=f"{base}/regions/{name}.tiff",
                    name=f"{r.name}: called {pct(r.share_z1)} / {pct(r.share_z2)} / {pct(r.share_z3)} "
                    "(zones 1 / 2 / 3)",
                )
            )
        all_sessions += sessions
        title = "Predictions follow the regions" if kind == "follows the regions" else "Predictions spread"
        sections.append(Section(title=f"{title} ({len(sessions)})", blocks=[SlideGrid(sessions, endpoint=ENDPOINT)]))

    legend = Section(
        title="Layers",
        blocks=[
            Prose(
                text="Each card opens the slide in the viewer. Red: predicted carcinoma probability per "
                "nucleus (opacity follows the probability; zoomed out, a pixel shows the highest value "
                "under it). Blue outline: the coarse dataset annotation (high grade / malignant), the "
                "regions the training labels come from. Green outline: the pathologist's regions, the "
                "test labels."
            ),
            Bullets(
                items=[
                    f"Card titles: share of nuclei called carcinoma at the validation Youden threshold "
                    f"t = {t:.3f}, in zone 1 (pathologist's regions), zone 2 (coarse annotation only) and "
                    "zone 3 (outside the coarse annotation).",
                    "Selection: slides where the model finds the pathologist's regions (zone 1 ≥ 90 %) "
                    "with at least 20,000 nuclei in zone 3; the lowest zone-3 share (follows) and the "
                    "highest zone-3 share per subcategory (spreads).",
                    "Slides are named by subcategory and an index (as in the zone-inspection tables).",
                ]
            ),
        ],
    )
    report = Report(title=TITLE, subtitle=SUBTITLE, blocks=[legend, *sections], theme="auto", css=CSS)
    record = for_page(
        report,
        all_sessions,
        endpoint=ENDPOINT,
        design={"session": json.loads((D / "design.json").read_text()), "slots": SLOTS},
        inputs={
            "script": "reports/icaird_zone_heatmaps/build.py",
            "selection": "heatmap_selection.csv of the zone-inspection run",
            "masks": "reports/icaird_zone_heatmaps/render_masks.py -> heatmaps/{prediction,coarse,regions}/",
        },
    )
    out = report.write(ZONES_DIR / "heatmaps_report.html")
    write_for(out, record)
    print(f"wrote {out}: {len(all_sessions)} cases")
    if "--publish" in sys.argv:
        client = MlflowClient()
        for folder in ("prediction", "coarse", "regions"):
            client.log_artifacts(run, str(masks / folder), f"heatmaps/{folder}")
        with logged_dir(record) as directory:
            published = Mlflow.from_env().publish(report, run_id=run, extra_dir=directory)
        print("published", published.artifact, "on run", published.run_id)


if __name__ == "__main__":
    main()
