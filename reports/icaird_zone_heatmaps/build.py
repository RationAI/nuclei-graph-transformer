"""report_fast page: heatmaps of the iCAIRD zone inspection (four positive test slides).

The slides of heatmap_selection.csv (postprocessing.icaird_zone_inspection): one where the
predictions follow the pathologist's regions, three where they spread. Layers: predicted
probability per nucleus (seed mean), the dataset annotation and the pathologist's regions, as
masks of `render_masks`.

Writes heatmaps_report.html to `out_dir`; `publish=true` uploads the masks (heatmaps/) and the
page to the zone-inspection run.

    python -m reports.icaird_zone_heatmaps.build
"""

import json
from pathlib import Path

import hydra
import pandas as pd
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args
from report_fast import Section, SlideGrid

from reports.icaird_zone_heatmaps.render_masks import LAYERS, slug
from reports.page import (
    design_record,
    session_design,
    text_section,
    write_page,
    xopat_endpoint,
)


DESIGN = Path(__file__).parent / "design.json"


@with_cli_args(["+reports=icaird_zone_heatmaps"])
@hydra.main(config_path="../../configs", config_name="reports", version_base=None)
def main(config: DictConfig) -> None:
    zones = Path(config.zones_dir)
    run_id = config.run_id or (zones / "run_id.txt").read_text().strip()
    chosen = pd.read_csv(zones / "heatmap_selection.csv")
    index = pd.read_csv(zones / "private" / "slide_index.csv").set_index("name")
    threshold = json.loads((zones / "checks.json").read_text())["threshold"]
    design = session_design(DESIGN, config.slots, config)
    endpoint = xopat_endpoint(config)

    def bind(row: pd.Series) -> object:
        shares = " / ".join(f"{100 * row[f'share_z{z}']:.0f} %" for z in (1, 2, 3))
        base = f"{config.artifacts}/{run_id}/artifacts/heatmaps"
        return design.bind(
            slide=index.loc[row["name"], "slide_path"].removeprefix(
                f"{config.endpoint.mount_root}/"
            ),
            **{layer: f"{base}/{layer}/{slug(row['name'])}.tiff" for layer in LAYERS},
            name=f"{row['name']}: called {shares} (zones 1 / 2 / 3)",
        )

    items = [item.format(threshold=threshold) for item in config.legend["items"]]
    blocks = [text_section("Layers", config.legend.text, items)]
    sessions = []
    for kind, title in config.sections.items():
        group = [bind(row) for _, row in chosen[chosen["kind"] == kind].iterrows()]
        blocks.append(
            Section(
                title=f"{title} ({len(group)})",
                blocks=[SlideGrid(group, endpoint=endpoint)],
            )
        )
        sessions += group

    if config.publish:
        client = MlflowClient(tracking_uri=config.mlflow_public_uri)
        for layer in LAYERS:
            client.log_artifacts(
                run_id, f"{config.masks.dir}/{layer}", f"heatmaps/{layer}"
            )
    record = design_record(DESIGN, config.slots)
    write_page(config, blocks, sessions, record, run_id, "heatmaps_report.html")


if __name__ == "__main__":
    main()
