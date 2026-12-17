"""report_fast page of the iCAIRD test predictions: polygons (shape) against position only.

One card per test slide, grouped by subtype (re-annotated positives) and followed by the negative
slides. Layers: the predicted probability of both models (seed 1); on the positive slides also the
pathologist's regions (`render_region_masks`) and the dataset annotations.

Writes report.html and report.provenance.json to `out_dir`; `publish=true` uploads them to
`run_id`, `sessions_dir=<dir>` only writes the bound xOpat sessions.

    python -m reports.icaird_predictions.build
"""

import json
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig
from rationai.mlkit import with_cli_args
from report_fast import Section, SlideGrid

from reports.page import (
    design_record,
    session_design,
    text_section,
    write_page,
    xopat_endpoint,
)


DESIGNS = {
    kind: Path(__file__).parent / f"design_{kind}.json"
    for kind in ("positive", "negative")
}


def load_slides(config: DictConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Positive and negative test slides, sorted by slide id."""
    slides = pd.read_parquet(config.test_slides).sort_values("slide_id")
    positive = slides[slides["is_carcinoma"]]
    negative = slides[~slides["is_carcinoma"]]
    assert len(positive) == config.n_slides.positive
    assert len(negative) == config.n_slides.negative
    assert set(positive["subcategory"]) == set(config.subtypes)
    assert (negative["category"] == "normal_inflammation").all()
    return positive, negative


def bind_sessions(config: DictConfig) -> list[tuple[str, list[Any]]]:
    """Section titles with their sessions, in page order."""

    def bind(kind: str, slide_id: str, label: str) -> Any:
        layers = {
            slot: f"{config.sources[slot]}/{slide_id}.tiff"
            for slot in config.slots[kind]
        }
        return designs[kind].bind(**layers, name=f"{label} · {slide_id}")

    designs = {
        kind: session_design(path, config.slots[kind], config)
        for kind, path in DESIGNS.items()
    }
    positive, negative = load_slides(config)
    sections = []
    for subtype, title in config.subtypes.items():
        label = title.split(" — ")[1]
        cases = positive.loc[positive["subcategory"] == subtype, "slide_id"]
        sections.append((title, [bind("positive", c, label) for c in cases]))
    label = "Normal / inflammation"
    sessions = [bind("negative", c, label) for c in negative["slide_id"]]
    sections.append((f"Negative — {label}", sessions))
    return [(f"{title} ({len(s)} slides)", s) for title, s in sections]


def write_sessions(sessions: list[Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for session in sessions:
        content = session.to_config()
        name = Path(content["data"][0]["dataID"]).stem
        (out_dir / f"{name}.json").write_text(json.dumps(content, indent=1))
    print(f"bound {len(sessions)} sessions -> {out_dir}")


@with_cli_args(["+reports=icaird_predictions"])
@hydra.main(config_path="../../configs", config_name="reports", version_base=None)
def main(config: DictConfig) -> None:
    groups = bind_sessions(config)
    sessions = [session for _, group in groups for session in group]
    if config.sessions_dir:
        write_sessions(sessions, Path(config.sessions_dir))
        return
    endpoint = xopat_endpoint(config)
    blocks = [
        text_section("Layers", config.legend.text, config.legend["items"]),
        *(
            Section(title=title, blocks=[SlideGrid(group, endpoint=endpoint)])
            for title, group in groups
        ),
    ]
    design = {k: design_record(p, config.slots[k]) for k, p in DESIGNS.items()}
    write_page(config, blocks, sessions, design, config.run_id)


if __name__ == "__main__":
    main()
