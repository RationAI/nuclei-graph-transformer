"""Page for the pathologist's blinded review of texture against shape (report_fast, xOpat).

Ten cards, each a PANDA Radboud test slide with two layers: the numbered markers of the items of
postprocessing.disagreement_review_material (one style for all items) and, hidden, the Radboud
carcinoma mask for the "annotation plausible" column. Nothing on the page or in its run names a
set, a prediction or a concept; the answer key stays in `private_dir`.

Stages: render (marker masks), upload (creates the run with the masks and the form), build (the
page; `publish=true` uploads it to the run).

    python -m reports.nucleus_review.build stages=[render,upload]
    python -m reports.nucleus_review.build stages=[build] run_id=<run> publish=true
"""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pyvips
from mlflow.tracking import MlflowClient
from omegaconf import DictConfig
from openslide import OpenSlide
from PIL import Image, ImageDraw, ImageFont
from rationai.masks import slide_resolution, write_big_tiff
from rationai.mlkit import with_cli_args
from report_fast import LinkList, Section, SlideGrid

from reports.page import (
    design_record,
    session_design,
    text_section,
    write_page,
    xopat_endpoint,
)


DESIGN = Path(__file__).parent / "design.json"


def load_items(config: DictConfig) -> pd.DataFrame:
    items = pd.read_csv(Path(config.private_dir) / "answer_key.csv")
    assert len(items) == config["items"].n
    assert items.groupby("alias").size().eq(config["items"].per_slide).all()
    return items


def draw_markers(
    items: pd.DataFrame, size: tuple[int, int], mpp: float, geometry: DictConfig
) -> np.ndarray:
    """Ring around each nucleus, four ticks and the item number (geometry in µm)."""
    px = {name: value / mpp for name, value in geometry.items()}
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    font = ImageFont.load_default(size=round(px["font_height"]))
    width = max(2, round(px["ring_width"]))
    radius, near, far = px["ring_radius"], px["tick_from"], px["tick_to"]
    offset = px["label_offset"]
    for x, y, item in items[["x", "y", "item"]].itertuples(index=False, name=None):
        ring = (x - radius, y - radius, x + radius, y + radius)
        draw.ellipse(ring, outline=255, width=width)
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            tick = (x + dx * near, y + dy * near, x + dx * far, y + dy * far)
            draw.line(tick, fill=255, width=width)
        draw.text((x + offset, y - offset), str(item), fill=255, font=font, anchor="lb")
    return np.asarray(mask)


def render(config: DictConfig) -> None:
    """One marker mask per slide alias (0/255, level 0, size of the slide)."""
    out_dir = Path(config.private_dir) / "markers"
    out_dir.mkdir(exist_ok=True)
    for alias, items in load_items(config).groupby("alias"):
        slide_id = items["slide_id"].iloc[0]
        with OpenSlide(f"{config.slides_dir}/{slide_id}.tiff") as slide:
            size = slide.dimensions
            mpp, _ = slide_resolution(slide, 0)
        write_big_tiff(
            image=pyvips.Image.new_from_array(
                draw_markers(items, size, mpp, config.markers)
            ),
            path=out_dir / f"{alias}.tiff",
            mpp_x=mpp,
            mpp_y=mpp,
        )
        print(f"{alias}: {len(items)} markers", flush=True)


def upload(config: DictConfig) -> None:
    """Create the run. No code or config is logged: the reviewer opens it for the form."""
    client = MlflowClient(tracking_uri=config.mlflow_public_uri)
    run = client.create_run(
        config.mlflow_public_experiment_id,
        run_name=config.metadata.run_name,
        tags={"mlflow.parentRunId": config.parent_run_id},
    )
    for folder in ("markers", "reviewer"):
        client.log_artifacts(run.info.run_id, f"{config.private_dir}/{folder}", folder)
    print(f"run {run.info.run_id}")


def build(config: DictConfig) -> None:
    design = session_design(DESIGN, config.slots, config)
    slides = load_items(config).drop_duplicates("alias").sort_values("alias")
    sources = config.sources
    sessions = [
        design.bind(
            slide=f"{sources.slide}/{slide_id}.tiff",
            markers=f"{sources.markers}/{alias}.tiff",
            annotation=f"{sources.annotation}/{slide_id}.tiff",
            name=alias,
        )
        for alias, slide_id in zip(slides["alias"], slides["slide_id"], strict=True)
    ]
    run_url = (
        f"{config.web_url}#/experiments/{config.mlflow_public_experiment_id}"
        f"/runs/{config.run_id}/artifacts"
    )
    links = LinkList(
        links=[
            (text, f"{run_url}/reviewer/{file}")
            for file, text in config.how_to.links.items()
        ]
    )
    grid = SlideGrid(sessions, endpoint=xopat_endpoint(config))
    blocks = [
        text_section(
            "How to review", config.how_to.text, config.how_to["items"], links
        ),
        Section(title="Slides", blocks=[grid]),
    ]
    record = design_record(DESIGN, config.slots)
    write_page(config, blocks, sessions, record, config.run_id)


@with_cli_args(["+reports=nucleus_review"])
@hydra.main(config_path="../../configs", config_name="reports", version_base=None)
def main(config: DictConfig) -> None:
    for stage in config.stages:
        {"render": render, "upload": upload, "build": build}[stage](config)


if __name__ == "__main__":
    main()
