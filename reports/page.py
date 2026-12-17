"""Shared parts of the report_fast pages: xOpat endpoint, page assembly, provenance, upload."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf
from report_fast import (
    Bullets,
    Mlflow,
    Prose,
    Report,
    Section,
    XopatEndpoint,
    load_design,
)
from report_fast.provenance import for_page, logged_dir, write_for


def xopat_endpoint(config: DictConfig) -> XopatEndpoint:
    return XopatEndpoint(**config.endpoint)


def slots(names: Sequence[str]) -> dict[int, str]:
    return dict(enumerate(names))


def session_design(path: Path, names: Sequence[str], config: DictConfig) -> Any:
    """Session exported from xOpat to `path`; `names` are the arguments of its `bind`, in data order."""
    return load_design(path, slots=slots(names), endpoint=xopat_endpoint(config))


def design_record(path: Path, names: Sequence[str]) -> dict[str, Any]:
    return {"session": json.loads(path.read_text()), "slots": slots(names)}


def text_section(title: str, text: str, items: Sequence[str], *blocks: Any) -> Section:
    return Section(
        title=title, blocks=[Prose(text=text), Bullets(items=list(items)), *blocks]
    )


def write_page(
    config: DictConfig,
    blocks: list[Section],
    sessions: list[Any],
    design: dict[str, Any],
    run_id: str,
    filename: str = "report.html",
) -> Path:
    """Write the page and its provenance to `out_dir`; upload both to the run if `publish`."""
    report = Report(**config.page, blocks=blocks)
    record = for_page(
        report,
        sessions,
        endpoint=xopat_endpoint(config),
        design=design,
        inputs=OmegaConf.to_container(config.inputs, resolve=True),
    )
    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = report.write(out_dir / filename)
    write_for(out, record)
    print(f"wrote {out}: {len(sessions)} cards")
    if config.publish:
        flow = Mlflow.from_env(tracking_uri=config.mlflow_public_uri)
        with logged_dir(record) as directory:
            published = flow.publish(report, run_id=run_id, extra_dir=directory)
        print("published", published.artifact, "on run", published.run_id)
    return out
