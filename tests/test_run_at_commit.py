"""Workers that run with the code of an older commit."""

from pathlib import Path

from postprocessing.run_at_commit import end_of_failed_log


def test_end_of_the_first_failed_log(tmp_path: Path) -> None:
    for shard, lines in enumerate((["fine"], ["start", "a", "b"], ["later"])):
        (tmp_path / f"predict_{shard}.log").write_text("\n".join(lines))
    text = end_of_failed_log(tmp_path, "predict", [0, 1, -9], lines=2)
    assert text == "predict_1.log, exit code 1:\na\nb"
