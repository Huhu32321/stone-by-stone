"""Splat scores computed on the wrong images must not reach the report."""

from __future__ import annotations

from stonetwin.stages.report import readme_block, withhold_invalid_splat


def _scene(test_images: list[str]) -> dict:
    sm = {"psnr": 34.5, "ssim": 0.9, "lpips": 0.1, "n_test": 2, "test_images": test_images}
    return {"splat": {"params": {"holdout_every": 8}, "metrics": sm}}


NAMES = [f"{i:02d}.jpg" for i in range(16)]


def test_correct_holdout_is_kept() -> None:
    m = _scene(["00.jpg", "08.jpg"])
    assert not withhold_invalid_splat(m, NAMES)
    assert "34.50 dB" in readme_block({"s": m})


def test_wrong_holdout_is_withdrawn() -> None:
    m = _scene(["01.jpg", "09.jpg"])
    assert withhold_invalid_splat(m, NAMES)
    out = readme_block({"s": m})
    assert "withdrawn" in out and "34.5" not in out
