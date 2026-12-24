"""Previews of source images, checked without a window."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from ui import source_previews
from ui.source_previews import PreviewFeed, crop_preview, load_preview

CELL = (48, 48)


def _drain(feed: PreviewFeed) -> list[str]:
    keys: list[str] = []
    deadline = time.monotonic() + 5
    more = True
    while more and time.monotonic() < deadline:
        ready, more = feed.take()
        keys += [key for key, _ in ready]
        time.sleep(0.005)
    return keys


def test_a_slow_image_does_not_hold_up_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    def _slow(*_args: object) -> Image.Image:
        release.wait(5)
        return Image.new("RGB", CELL)

    monkeypatch.setattr(source_previews, "load_preview", _slow)
    started = time.monotonic()
    feed = PreviewFeed([("a", Path("a")), ("b", Path("b"))], CELL, "black")
    first = feed.take()
    assert time.monotonic() - started < 1
    assert first == ([], True)
    release.set()
    assert _drain(feed) == ["a", "b"]


def test_an_unreadable_image_does_not_end_the_feed(tmp_path: Path) -> None:
    (tmp_path / "broken.png").write_bytes(b"not an image")
    Image.new("RGB", (90, 60)).save(tmp_path / "good.png")
    names = ["broken.png", "gone.png", "good.png"]
    feed = PreviewFeed([(n, tmp_path / n) for n in names], CELL, "black")
    assert _drain(feed) == ["good.png"]


def test_a_rotated_jpeg_is_shown_upright(tmp_path: Path) -> None:
    # Left half red, and an orientation tag that turns left into top.
    image = Image.new("RGB", (400, 400), "blue")
    image.paste("red", (0, 0, 200, 400))
    exif = Image.Exif()
    exif[0x0112] = 6
    image.save(tmp_path / "phone.jpg", exif=exif)

    preview = load_preview(tmp_path / "phone.jpg", CELL, "black")

    assert preview is not None
    top, bottom = preview.getpixel((24, 6)), preview.getpixel((24, 42))
    assert isinstance(top, tuple) and isinstance(bottom, tuple)
    assert top[0] > 200 > top[2] and bottom[2] > 200 > bottom[0]


@pytest.mark.parametrize("bbox", [(-500, -500, 99999, 99999), (500, 500, 600, 600)])
def test_a_box_past_the_edges_is_clipped_to_the_image(
    bbox: tuple[int, int, int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    boxes: list[tuple[int, int, int, int]] = []
    original = Image.Image.crop

    def _spy(self: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
        boxes.append(box)
        return original(self, box)

    monkeypatch.setattr(Image.Image, "crop", _spy)
    crop_preview(Image.new("RGB", (120, 90)), bbox, CELL, "black")

    x0, y0, x1, y1 = boxes[0]
    assert 0 <= x0 < x1 <= 120 and 0 <= y0 < y1 <= 90
