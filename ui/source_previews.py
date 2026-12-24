"""Small previews of source images, without holding up the window.

Nothing here touches Tk, which only the main thread may do: these hand back
plain images, and the widgets turn them into photos.
"""
from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

Size = tuple[int, int]


def letterboxed(image: Image.Image, size: Size, background: str) -> Image.Image:
    """The whole image, centred on a cell of ``size``."""
    fitted = image.convert("RGB")
    fitted.thumbnail(size, Image.Resampling.LANCZOS)
    cell = Image.new("RGB", size, background)
    cell.paste(fitted, ((size[0] - fitted.width) // 2, (size[1] - fitted.height) // 2))
    return cell


def load_preview(path: Path, size: Size, background: str) -> Image.Image | None:
    """An orientation-correct preview of a file, or None if it cannot be read."""
    try:
        with Image.open(path) as image:
            # A JPEG can be decoded at a fraction of its size. Twice the cell
            # leaves the resampling something to work with.
            image.draft(None, (size[0] * 2, size[1] * 2))
            return letterboxed(ImageOps.exif_transpose(image), size, background)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        logger.warning("Could not create a preview of %s: %s", path, exc)
        return None


def crop_preview(
    source: Image.Image, bbox: Sequence[float], size: Size, background: str
) -> Image.Image:
    """The part of ``source`` inside ``bbox``.

    ``Image.crop`` pads out-of-range boxes instead of clipping, so an
    oversized box would allocate a buffer of its own size. The orchestrator
    widens boxes by BBOX_EXPAND_RATIO, so they can legitimately exceed bounds.
    """
    x0, y0, x1, y1 = (int(edge) for edge in bbox)
    x0 = max(0, min(source.width - 1, x0))
    y0 = max(0, min(source.height - 1, y0))
    x1 = max(x0 + 1, min(source.width, x1))
    y1 = max(y0 + 1, min(source.height, y1))
    return letterboxed(source.crop((x0, y0, x1, y1)), size, background)


class PreviewFeed:
    """Loads previews one after another on a background thread."""

    def __init__(self, items: Sequence[tuple[str, Path]], size: Size, background: str) -> None:
        self._items = tuple(items)
        self._size = size
        self._background = background
        self._ready: queue.SimpleQueue[tuple[str, Image.Image]] = queue.SimpleQueue()
        self._cancelled = threading.Event()
        self._thread = threading.Thread(target=self._load, name="source-previews", daemon=True)
        self._thread.start()

    def cancel(self) -> None:
        self._cancelled.set()

    def take(self) -> tuple[list[tuple[str, Image.Image]], bool]:
        """What became ready since the last call, and whether more will come."""
        # Asked before draining: the last preview may arrive in between.
        more = self._thread.is_alive()
        ready = []
        while not self._ready.empty():
            ready.append(self._ready.get())
        return ready, more

    def _load(self) -> None:
        for key, path in self._items:
            if self._cancelled.is_set():
                return
            preview = load_preview(path, self._size, self._background)
            if preview is not None:
                self._ready.put((key, preview))
