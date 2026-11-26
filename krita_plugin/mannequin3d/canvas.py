"""Writing helper frames into a Krita paint layer.

Everything here runs on Krita's main thread and only uses the `krita` module
plus PyQt, never numpy/pillow.

Channel order and alpha are the classic Krita trap: an 8-bit RGBA paint layer
is stored **BGRA, premultiplied** in memory (same layout as Qt's
Format_ARGB32_Premultiplied). This was verified on this machine with spike S3
(tools/spikes/s3_canvas_probe.py) and is recorded in docs/VERIFIED.md. The
conversion is done with QImage so it is fast for 4096 px renders and does not
need a Python loop.
"""

from __future__ import annotations

try:  # pragma: no cover
    from PyQt6 import QtGui

    _FMT_RGBA8888 = QtGui.QImage.Format.Format_RGBA8888
    _FMT_ARGB32_PRE = QtGui.QImage.Format.Format_ARGB32_Premultiplied
    _FMT_ARGB32 = QtGui.QImage.Format.Format_ARGB32
except ImportError:  # pragma: no cover
    from PyQt5 import QtGui

    _FMT_RGBA8888 = QtGui.QImage.Format_RGBA8888
    _FMT_ARGB32_PRE = QtGui.QImage.Format_ARGB32_Premultiplied
    _FMT_ARGB32 = QtGui.QImage.Format_ARGB32

#: Krita 8-bit RGBA paint layers are BGRA with premultiplied alpha (verified).
KRITA_PREMULTIPLIED = True


class CanvasError(Exception):
    pass


def to_krita_pixels(rgba: bytes, width: int, height: int, premultiplied: bool = KRITA_PREMULTIPLIED) -> bytes:
    """RGBA8 straight-alpha bytes -> the BGRA layout Krita stores."""
    if len(rgba) != width * height * 4:
        raise CanvasError(
            f"frame is {len(rgba)} bytes, expected {width * height * 4} for {width}x{height} RGBA"
        )
    fmt = _FMT_ARGB32_PRE if premultiplied else _FMT_ARGB32
    # QImage does not own the buffer, so keep `rgba` alive for the call.
    img = QtGui.QImage(rgba, width, height, width * 4, _FMT_RGBA8888)
    if img.isNull():
        raise CanvasError("could not wrap the helper frame into a QImage")
    converted = img.convertToFormat(fmt)
    if converted.isNull():
        raise CanvasError("QImage conversion failed")
    converted = converted.copy()  # detach before taking the raw pointer
    ptr = converted.constBits()
    if ptr is None:
        raise CanvasError("QImage has no data")
    size = converted.sizeInBytes()
    return bytes(ptr.asstring(size if isinstance(size, int) else int(size)))


def find_layer(document, name: str):
    """Find the dedicated mannequin layer by name anywhere in the layer tree."""
    root = document.rootNode()
    stack = list(root.childNodes()) if root is not None else []
    while stack:
        node = stack.pop(0)
        if node.name() == name:
            return node
        children = node.childNodes()
        if children:
            stack.extend(children)
    return None


def ensure_layer(document, name: str):
    """Return the mannequin layer, creating it at the top of the stack if missing."""
    import krita

    node = find_layer(document, name)
    if node is not None:
        return node, False
    node = document.createNode(name, "paintlayer")
    if node is None:
        raise CanvasError("Krita refused to create a paint layer (is the document locked?)")
    root = document.rootNode()
    siblings = root.childNodes()
    above = siblings[-1] if siblings else None
    if above is not None:
        root.addChildNode(node, above)
    else:
        root.addChildNode(node, None)
    return node, True


def write_frame(document, node, rgba: bytes, width: int, height: int, offset=(0, 0),
                premultiplied: bool = KRITA_PREMULTIPLIED, clear_first: bool = True) -> dict:
    """Write one frame into `node`, clipped to the document bounds.

    ``clear_first`` wipes the layer's whole document-sized area before writing.
    Without it, a smaller render would leave stale pixels from the previous
    larger one around it (found by the in-Krita selftest).

    Returns what was actually written, so the docker can tell the user when the
    render was cropped (e.g. a 1400x1800 render on a 1000x1000 canvas).
    """
    doc_w, doc_h = document.width(), document.height()
    x, y = int(offset[0]), int(offset[1])
    if width <= 0 or height <= 0:
        raise CanvasError("frame has zero size")
    if x >= doc_w or y >= doc_h or x + width <= 0 or y + height <= 0:
        raise CanvasError(
            f"the render ({width}x{height} at {x},{y}) does not overlap the canvas ({doc_w}x{doc_h})"
        )
    if x < 0 or y < 0:
        raise CanvasError("negative layer offsets are not supported in v1")

    visible_w = min(width, doc_w - x)
    visible_h = min(height, doc_h - y)
    if clear_first:
        node.setPixelData(bytes(doc_w * doc_h * 4), 0, 0, doc_w, doc_h)
    data = to_krita_pixels(rgba, width, height, premultiplied)
    if (visible_w, visible_h) != (width, height):
        # crop rows/columns from the long side of the frame
        cropped = bytearray(visible_w * visible_h * 4)
        stride = width * 4
        for row in range(visible_h):
            src = row * stride
            cropped[row * visible_w * 4:(row + 1) * visible_w * 4] = data[src:src + visible_w * 4]
        data = bytes(cropped)

    node.setPixelData(data, x, y, visible_w, visible_h)
    document.refreshProjection()
    return {
        "written": (visible_w, visible_h),
        "offset": (x, y),
        "cropped": (visible_w, visible_h) != (width, height),
        "canvas": (doc_w, doc_h),
    }


def clear_layer(document, node) -> None:
    """Make the layer fully transparent without deleting it."""
    doc_w, doc_h = document.width(), document.height()
    node.setPixelData(bytes(doc_w * doc_h * 4), 0, 0, doc_w, doc_h)
    document.refreshProjection()
