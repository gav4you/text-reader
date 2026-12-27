"""Finds the lines of large pictures piece by piece, so that memory doesn't grow with the picture."""
import numpy as np

LARGE = 12_000_000          # pixels. Smaller pictures go through the network whole
PIECE = 1536, 2048          # height and width of a piece
MARGIN = 128                # what a piece sees around itself. All are multiples of 32, as the network needs
FLAT = 10                   # a piece whose brightest and darkest values are closer holds nothing to read


def heat(session, normalize, image):
    """How much each pixel looks like text, put together from pieces, so a line may run across them."""
    high, wide = image.shape[:2]
    out = np.zeros((1, 1, high, wide), np.float32)
    for y in range(0, high, PIECE[0]):
        for x in range(0, wide, PIECE[1]):
            top, left = max(0, y - MARGIN), max(0, x - MARGIN)
            bottom, right = min(high, y + PIECE[0]), min(wide, x + PIECE[1])
            part = image[top:bottom + MARGIN, left:right + MARGIN]
            if int(part.max()) - int(part.min()) < FLAT:
                continue
            piece = normalize(part).transpose(2, 0, 1)[None].astype(np.float32)
            seen = session(np.ascontiguousarray(piece))[0, 0]
            out[0, 0, y:bottom, x:right] = seen[y - top:bottom - top, x - left:right - left]
    return out


def find(finder, image):
    """What RapidOCR's own detector returns for a BGR picture, without its limit on the size."""
    detector = finder._load_det_model()
    steps = detector.get_preprocess()
    small = steps.resize(image)
    if small is None:
        return []
    boxes, _ = detector.postprocess_op(heat(detector.session, steps.normalize, small), image.shape[:2])
    return list(detector.sorted_boxes(boxes)) if len(boxes) else []
