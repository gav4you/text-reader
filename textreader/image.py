"""Shared picture handling, so training and reading see lines the same way."""
import cv2
import numpy as np

HEIGHT = 48        # the recogniser reads strips of this height
STEP = 8           # input pixels per output step
PAD = 64
MIN_WIDTH = 48


def strip(crop):
    """A crop (H, W, 3, uint8 RGB) resized to the recogniser's height."""
    h, w = crop.shape[:2]
    width = max(MIN_WIDTH, int(np.ceil(HEIGHT * w / h)))
    return cv2.resize(crop, (width, HEIGHT), interpolation=cv2.INTER_LINEAR)


def padded(width):
    """The width a strip is padded to, as in training. A network sees the padding too, so this must not depend on other strips."""
    return -(-width // PAD) * PAD


def batch(strips):
    """Strips padded to one width. The donor model was trained on BGR in [-1, 1]."""
    width = padded(max(s.shape[1] for s in strips))
    out = np.zeros((len(strips), 3, HEIGHT, width), np.float32)
    for i, s in enumerate(strips):
        out[i, :, :, : s.shape[1]] = s[:, :, ::-1].transpose(2, 0, 1) / 127.5 - 1
    return out


def crop_quad(image, quad):
    """The upright crop of a four-cornered box, and the box's matrix back to the page."""
    quad = np.asarray(quad, np.float32)
    w = int(round(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[2] - quad[3]))))
    h = int(round(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2]))))
    w, h = max(w, 1), max(h, 1)
    flat = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    there = cv2.getPerspectiveTransform(quad, flat)
    crop = cv2.warpPerspective(image, there, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    return crop, np.linalg.inv(there)


def turn(crop, back, way):
    """A crop turned by 90 degrees, to the left for 1 and to the right for -1, and its matrix back to the page."""
    h, w = crop.shape[:2]
    there = [[0, -1, w], [1, 0, 0], [0, 0, 1]] if way == 1 else [[0, 1, 0], [-1, 0, h], [0, 0, 1]]
    return np.ascontiguousarray(np.rot90(crop, way)), back @ np.float32(there)
