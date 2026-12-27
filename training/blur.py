"""Blur as a camera makes it: a lens out of focus, a hand that shakes, or both.

A lens out of focus spreads every point into a disc, not into the soft bell of a Gaussian blur, and a
shaking hand draws it out along a short path. Both happen to light, before the camera bends it into
pixel values, and before noise and JPEG are added."""
import cv2
import numpy as np

LIGHT = 2.2                 # pixel values rise about as the 2.2nd root of the light


def disc(radius):
    """The spread of a point by a lens out of focus, with a smooth edge."""
    r = max(radius, 0.3)
    n = int(np.ceil(r)) + 1
    fine = 5
    y, x = (np.mgrid[:(2 * n + 1) * fine, :(2 * n + 1) * fine] + 0.5) / fine - n - 0.5
    inside = (x * x + y * y <= r * r).astype(np.float32)
    k = inside.reshape(2 * n + 1, fine, 2 * n + 1, fine).mean((1, 3))
    return k / k.sum()


def path(length, rng):
    """The spread of a point by a hand that moves `length` pixels, mostly one way, while the picture is taken."""
    n = int(np.ceil(length)) + 2
    angle, bend = rng.uniform(0, 2 * np.pi), rng.gauss(0, 0.6)
    steps = max(2, int(length * 4))
    turn = angle + bend * np.linspace(-1, 1, steps) + 0.3 * np.cumsum([rng.gauss(0, 1) for _ in range(steps)]) / np.sqrt(steps)
    at = np.cumsum(np.stack([np.cos(turn), np.sin(turn)], 1), 0) * length / steps
    at += n - at.mean(0)
    k = np.zeros((2 * n + 1, 2 * n + 1), np.float32)
    x, y = at.T
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    for di in (0, 1):
        for dj in (0, 1):
            np.add.at(k, (np.clip(i + di, 0, 2 * n), np.clip(j + dj, 0, 2 * n)),
                      np.abs(1 - di - (y - i)) * np.abs(1 - dj - (x - j)))
    return k / k.sum()


def camera(img, h, rng, most=0.28):
    """A copy blurred by a camera. `h` is the height of the text, `most` the largest disc as a share of it."""
    kind = rng.random()
    out = img.astype(np.float32) / 255
    power = LIGHT if rng.random() < 0.6 else 1.0                       # scans and screens have been through other hands
    out = out ** power
    if kind < 0.75:
        out = cv2.filter2D(out, -1, disc(most * h * rng.random() ** 1.2), borderType=cv2.BORDER_REPLICATE)
    if kind > 0.6:
        out = cv2.filter2D(out, -1, path(2.2 * most * h * rng.random() ** 1.2, rng), borderType=cv2.BORDER_REPLICATE)
    out = np.clip(out, 0, 1) ** (1 / power) * 255
    if rng.random() < 0.5:
        out = out + np.random.default_rng(rng.randrange(2 ** 32)).normal(0, rng.uniform(0.5, 6), img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)
