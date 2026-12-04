from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image


ImageInput = Union[
    str,
    Path,
    Image.Image,
    np.ndarray,
]


def load_image(image: ImageInput) -> Image.Image:
    """
    Convert supported image inputs into a PIL RGB image.
    """

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")

    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return Image.fromarray(image).convert("RGB")

        return Image.fromarray(image).convert("RGB")

    raise TypeError(
        f"Unsupported image type: {type(image)}"
    )


def crop_with_padding(
    image: Image.Image,
    bbox,
    padding: int = 10,
) -> Image.Image:
    """
    Crop an expression region with a small safety margin.
    """

    x, y, w, h = bbox

    x0 = max(0, x - padding)
    y0 = max(0, y - padding)

    x1 = min(image.width, x + w + padding)
    y1 = min(image.height, y + h + padding)

    return image.crop((x0, y0, x1, y1))