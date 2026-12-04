from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]


@dataclass
class ExpressionRegion:
    bbox: BBox
    line_id: int


@dataclass
class LineRegion:
    bbox: BBox
    expressions: List[ExpressionRegion]


@dataclass
class LayoutResult:
    image: np.ndarray
    lines: List[LineRegion]

    @property
    def expressions(self) -> List[ExpressionRegion]:
        return [
            expression
            for line in self.lines
            for expression in line.expressions
        ]


def _merge_close_components(
    components: List[BBox],
    horizontal_gap: int,
) -> List[BBox]:
    """
    Merge nearby components that belong to the same expression.

    Components are assumed to already belong to the same line.
    """

    if not components:
        return []

    components = sorted(components, key=lambda b: b[0])

    merged = []

    current = components[0]

    for box in components[1:]:
        x, y, w, h = box

        cx, cy, cw, ch = current

        current_right = cx + cw
        gap = x - current_right

        # Vertical overlap between the two boxes.
        current_bottom = cy + ch
        box_bottom = y + h

        overlap = max(
            0,
            min(current_bottom, box_bottom) - max(cy, y),
        )

        min_height = min(ch, h)

        vertical_overlap_ratio = (
            overlap / min_height if min_height > 0 else 0
        )

        if (
            gap <= horizontal_gap
            or vertical_overlap_ratio > 0.25
        ):
            x0 = min(cx, x)
            y0 = min(cy, y)
            x1 = max(cx + cw, x + w)
            y1 = max(cy + ch, y + h)

            current = (
                x0,
                y0,
                x1 - x0,
                y1 - y0,
            )
        else:
            merged.append(current)
            current = box

    merged.append(current)

    return merged


def _detect_line_bands(
    binary: np.ndarray,
    min_ink_ratio: float = 0.003,
) -> List[Tuple[int, int]]:
    """
    Detect broad horizontal regions containing mathematical content.

    This intentionally avoids the previous fixed y//50 sorting strategy.
    """

    ink = (binary > 0).astype(np.uint8)

    row_density = ink.mean(axis=1)

    active = row_density > min_ink_ratio

    # Close small vertical gaps inside one mathematical line.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, 9),
    )

    active_img = (active.astype(np.uint8) * 255).reshape(-1, 1)

    active_img = cv2.morphologyEx(
        active_img,
        cv2.MORPH_CLOSE,
        kernel,
    )

    active = active_img[:, 0] > 0

    bands = []

    start = None

    for y, value in enumerate(active):
        if value and start is None:
            start = y

        elif not value and start is not None:
            bands.append((start, y))
            start = None

    if start is not None:
        bands.append((start, len(active)))

    return bands


def _detect_expressions_in_line(
    binary: np.ndarray,
    y0: int,
    y1: int,
) -> List[BBox]:
    """
    Detect horizontally separated expression regions inside one line.

    The vertical kernel is deliberately small so separate mathematical
    lines are not accidentally fused together.
    """

    line = binary[y0:y1, :]

    # Strong horizontal connection, weak vertical connection.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (71, 5),
    )

    grouped = cv2.dilate(
        line,
        kernel,
        iterations=1,
    )

    contours, _ = cv2.findContours(
        grouped,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    boxes = []

    H, W = binary.shape[:2]

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)

        if w * h < max(100, int(H * W * 0.002)):
            continue

        # Convert line-local y coordinate back to image coordinates.
        y += y0

        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[0])

    return boxes


def detect_layout(
    image: np.ndarray,
    min_ink_ratio: float = 0.01,
) -> LayoutResult:
    """
    Main layout detector.

    Supports:
        - one expression
        - multiple expressions on one line
        - multiple mathematical lines
        - derivation-style images

    Returns regions in reading order.
    """

    if image is None:
        raise ValueError("Input image is None.")

    if len(image.shape) == 2:
        gray = image
    else:
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

    binary = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 15,          # block size, sensitivity
    )

    # remove specks, then ignore the image border
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = 10
    binary[:m, :] = 0; binary[-m:, :] = 0
    binary[:, :m] = 0; binary[:, -m:] = 0

    line_bands = _detect_line_bands(
        binary,
        min_ink_ratio=min_ink_ratio,
    )

    lines = []

    for line_id, (y0, y1) in enumerate(line_bands):
        expression_boxes = _detect_expressions_in_line(
            binary,
            y0,
            y1,
        )

        expressions = [
            ExpressionRegion(
                bbox=box,
                line_id=line_id,
            )
            for box in expression_boxes
        ]

        if not expressions:
            continue

        x0 = min(box[0] for box in expression_boxes)
        x1 = max(
            box[0] + box[2]
            for box in expression_boxes
        )

        line_y0 = min(box[1] for box in expression_boxes)
        line_y1 = max(
            box[1] + box[3]
            for box in expression_boxes
        )

        lines.append(
            LineRegion(
                bbox=(
                    x0,
                    line_y0,
                    x1 - x0,
                    line_y1 - line_y0,
                ),
                expressions=expressions,
            )
        )

    # Preserve normal document reading order.
    lines.sort(key=lambda line: line.bbox[1])

    return LayoutResult(
        image=image,
        lines=lines,
    )


def draw_layout(
    layout: LayoutResult,
) -> np.ndarray:
    """
    Draw detected line/expression regions for debugging.
    """

    output = layout.image.copy()

    for line_index, line in enumerate(layout.lines):
        x, y, w, h = line.bbox

        cv2.rectangle(
            output,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2,
        )

        cv2.putText(
            output,
            f"LINE {line_index + 1}",
            (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            1,
            cv2.LINE_AA,
        )

        for expression_index, expression in enumerate(
            line.expressions
        ):
            x, y, w, h = expression.bbox

            cv2.rectangle(
                output,
                (x, y),
                (x + w, y + h),
                (0, 180, 0),
                2,
            )

            cv2.putText(
                output,
                f"{line_index + 1}.{expression_index + 1}",
                (x, min(output.shape[0] - 5, y + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 180, 0),
                1,
                cv2.LINE_AA,
            )

    return output