"""Lay out one labeled, aspect-preserving reference sheet for Seedream."""

from itertools import combinations
from math import log, sqrt

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

MAX_PIXELS = 36_000_000
BACKGROUND = (39, 39, 39)


def _fit(aspect, width, height):
    return max(1, min(width, round(height * aspect))), max(1, min(height, round(width / aspect)))


def _grid_layout(aspects):
    # Try balanced rows in reference order. Size cells for the source aspect ratios
    # and favor layouts that give every reference useful area.
    best = None
    for row_count in range(1, len(aspects) + 1):
        short_row, extra = divmod(len(aspects), row_count)
        for longer_rows in combinations(range(row_count), extra):
            rows = []
            start = 0
            for row_index in range(row_count):
                end = start + short_row + (row_index in longer_rows)
                rows.append([min(3, max(1 / 3, aspect)) for aspect in aspects[start:end]])
                start = end

            height_weights = [1 / sum(row) for row in rows]
            natural_aspect = aspects[0] if len(aspects) == 1 else 1 / sum(height_weights)
            max_aspect = 16 if len(aspects) == 1 else 2
            canvas_aspect = min(max_aspect, max(1 / max_aspect, natural_aspect))
            if canvas_aspect >= 1:
                height = int(sqrt(MAX_PIXELS / canvas_aspect))
                width = min(MAX_PIXELS // height, round(height * canvas_aspect))
            else:
                width = int(sqrt(MAX_PIXELS * canvas_aspect))
                height = min(MAX_PIXELS // width, round(width / canvas_aspect))

            gap = max(12, round(min(width, height) / 250))
            header = 3 * gap
            available_height = height - gap * (row_count + 1) - header * row_count
            cells = []
            row_y = gap
            height_used = 0
            previous_height = 0
            total_height_weight = sum(height_weights)
            for row_index, (row, weight) in enumerate(zip(rows, height_weights), 1):
                height_used += weight
                next_height = round(available_height * height_used / total_height_weight)
                row_height = next_height - previous_height
                previous_height = next_height
                available_width = width - gap * (len(row) + 1)
                width_used = 0
                previous_width = 0
                total_width_weight = sum(row)
                cell_x = gap
                for column, aspect in enumerate(row, 1):
                    width_used += aspect
                    next_width = round(available_width * width_used / total_width_weight)
                    cell_width = next_width - previous_width
                    previous_width = next_width
                    cells.append((row_index, column, cell_x, row_y, cell_width, row_height))
                    cell_x += cell_width + gap
                row_y += row_height + header + gap

            score = sum(
                log(fitted_width * fitted_height)
                for source, (_, _, _, _, cell_width, cell_height) in zip(aspects, cells)
                for fitted_width, fitted_height in [_fit(source, cell_width, cell_height)]
            )
            candidate = (score, -abs(log(canvas_aspect)))
            if best is None or candidate > best[0]:
                best = candidate, (width, height), gap, header, cells
    return best[1:]


def _tensor(image):
    pixels = np.array(image, dtype=np.float32)
    pixels /= 255
    return torch.from_numpy(pixels).unsqueeze(0)


def make_composite(references):
    aspects = [image.shape[2] / image.shape[1] for image in references]
    size, gap, header, cells = _grid_layout(aspects)
    canvas = Image.new("RGB", size, BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=round(header * 0.83))
    labels = []
    for reference, aspect, (row, column, x, y, width, height) in zip(references, aspects, cells):
        label = f"R{row}C{column}"
        labels.append(label)
        draw.text((x + gap // 3, y + header // 2), label, font=font, fill="white", anchor="lm")
        pixels = reference[0].detach().to(device="cpu", dtype=torch.float32)
        pixels = pixels.mul(255).clamp_(0, 255).round_().to(torch.uint8).numpy()
        photo = Image.fromarray(pixels).resize(_fit(aspect, width, height), Image.Resampling.LANCZOS)
        destination = (x + (width - photo.width) // 2, y + header + (height - photo.height) // 2)
        if photo.mode == "RGBA":
            canvas.paste(photo, destination, photo.getchannel("A"))
        else:
            canvas.paste(photo, destination)

    preview = ImageOps.contain(canvas, (1600, 1600), Image.Resampling.LANCZOS)
    return _tensor(canvas), _tensor(preview), labels
