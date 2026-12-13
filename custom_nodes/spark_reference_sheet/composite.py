"""Arrange reference images on a labeled sheet without changing aspect ratios."""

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
            header = 6 * gap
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


def bounds(size, destination, photo_size):
    x, y = destination
    w, h = photo_size
    return tuple(round(999 * pixel / (extent - 1)) for pixel, extent in
                 zip((x, y, x + w - 1, y + h - 1), size * 2, strict=True))


def make_composite(refs, coordinates=False, *, clean=False, target=None):
    aspects = [image.shape[2] / image.shape[1] for _, _, image in refs]
    size, gap, header, cells = _grid_layout(aspects)
    canvas = Image.new("RGB", size, BACKGROUND)
    annotations = []
    region = None
    draw = ImageDraw.Draw(canvas)
    labels = []
    for (slot, role, reference), aspect, (_, _, x, y, width, height) in zip(
            refs, aspects, cells, strict=True):
        label = f"A{slot:02}"
        title = f"{label}  |  {role}"
        font = ImageFont.load_default(size=round(header * 0.65))
        available = width - gap
        length = draw.textlength(title, font=font)
        if length > available:
            font = ImageFont.load_default(size=max(1, int(font.size * available / length * 0.96)))
        annotations.append(((x, y, x + width - 1, y + header - 1), title, font))
        pixels = reference[0].detach().to(device="cpu", dtype=torch.float32)
        pixels = pixels.mul(255).clamp_(0, 255).round_().to(torch.uint8).numpy()
        photo = Image.fromarray(pixels).resize(_fit(aspect, width, height), Image.Resampling.LANCZOS)
        destination = (x + (width - photo.width) // 2, y + header + (height - photo.height) // 2)
        if coordinates:
            box = " ".join(map(str, bounds(size, destination, photo.size)))
            label = f"Image 1 <bbox>{box}</bbox>" if clean else f"{label} <bbox>{box}</bbox>"
        if role == "Base image" and target:
            region = tuple(origin + round(v * (length - 1) / 999)
                           for origin, length, v in zip(destination * 2, photo.size * 2, target, strict=True))
        labels.append(label)
        if photo.mode == "RGBA":
            canvas.paste(photo, destination, photo.getchannel("A"))
        else:
            canvas.paste(photo, destination)

    sheet = _tensor(canvas) if clean else None
    for (x, y, right, bottom), title, font in annotations:
        draw.rectangle((x, y, right, bottom), fill=(22, 49, 69))
        draw.text(((x + right) // 2, (y + bottom) // 2), title, font=font, fill="white", anchor="mm")
    if region:
        draw.rectangle(region, outline=(255, 190, 20), width=max(3, gap // 2))
        left, top, right, bottom = region
        box = bounds(size, (left, top), (right - left + 1, bottom - top + 1))
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("Select a larger target region.")
        region = "Image 1 <bbox>" + " ".join(map(str, box)) + "</bbox>"
    preview = ImageOps.contain(canvas, (1600, 1600), Image.Resampling.LANCZOS)
    if clean:
        return sheet, _tensor(preview), labels, region
    return _tensor(canvas), _tensor(preview), labels
