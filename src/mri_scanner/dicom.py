import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np
import pydicom
from PIL import Image, ImageDraw, ImageFont

from .config import load_config


DEFAULT_CONFIG = {
    "workspace_dir": "_agent_workspace",
    "slice_depths": [0.20, 0.35, 0.50, 0.65, 0.80],
    "edge_margin_slices": 2,
}


def get_font(size: int = 28):
    paths = (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    for path in paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def to_u8(array, low: float, high: float):
    if high <= low:
        high = low + 1.0
    scaled = (array.astype(np.float32) - low) / (high - low) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def extract(study_dir: str, config: dict, force_reset: bool) -> None:
    workspace_dir = os.path.join(study_dir, config["workspace_dir"])
    output_dir = os.path.join(workspace_dir, "renders")
    reports_dir = os.path.join(workspace_dir, "reports")
    meta_path = os.path.join(workspace_dir, "study_meta.json")

    if force_reset and os.path.exists(reports_dir):
        shutil.rmtree(reports_dir)
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    series_items = defaultdict(list)
    study_info = {
        "study_folder": os.path.basename(study_dir),
        "parent_folder": os.path.basename(os.path.dirname(study_dir)),
        "body_part": "",
        "study_description": "",
        "protocol_names": [],
        "slice_depths_used": config["slice_depths"],
        "series": {},
    }

    for root, _, files in os.walk(study_dir):
        if config["workspace_dir"] in root:
            continue
        for filename in sorted(files):
            _, extension = os.path.splitext(filename)
            if extension.lower() in (
                ".exe",
                ".inf",
                ".jpg",
                ".jpeg",
                ".png",
                ".md",
                ".py",
                ".json",
                ".txt",
            ) or filename == "DICOMDIR":
                continue
            path = os.path.join(root, filename)
            try:
                dataset = pydicom.dcmread(path, force=True)
                if (
                    getattr(dataset, "Modality", None) != "MR"
                    or not hasattr(dataset, "pixel_array")
                ):
                    continue

                if not study_info["body_part"]:
                    body_part = str(
                        getattr(dataset, "BodyPartExamined", "")
                    ).strip()
                    if body_part:
                        study_info["body_part"] = body_part
                if not study_info["study_description"]:
                    description = str(
                        getattr(dataset, "StudyDescription", "")
                    ).strip()
                    if description:
                        study_info["study_description"] = description
                protocol = str(getattr(dataset, "ProtocolName", "")).strip()
                if protocol and protocol not in study_info["protocol_names"]:
                    study_info["protocol_names"].append(protocol)

                uid = str(
                    getattr(dataset, "SeriesInstanceUID", os.path.dirname(path))
                )
                raw_description = str(
                    getattr(dataset, "SeriesDescription", "series")
                )
                description = (
                    "".join(
                        character
                        if character.isalnum() or character in "-_"
                        else "_"
                        for character in raw_description
                    ).strip("_")
                    or "series"
                )
                series_folder = os.path.basename(os.path.dirname(path))
                instance = int(getattr(dataset, "InstanceNumber", 0))
                series_items[(uid, series_folder, description)].append(
                    (instance, path)
                )
            except Exception:
                continue

    font = get_font(28)
    for (uid, series_folder, description), items in sorted(series_items.items()):
        items.sort(key=lambda pair: pair[0])
        frames = []
        for _, path in items:
            dataset = pydicom.dcmread(path, force=True)
            pixels = np.asarray(dataset.pixel_array, dtype=np.float32)
            slope = float(getattr(dataset, "RescaleSlope", 1.0))
            intercept = float(getattr(dataset, "RescaleIntercept", 0.0))
            pixels = pixels * slope + intercept
            if pixels.ndim == 2:
                frames.append(pixels)
            elif pixels.ndim == 3:
                frames.extend(pixels)

        if len(frames) < 6 or any(
            keyword in description.lower()
            for keyword in (
                "scout",
                "localizer",
                "survey",
                "3plane",
                "loc",
                "calib",
            )
        ):
            print(
                f"[SKIP] {series_folder}_{description}: "
                f"{len(frames)} frames (scout/localizer)"
            )
            continue

        stack = np.stack(frames, axis=0)
        low = float(np.percentile(stack, 0.5))
        high = float(np.percentile(stack, 99.75))
        uint8_list = [to_u8(frame, low, high) for frame in stack]

        series_name = f"{series_folder}_{description}"
        series_dir = os.path.join(output_dir, series_name)
        os.makedirs(series_dir, exist_ok=True)

        columns = min(6, len(uint8_list))
        rows = (len(uint8_list) + columns - 1) // columns
        cell = 320
        grid = Image.new("L", (columns * cell, rows * cell), 0)
        draw = ImageDraw.Draw(grid)

        for index, uint8_frame in enumerate(uint8_list):
            slice_path = os.path.join(
                series_dir,
                f"f{index + 1:03d}.png",
            )
            Image.fromarray(uint8_frame).save(slice_path, format="PNG")

            tile = Image.fromarray(uint8_frame).resize(
                (cell, cell),
                Image.LANCZOS,
            )
            row, column = divmod(index, columns)
            x, y = column * cell, row * cell
            grid.paste(tile, (x, y))
            label = f"f{index + 1:02d}"
            draw.text((x + 7, y + 5), label, fill=0, font=font)
            draw.text((x + 6, y + 4), label, fill=255, font=font)

        grid_path = os.path.join(output_dir, f"grid_{series_name}.png")
        grid.convert("RGB").save(grid_path, format="PNG")

        count = len(uint8_list)
        margin = int(config.get("edge_margin_slices", 2))
        depths = config.get(
            "slice_depths",
            [0.20, 0.35, 0.50, 0.65, 0.80],
        )
        min_index = min(count, margin + 1)
        max_index = max(1, count - margin)
        recommended_indices = sorted(
            {
                max(
                    min_index,
                    min(max_index, int(round(count * float(depth)))),
                )
                for depth in depths
            }
        )
        recommended_files = [
            f"f{index:03d}.png" for index in recommended_indices
        ]
        study_info["series"][series_name] = {
            "total_slices": count,
            "recommended_slices": recommended_files,
        }

        height, width = uint8_list[0].shape
        print(
            f"[OK] {series_name}: {count} slices ({width}x{height} px) "
            f"| recommended ({len(recommended_files)}): "
            f"{recommended_files}"
        )

    with open(meta_path, "w", encoding="utf-8") as meta_file:
        json.dump(study_info, meta_file, ensure_ascii=False, indent=2)
    print(f"[META SAVED] {meta_path}")


def main(argv: list[str] | None = None, script_dir: str | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    directory = script_dir or os.path.dirname(os.path.abspath(__file__))
    config = load_config(DEFAULT_CONFIG, directory)
    force_reset = "--force" in arguments
    filtered_args = [arg for arg in arguments if arg != "--force"]
    study_dir = os.path.abspath(filtered_args[0] if filtered_args else ".")
    extract(study_dir, config, force_reset)
