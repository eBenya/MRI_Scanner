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
    "slice_depths": [0.15, 0.27, 0.39, 0.50, 0.61, 0.73, 0.85],
    "edge_margin_slices": 2,
    "triplet_tile_size": 512,
}


def get_font(size: int = 24):
    paths = (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    )
    for path in paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def to_u8(array: np.ndarray, low: float, high: float) -> np.ndarray:
    if high <= low:
        high = low + 1.0
    scaled = (array.astype(np.float32) - low) / (high - low) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _detect_anatomical_plane(dataset: pydicom.Dataset) -> str:
    """Computes anatomical scan plane (Axial, Sagittal, Coronal) from ImageOrientationPatient normal vector."""
    orient = getattr(dataset, "ImageOrientationPatient", None)
    if orient is not None and len(orient) >= 6:
        try:
            row_cos = np.array([float(orient[0]), float(orient[1]), float(orient[2])])
            col_cos = np.array([float(orient[3]), float(orient[4]), float(orient[5])])
            normal = np.cross(row_cos, col_cos)
            abs_normal = np.abs(normal)
            max_idx = int(np.argmax(abs_normal))
            # LPS coordinate system: X=Left/Right (Sagittal), Y=Anterior/Posterior (Coronal), Z=Superior/Inferior (Axial)
            plane_map = {0: "Sagittal", 1: "Coronal", 2: "Axial"}
            primary_plane = plane_map[max_idx]
            if abs_normal[max_idx] < 0.85:
                return f"Oblique {primary_plane}"
            return primary_plane
        except Exception:
            pass
    return "Unknown"


def _to_upper_tokens(value) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, pydicom.multival.MultiValue)):
        return {str(v).strip().upper() for v in value if str(v).strip()}
    raw = str(value).strip().upper()
    if not raw:
        return set()
    for sep in ("\\", "/", ",", ";", " "):
        raw = raw.replace(sep, "|")
    return {tok for tok in raw.split("|") if tok}


def _detect_pulse_sequence(dataset: pydicom.Dataset, series_description: str = "") -> str:
    """Detects MRI pulse sequence weighting (T1, T2, PD-FS, STIR, FLAIR, DWI, etc.) from DICOM physics tags + description."""
    scanning_seq = _to_upper_tokens(getattr(dataset, "ScanningSequence", None))
    seq_variant = _to_upper_tokens(getattr(dataset, "SequenceVariant", None))
    scan_options = _to_upper_tokens(getattr(dataset, "ScanOptions", None))
    image_type = _to_upper_tokens(getattr(dataset, "ImageType", None))

    desc_upper = f"{series_description} {getattr(dataset, 'ProtocolName', '')}".upper()

    tr = None
    te = None
    ti = None
    try:
        if hasattr(dataset, "RepetitionTime") and dataset.RepetitionTime is not None:
            tr = float(dataset.RepetitionTime)
    except Exception:
        pass
    try:
        if hasattr(dataset, "EchoTime") and dataset.EchoTime is not None:
            te = float(dataset.EchoTime)
    except Exception:
        pass
    try:
        if hasattr(dataset, "InversionTime") and dataset.InversionTime is not None:
            ti = float(dataset.InversionTime)
    except Exception:
        pass

    # 1. Diffusion (DWI / ADC)
    if (
        "EP" in scanning_seq
        or "DIFFUSION" in image_type
        or "ADC" in desc_upper
        or "DWI" in desc_upper
        or "DIFF" in desc_upper
    ):
        if "ADC" in desc_upper or "ADC" in image_type:
            return "ADC (Diffusion)"
        return "DWI"

    # 2. Inversion Recovery (STIR / FLAIR / T1-IR)
    if "IR" in scanning_seq or ti is not None:
        if "FLAIR" in desc_upper or (ti is not None and ti >= 1500.0):
            return "T2-FLAIR"
        if "STIR" in desc_upper or (ti is not None and 100.0 <= ti <= 250.0):
            return "STIR"
        if ti is not None and 250.0 < ti < 1500.0:
            return "T1-IR"

    # 3. Fat suppression check (physics tags + description)
    has_fs = (
        "FS" in scan_options
        or "FAT" in scan_options
        or "SPAIR" in desc_upper
        or "FATSAT" in desc_upper
        or "FAT_SAT" in desc_upper
        or "_FS" in desc_upper
        or " FS" in desc_upper
        or "SPIR" in desc_upper
    )
    if "NO_FS" in desc_upper or "NONFS" in desc_upper:
        has_fs = False

    # 4. Contrast enhancement check
    has_contrast = (
        getattr(dataset, "ContrastBolusAgent", None) not in (None, "")
        or "+C" in desc_upper
        or "_C+" in desc_upper
        or "GD" in desc_upper
        or "CONTRAST" in desc_upper
    )

    # 5. Gradient Echo (GRE / T2* / SWI / TOF)
    if "GR" in scanning_seq and "SE" not in scanning_seq:
        if "SWI" in desc_upper:
            return "SWI"
        if "TOF" in desc_upper or "ANGIO" in desc_upper:
            return "TOF-MRA"
        if te is not None and te >= 15.0:
            base = "T2* GRE"
        else:
            base = "T1 GRE"
        if has_fs:
            base += "-FS"
        if has_contrast:
            base += "+C"
        return base

    # 6. Spin Echo / Fast Spin Echo (SE / TSE / FSE) TR & TE physics classification
    base_weighting = ""
    if tr is not None and te is not None:
        if tr < 1000.0 and te < 35.0:
            base_weighting = "T1"
        elif tr >= 1500.0 and te >= 65.0:
            base_weighting = "T2"
        elif tr >= 1500.0 and te < 65.0:
            base_weighting = "PD"
        elif tr < 1000.0 and te >= 35.0:
            base_weighting = "T2*"
    else:
        # Fallback to series description tokens when TR/TE are stripped
        if "PD" in desc_upper:
            base_weighting = "PD"
        elif "T2" in desc_upper:
            base_weighting = "T2"
        elif "T1" in desc_upper:
            base_weighting = "T1"

    if not base_weighting:
        if "SE" in scanning_seq:
            base_weighting = "SE-MRI"
        else:
            return "Unknown"

    result = base_weighting
    if has_fs:
        result += "-FS"
    if has_contrast:
        result += "+C"
    return result


def _spatial_sort_key(dataset: pydicom.Dataset, fallback_instance: int) -> tuple:
    """Computes ImagePositionPatient projection onto slice normal for accurate 3D sorting."""
    pos = getattr(dataset, "ImagePositionPatient", None)
    orient = getattr(dataset, "ImageOrientationPatient", None)
    if pos is not None and orient is not None and len(pos) >= 3 and len(orient) >= 6:
        try:
            row_cos = np.array([float(orient[0]), float(orient[1]), float(orient[2])])
            col_cos = np.array([float(orient[3]), float(orient[4]), float(orient[5])])
            normal = np.cross(row_cos, col_cos)
            position = np.array([float(pos[0]), float(pos[1]), float(pos[2])])
            slice_location = float(np.dot(position, normal))
            return (0, round(slice_location, 4), fallback_instance)
        except Exception:
            pass
    return (1, 0.0, fallback_instance)


def build_triplet_image(
    uint8_list: list[np.ndarray],
    target_idx: int,
    step: int,
    tile_size: int = 512,
    font=None,
) -> Image.Image:
    """Builds a horizontal [PREV | TARGET | NEXT] triplet from 8-bit series frames."""
    total = len(uint8_list)
    idx_prev = max(0, target_idx - step)
    idx_curr = max(0, min(total - 1, target_idx))
    idx_next = min(total - 1, target_idx + step)

    indices = [idx_prev, idx_curr, idx_next]
    labels = [
        f"PREV: f{idx_prev + 1:03d} ({idx_prev + 1}/{total})",
        f"TARGET: f{idx_curr + 1:03d} ({idx_curr + 1}/{total})",
        f"NEXT: f{idx_next + 1:03d} ({idx_next + 1}/{total})",
    ]

    divider_px = 4
    header_px = 34
    canvas_w = tile_size * 3 + divider_px * 2
    canvas_h = tile_size + header_px

    canvas = Image.new("L", (canvas_w, canvas_h), color=0)
    draw = ImageDraw.Draw(canvas)
    active_font = font or get_font(20)

    for i, (idx, label) in enumerate(zip(indices, labels)):
        x_offset = i * (tile_size + divider_px)
        tile = Image.fromarray(uint8_list[idx]).resize(
            (tile_size, tile_size),
            Image.Resampling.LANCZOS,
        )
        canvas.paste(tile, (x_offset, header_px))

        header_bg = 65 if i == 1 else 25
        draw.rectangle(
            [x_offset, 0, x_offset + tile_size - 1, header_px - 1],
            fill=header_bg,
        )
        draw.text((x_offset + 10, 6), label, fill=255, font=active_font)

        if i < 2:
            div_x = x_offset + tile_size
            draw.rectangle(
                [div_x, 0, div_x + divider_px - 1, canvas_h - 1],
                fill=220,
            )

    return canvas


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
                sort_key = _spatial_sort_key(dataset, instance)
                series_items[(uid, series_folder, description)].append(
                    (sort_key, path)
                )
            except Exception:
                continue

    grid_font = get_font(28)
    triplet_font = get_font(20)
    tile_size = int(config.get("triplet_tile_size", 512))

    for (uid, series_folder, description), items in sorted(series_items.items()):
        items.sort(key=lambda pair: pair[0])
        frames = []
        slice_thickness = None
        pixel_spacing = None
        detected_plane = "Unknown"
        detected_sequence = "Unknown"
        tr_val = None
        te_val = None

        for _, path in items:
            dataset = pydicom.dcmread(path, force=True)
            if detected_plane == "Unknown":
                detected_plane = _detect_anatomical_plane(dataset)
            if detected_sequence == "Unknown":
                detected_sequence = _detect_pulse_sequence(dataset, description)
            if tr_val is None and hasattr(dataset, "RepetitionTime"):
                try:
                    tr_val = round(float(dataset.RepetitionTime), 1)
                except Exception:
                    pass
            if te_val is None and hasattr(dataset, "EchoTime"):
                try:
                    te_val = round(float(dataset.EchoTime), 1)
                except Exception:
                    pass
            if slice_thickness is None and hasattr(dataset, "SliceThickness"):
                try:
                    slice_thickness = float(dataset.SliceThickness)
                except Exception:
                    pass
            if pixel_spacing is None and hasattr(dataset, "PixelSpacing"):
                try:
                    pixel_spacing = [round(float(v), 3) for v in dataset.PixelSpacing[:2]]
                except Exception:
                    pass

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
                Image.Resampling.LANCZOS,
            )
            row, column = divmod(index, columns)
            x, y = column * cell, row * cell
            grid.paste(tile, (x, y))
            label = f"f{index + 1:02d}"
            draw.text((x + 7, y + 5), label, fill=0, font=grid_font)
            draw.text((x + 6, y + 4), label, fill=255, font=grid_font)

        grid_path = os.path.join(output_dir, f"grid_{series_name}.png")
        grid.convert("RGB").save(grid_path, format="PNG")

        count = len(uint8_list)
        margin = int(config.get("edge_margin_slices", 2))
        depths = config.get(
            "slice_depths",
            [0.15, 0.27, 0.39, 0.50, 0.61, 0.73, 0.85],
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

        step = max(1, round(count * 0.05))
        recommended_triplets = []

        for one_based_idx in recommended_indices:
            zero_based_idx = one_based_idx - 1
            triplet_filename = f"triplet_f{one_based_idx:03d}.png"
            triplet_path = os.path.join(series_dir, triplet_filename)
            triplet_img = build_triplet_image(
                uint8_list=uint8_list,
                target_idx=zero_based_idx,
                step=step,
                tile_size=tile_size,
                font=triplet_font,
            )
            triplet_img.save(triplet_path, format="PNG")
            recommended_triplets.append(triplet_filename)

        study_info["series"][series_name] = {
            "plane": detected_plane,
            "sequence": detected_sequence,
            "tr_ms": tr_val,
            "te_ms": te_val,
            "total_slices": count,
            "triplet_step": step,
            "slice_thickness_mm": slice_thickness,
            "pixel_spacing_mm": pixel_spacing,
            "recommended_slices": recommended_triplets,
        }

        height, width = uint8_list[0].shape
        print(
            f"[OK] {series_name} [{detected_plane} | {detected_sequence}]: {count} slices ({width}x{height} px, step={step}) "
            f"| triplets ({len(recommended_triplets)}): "
            f"{recommended_triplets}"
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
