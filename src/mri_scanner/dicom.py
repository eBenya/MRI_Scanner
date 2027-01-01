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
    "anonymize": False,
}

PHI_TAGS = (
    "PatientName",
    "PatientID",
    "IssuerOfPatientID",
    "PatientBirthDate",
    "PatientBirthTime",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "OtherPatientIDs",
    "OtherPatientNames",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "InstitutionName",
    "InstitutionAddress",
    "AccessionNumber",
)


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


def _strip_phi_from_dataset(dataset: pydicom.Dataset) -> None:
    """Removes patient and institution identifying tags from an in-memory DICOM dataset."""
    for tag_name in PHI_TAGS:
        if hasattr(dataset, tag_name):
            try:
                delattr(dataset, tag_name)
            except Exception:
                setattr(dataset, tag_name, "")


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
            plane_map = {0: "Sagittal", 1: "Coronal", 2: "Axial"}
            primary_plane = plane_map[max_idx]
            if abs_normal[max_idx] < 0.85:
                return f"Oblique {primary_plane}"
            return primary_plane
        except Exception:
            pass
    return "Unknown"


def _detect_pulse_sequence(dataset: pydicom.Dataset, series_description: str = "") -> str:
    """Determines MRI pulse sequence / weighting (T1, T2, PD-FS, STIR, FLAIR, DWI, GRE) from DICOM tags & timings."""
    raw_seq = getattr(dataset, "ScanningSequence", "")
    if isinstance(raw_seq, (list, tuple, pydicom.multival.MultiValue)):
        seq_tokens = {str(x).strip().upper() for x in raw_seq}
    else:
        seq_tokens = {str(raw_seq).strip().upper()} if raw_seq else set()

    raw_var = getattr(dataset, "SequenceVariant", "")
    if isinstance(raw_var, (list, tuple, pydicom.multival.MultiValue)):
        var_tokens = {str(x).strip().upper() for x in raw_var}
    else:
        var_tokens = {str(raw_var).strip().upper()} if raw_var else set()

    raw_opts = getattr(dataset, "ScanOptions", "")
    if isinstance(raw_opts, (list, tuple, pydicom.multival.MultiValue)):
        opt_tokens = {str(x).strip().upper() for x in raw_opts}
    else:
        opt_tokens = {str(raw_opts).strip().upper()} if raw_opts else set()

    raw_img_type = getattr(dataset, "ImageType", [])
    img_type_str = " ".join(str(x).upper() for x in raw_img_type) if raw_img_type else ""

    desc_lower = f"{series_description} {getattr(dataset, 'ProtocolName', '')}".lower()

    def _get_float(tag_name: str) -> float | None:
        val = getattr(dataset, tag_name, None)
        if val is None or val == "":
            return None
        try:
            if isinstance(val, (list, tuple, pydicom.multival.MultiValue)):
                return float(val[0])
            return float(val)
        except Exception:
            return None

    tr = _get_float("RepetitionTime")
    te = _get_float("EchoTime")
    ti = _get_float("InversionTime")

    has_fs = (
        any(tok in opt_tokens for tok in ("FS", "FAT", "FATSAT", "SPAIR", "SPIR"))
        or any(k in desc_lower for k in ("_fs", "fs_", "fatsat", "fat_sat", "spair", "spir"))
    )
    contrast = str(getattr(dataset, "ContrastBolusAgent", "")).strip()
    has_contrast = bool(contrast) or any(
        k in desc_lower for k in ("+c", "_c_", "gad", "contrast", "kontrast")
    )

    base_seq = None

    if "EP" in seq_tokens or any(k in desc_lower for k in ("dwi", "diff", "adc", "trace")):
        base_seq = "ADC" if "adc" in desc_lower or "ADC" in img_type_str else "DWI"
    elif "IR" in seq_tokens or ti is not None or any(k in desc_lower for k in ("stir", "flair")):
        if "stir" in desc_lower or (ti is not None and 80.0 <= ti <= 260.0):
            base_seq = "STIR"
            has_fs = False
        elif "flair" in desc_lower or (ti is not None and ti >= 1500.0):
            base_seq = "T2-FLAIR" if (te is None or te >= 60.0) else "T1-FLAIR"
        else:
            base_seq = "T1-IR"
    elif "GR" in seq_tokens or any(k in desc_lower for k in ("gre", "ffe", "flash", "vibe", "swi", "tof")):
        if "swi" in desc_lower:
            base_seq = "SWI"
        elif "tof" in desc_lower:
            base_seq = "TOF-MRA"
        elif te is not None and te >= 15.0:
            base_seq = "T2* GRE"
        else:
            base_seq = "T1 GRE"
    elif "SE" in seq_tokens or (tr is not None and te is not None):
        if tr is not None and te is not None:
            if tr < 1000.0 and te < 40.0:
                base_seq = "T1"
            elif tr >= 2000.0 and te >= 65.0:
                base_seq = "T2"
            elif tr >= 1500.0 and te < 55.0:
                base_seq = "PD"
            else:
                base_seq = "T2" if te >= 60.0 else "T1"

    if base_seq is None:
        if "pd" in desc_lower:
            base_seq = "PD"
        elif "t2" in desc_lower:
            base_seq = "T2"
        elif "t1" in desc_lower:
            base_seq = "T1"
        else:
            base_seq = "Unknown"

    result = base_seq
    if has_fs and base_seq not in ("Unknown", "STIR", "DWI", "ADC", "SWI", "TOF-MRA") and not result.endswith("-FS"):
        result = f"{result}-FS"
    if has_contrast and base_seq not in ("Unknown", "DWI", "ADC") and not result.endswith("+C"):
        result = f"{result}+C"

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


def extract(study_dir: str, config: dict, force_reset: bool, anonymize: bool = False) -> None:
    is_anonymized = bool(anonymize or config.get("anonymize", False))
    workspace_dir = os.path.join(study_dir, config["workspace_dir"])
    output_dir = os.path.join(workspace_dir, "renders")
    reports_dir = os.path.join(workspace_dir, "reports")
    meta_path = os.path.join(workspace_dir, "study_meta.json")

    if force_reset and os.path.exists(reports_dir):
        shutil.rmtree(reports_dir)
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    if is_anonymized:
        print("[ANONYMIZE] PHI scrubbing enabled: folder names and patient DICOM tags stripped.")

    series_items = defaultdict(list)
    study_info = {
        "anonymized": is_anonymized,
        "study_folder": "ANONYMIZED_STUDY" if is_anonymized else os.path.basename(study_dir),
        "parent_folder": "" if is_anonymized else os.path.basename(os.path.dirname(study_dir)),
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

                if is_anonymized:
                    _strip_phi_from_dataset(dataset)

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
        tr_ms = None
        te_ms = None
        detected_plane = "Unknown"
        detected_sequence = "Unknown"

        for _, path in items:
            dataset = pydicom.dcmread(path, force=True)
            if is_anonymized:
                _strip_phi_from_dataset(dataset)
            if detected_plane == "Unknown":
                detected_plane = _detect_anatomical_plane(dataset)
            if detected_sequence == "Unknown":
                detected_sequence = _detect_pulse_sequence(dataset, description)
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
            if tr_ms is None and hasattr(dataset, "RepetitionTime"):
                try:
                    tr_ms = round(float(dataset.RepetitionTime), 1)
                except Exception:
                    pass
            if te_ms is None and hasattr(dataset, "EchoTime"):
                try:
                    te_ms = round(float(dataset.EchoTime), 1)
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
            "tr_ms": tr_ms,
            "te_ms": te_ms,
            "total_slices": count,
            "triplet_step": step,
            "slice_thickness_mm": slice_thickness,
            "pixel_spacing_mm": pixel_spacing,
            "recommended_slices": recommended_triplets,
        }

        height, width = uint8_list[0].shape
        print(
            f"[OK] {series_name} [{detected_plane} | {detected_sequence}]: "
            f"{count} slices ({width}x{height} px, step={step}) "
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
    anonymize = "--anonymize" in arguments
    filtered_args = [arg for arg in arguments if arg not in ("--force", "--anonymize")]
    study_dir = os.path.abspath(filtered_args[0] if filtered_args else ".")
    extract(study_dir, config, force_reset, anonymize=anonymize)
