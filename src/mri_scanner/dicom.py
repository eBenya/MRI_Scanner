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
    "cross_reference_lines": True,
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


def _compute_slice_geometry(dataset: pydicom.Dataset) -> dict | None:
    """Extracts 3D plane basis vectors and position from a single DICOM dataset."""
    orient = getattr(dataset, "ImageOrientationPatient", None)
    pos = getattr(dataset, "ImagePositionPatient", None)
    if orient is None or pos is None or len(orient) < 6 or len(pos) < 3:
        return None
    try:
        row_cos = np.array([float(orient[0]), float(orient[1]), float(orient[2])], dtype=np.float64)
        col_cos = np.array([float(orient[3]), float(orient[4]), float(orient[5])], dtype=np.float64)
        normal = np.cross(row_cos, col_cos)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-9:
            return None
        normal = normal / norm_len
        origin = np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=np.float64)
        slice_loc = float(np.dot(origin, normal))
        return {
            "orientation_cosines": [round(float(x), 6) for x in list(row_cos) + list(col_cos)],
            "normal": [round(float(x), 6) for x in normal],
            "origin_mm": [round(float(x), 4) for x in origin],
            "slice_pos_mm": round(slice_loc, 4),
        }
    except Exception:
        return None

def find_nearest_intersecting_slice(
    src_geom: dict,
    src_slice_idx: int,
    dst_geom: dict,
) -> int | None:
    if not src_geom or not dst_geom:
        return None
    src_origins = src_geom.get("slice_origins_mm") or []
    dst_origins = dst_geom.get("slice_origins_mm") or []
    if not (0 <= src_slice_idx < len(src_origins)) or not dst_origins:
        return None
    if not src_geom.get("orientation_cosines") or not dst_geom.get("orientation_cosines"):
        return None

    r1 = np.array(src_geom["orientation_cosines"][:3], dtype=np.float64)
    c1 = np.array(src_geom["orientation_cosines"][3:6], dtype=np.float64)
    spacing1 = src_geom.get("pixel_spacing_mm") or [1.0, 1.0]
    shape1 = src_geom.get("matrix_shape") or [1, 1]
    p1 = np.array(src_origins[src_slice_idx], dtype=np.float64)
    src_center = (
        p1
        + r1 * (float(shape1[1]) * float(spacing1[1]) * 0.5)
        + c1 * (float(shape1[0]) * float(spacing1[0]) * 0.5)
    )

    r2 = np.array(dst_geom["orientation_cosines"][:3], dtype=np.float64)
    c2 = np.array(dst_geom["orientation_cosines"][3:6], dtype=np.float64)
    n2 = np.cross(r2, c2)
    n2_norm = float(np.linalg.norm(n2))
    if n2_norm < 1e-9:
        return None
    n2 /= n2_norm

    spacing2 = dst_geom.get("pixel_spacing_mm") or [1.0, 1.0]
    shape2 = dst_geom.get("matrix_shape") or [1, 1]
    dst_count = len(dst_origins)
    dst_mid = 0.5 * (dst_count - 1)

    best_idx = None
    best_key = None
    fallback_idx = None
    fallback_dist = float("inf")

    for idx, dst_origin_raw in enumerate(dst_origins):
        p2 = np.array(dst_origin_raw, dtype=np.float64)
        dst_center = (
            p2
            + r2 * (float(shape2[1]) * float(spacing2[1]) * 0.5)
            + c2 * (float(shape2[0]) * float(spacing2[0]) * 0.5)
        )
        plane_dist = abs(float(np.dot(src_center - dst_center, n2)))
        if plane_dist < fallback_dist:
            fallback_dist = plane_dist
            fallback_idx = idx

        seg = compute_cross_reference_segment(src_geom, src_slice_idx, dst_geom, idx)
        if seg is None:
            continue

        (u0, v0), (u1, v1) = seg
        u0c = max(0.0, min(1.0, float(u0)))
        v0c = max(0.0, min(1.0, float(v0)))
        u1c = max(0.0, min(1.0, float(u1)))
        v1c = max(0.0, min(1.0, float(v1)))
        seg_len = float(np.hypot(u1c - u0c, v1c - v0c))
        if seg_len < 0.05:
            continue

        # Continuous distance from dst slice plane to src_center, with a tiny tie-breaker
        # for identical distances (no buckets, no edge-flipping).
        key = (plane_dist, -seg_len, abs(idx - dst_mid) * 1e-3)
        if best_key is None or key < best_key:
            best_key = key
            best_idx = idx

    return best_idx if best_idx is not None else fallback_idx

def compute_cross_reference_segment(
    src_geom: dict,
    src_slice_idx: int,
    dst_geom: dict,
    dst_slice_idx: int,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """
    Computes the line segment ((u0, v0), (u1, v1)) in normalized [0..1] image coordinates
    on src_slice_idx of src_geom where the plane of dst_slice_idx of dst_geom intersects it.
    Returns None if planes are parallel, geometry is missing, or intersection is outside FOV.
    """
    if not src_geom or not dst_geom:
        return None
    if not src_geom.get("orientation_cosines") or not dst_geom.get("orientation_cosines"):
        return None

    src_origins = src_geom.get("slice_origins_mm") or []
    dst_origins = dst_geom.get("slice_origins_mm") or []
    src_pos_list = src_geom.get("slice_positions_mm") or []
    dst_pos_list = dst_geom.get("slice_positions_mm") or []

    if src_origins and 0 <= src_slice_idx < len(src_origins):
        p1 = np.array(src_origins[src_slice_idx], dtype=np.float64)
        origin = p1
    elif 0 <= src_slice_idx < len(src_pos_list) and src_geom.get("origin_mm"):
        n1_tmp = np.array(src_geom["normal"], dtype=np.float64)
        origin = np.array(src_geom["origin_mm"], dtype=np.float64)
        p1 = n1_tmp * float(src_pos_list[src_slice_idx])
    else:
        return None

    if dst_origins and 0 <= dst_slice_idx < len(dst_origins):
        p2 = np.array(dst_origins[dst_slice_idx], dtype=np.float64)
    elif 0 <= dst_slice_idx < len(dst_pos_list) and dst_geom.get("normal"):
        n2_tmp = np.array(dst_geom["normal"], dtype=np.float64)
        p2 = n2_tmp * float(dst_pos_list[dst_slice_idx])
    else:
        return None

    r1 = np.array(src_geom["orientation_cosines"][:3], dtype=np.float64)
    c1 = np.array(src_geom["orientation_cosines"][3:6], dtype=np.float64)
    n1 = np.cross(r1, c1)
    n1_len = float(np.linalg.norm(n1))
    if n1_len < 1e-9:
        return None
    n1 /= n1_len

    r2 = np.array(dst_geom["orientation_cosines"][:3], dtype=np.float64)
    c2 = np.array(dst_geom["orientation_cosines"][3:6], dtype=np.float64)
    n2 = np.cross(r2, c2)
    n2_len = float(np.linalg.norm(n2))
    if n2_len < 1e-9:
        return None
    n2 /= n2_len

    direction = np.cross(n1, n2)
    dir_norm = float(np.linalg.norm(direction))
    if dir_norm < 1e-6:
        return None  # Parallel planes

    a_mat = np.vstack([n1, n2, direction])
    b_vec = np.array([float(np.dot(n1, p1)), float(np.dot(n2, p2)), 0.0], dtype=np.float64)
    try:
        p0 = np.linalg.solve(a_mat, b_vec)
    except np.linalg.LinAlgError:
        return None

    matrix_shape = src_geom.get("matrix_shape")
    spacing = src_geom.get("pixel_spacing_mm")
    if not matrix_shape or len(matrix_shape) < 2 or not spacing or len(spacing) < 2:
        return None
    rows, cols = int(matrix_shape[0]), int(matrix_shape[1])
    if rows <= 0 or cols <= 0 or spacing[0] <= 0 or spacing[1] <= 0:
        return None

    width_mm = cols * float(spacing[1])
    height_mm = rows * float(spacing[0])

    u0 = float(np.dot(p0 - origin, r1) / width_mm)
    v0 = float(np.dot(p0 - origin, c1) / height_mm)
    du = float(np.dot(direction, r1) / width_mm)
    dv = float(np.dot(direction, c1) / height_mm)

    # Liang-Barsky clipping to [0, 1] x [0, 1]
    t0, t1 = -1e9, 1e9
    for p_k, q_k in [(-du, u0), (du, 1.0 - u0), (-dv, v0), (dv, 1.0 - v0)]:
        if abs(p_k) < 1e-9:
            if q_k < 0:
                return None
        else:
            r_k = q_k / p_k
            if p_k < 0:
                t0 = max(t0, r_k)
            else:
                t1 = min(t1, r_k)
    if t0 > t1:
        return None

    return (
        (round(u0 + t0 * du, 4), round(v0 + t0 * dv, 4)),
        (round(u0 + t1 * du, 4), round(v0 + t1 * dv, 4)),
    )


def build_triplet_image(
    uint8_list: list[np.ndarray],
    target_idx: int,
    step: int,
    tile_size: int = 512,
    font=None,
    target_overlays: list[dict] | None = None,
) -> Image.Image:
    """
    Builds a horizontal [PREV | TARGET | NEXT] triplet from 8-bit series frames.
    Optional target_overlays: list of {"p0": (u0, v0), "p1": (u1, v1), "label": str}
    drawn exclusively on the CENTER TARGET panel without altering canvas dimensions.
    """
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
    label_font = get_font(13)

    for i, (idx, label) in enumerate(zip(indices, labels)):
        x_offset = i * (tile_size + divider_px)
        tile = Image.fromarray(uint8_list[idx]).resize(
            (tile_size, tile_size),
            Image.Resampling.LANCZOS,
        )
        canvas.paste(tile, (x_offset, header_px))

        if i == 1 and target_overlays:
            for ov in target_overlays:
                (u0, v0), (u1, v1) = ov["p0"], ov["p1"]
                x0 = x_offset + max(0.0, min(1.0, float(u0))) * (tile_size - 1)
                y0 = header_px + max(0.0, min(1.0, float(v0))) * (tile_size - 1)
                x1 = x_offset + max(0.0, min(1.0, float(u1))) * (tile_size - 1)
                y1 = header_px + max(0.0, min(1.0, float(v1))) * (tile_size - 1)
                draw.line([(x0, y0), (x1, y1)], fill=0, width=3)
                draw.line([(x0, y0), (x1, y1)], fill=235, width=1)
                ov_label = ov.get("label", "")
                if ov_label:
                    # Place label inside panel with safe padding from all 4 edges
                    lx = min(x_offset + tile_size - 78, max(x_offset + 6, int(x0 + 6)))
                    ly = min(header_px + tile_size - 24, max(header_px + 6, int(y0 + 4)))
                    draw.text((lx + 1, ly + 1), ov_label, fill=0, font=label_font)
                    draw.text((lx, ly), ov_label, fill=255, font=label_font)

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
    enable_xref = bool(config.get("cross_reference_lines", True))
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
        "schema_version": 2,
        "cross_reference_enabled": enable_xref,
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

    prepared_series = {}
    for (uid, series_folder, description), items in sorted(series_items.items()):
        items.sort(key=lambda pair: pair[0])
        frames = []
        slice_thickness = None
        pixel_spacing = None
        tr_ms = None
        te_ms = None
        detected_plane = "Unknown"
        detected_sequence = "Unknown"
        orientation_cosines = None
        normal = None
        slice_origins_mm = []
        slice_positions_mm = []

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

            geom = _compute_slice_geometry(dataset)
            if geom is not None:
                if orientation_cosines is None:
                    orientation_cosines = geom["orientation_cosines"]
                    normal = geom["normal"]
                slice_origins_mm.append(geom["origin_mm"])
                slice_positions_mm.append(geom["slice_pos_mm"])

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
            slice_path = os.path.join(series_dir, f"f{index + 1:03d}.png")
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

        height, width = uint8_list[0].shape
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

        geometry = {
            "orientation_cosines": orientation_cosines,
            "normal": normal,
            "origin_mm": slice_origins_mm[0] if slice_origins_mm else None,
            "slice_origins_mm": slice_origins_mm,
            "slice_positions_mm": slice_positions_mm,
            "pixel_spacing_mm": pixel_spacing,
            "slice_thickness_mm": slice_thickness,
            "matrix_shape": [height, width],
        }

        prepared_series[series_name] = {
            "series_dir": series_dir,
            "uint8_list": uint8_list,
            "plane": detected_plane,
            "sequence": detected_sequence,
            "tr_ms": tr_ms,
            "te_ms": te_ms,
            "total_slices": count,
            "triplet_step": step,
            "slice_thickness_mm": slice_thickness,
            "pixel_spacing_mm": pixel_spacing,
            "recommended_indices": recommended_indices,
            "geometry": geometry,
        }

    for series_name, data in prepared_series.items():
        recommended_triplets = []
        cross_references = {}
        src_geom = data["geometry"]
        src_plane = data["plane"]

        for one_based_idx in data["recommended_indices"]:
            zero_based_idx = one_based_idx - 1
            triplet_filename = f"triplet_f{one_based_idx:03d}.png"
            triplet_path = os.path.join(data["series_dir"], triplet_filename)

            overlays = []
            anchors = []
            if enable_xref:
                for dst_name, dst_data in prepared_series.items():
                    if dst_name == series_name:
                        continue
                    dst_plane = dst_data["plane"]
                    dst_count = dst_data["total_slices"]
                    ref_idx = find_nearest_intersecting_slice(
                        src_geom=src_geom,
                        src_slice_idx=zero_based_idx,
                        dst_geom=dst_data["geometry"],
                    )
                    if ref_idx is None:
                        ref_idx = dst_count // 2
                    seg = compute_cross_reference_segment(
                        src_geom=src_geom,
                        src_slice_idx=zero_based_idx,
                        dst_geom=dst_data["geometry"],
                        dst_slice_idx=ref_idx,
                    )
                    if seg is not None:
                        (u0, v0), (u1, v1) = seg
                        p0 = (max(0.0, min(1.0, float(u0))), max(0.0, min(1.0, float(v0))))
                        p1 = (max(0.0, min(1.0, float(u1))), max(0.0, min(1.0, float(v1))))
                        chord = min(1.0, float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))
                        short_plane = dst_plane.replace("Oblique ", "Obl-")[:3].upper()
                        label = f"{short_plane} f{ref_idx + 1:02d}"
                        overlays.append({"p0": p0, "p1": p1, "label": label})

                        span_info = compute_intersecting_slice_span(
                            src_geom=src_geom,
                            src_slice_idx=zero_based_idx,
                            dst_geom=dst_data["geometry"],
                        )
                        anchor = {
                            "target_series": dst_name,
                            "target_plane": dst_plane,
                            "ref_slice": f"f{ref_idx + 1:03d}",
                            "approx_depth": round((ref_idx + 1) / dst_count, 2),
                            "intersection_chord_norm": round(chord, 4),
                        }
                        if span_info is not None:
                            slice_range, span_norm = span_info
                            anchor["intersecting_slice_range"] = slice_range
                            anchor["span_norm"] = span_norm
                        anchors.append(anchor)

            triplet_img = build_triplet_image(
                uint8_list=data["uint8_list"],
                target_idx=zero_based_idx,
                step=data["triplet_step"],
                tile_size=tile_size,
                font=triplet_font,
                target_overlays=overlays if overlays else None,
            )
            triplet_img.save(triplet_path, format="PNG")
            recommended_triplets.append(triplet_filename)
            cross_references[triplet_filename] = anchors

        study_info["series"][series_name] = {
            "plane": data["plane"],
            "sequence": data["sequence"],
            "tr_ms": data["tr_ms"],
            "te_ms": data["te_ms"],
            "total_slices": data["total_slices"],
            "triplet_step": data["triplet_step"],
            "slice_thickness_mm": data["slice_thickness_mm"],
            "pixel_spacing_mm": data["pixel_spacing_mm"],
            "recommended_slices": recommended_triplets,
            "geometry": {
                "orientation_cosines": src_geom["orientation_cosines"],
                "normal": src_geom["normal"],
                "origin_mm": src_geom["origin_mm"],
                "slice_positions_mm": src_geom["slice_positions_mm"],
                "pixel_spacing_mm": src_geom["pixel_spacing_mm"],
                "slice_thickness_mm": src_geom["slice_thickness_mm"],
                "matrix_shape": src_geom["matrix_shape"],
            },
            "cross_references": cross_references,
        }

        h, w = data["geometry"]["matrix_shape"]
        print(
            f"[OK] {series_name} [{src_plane} | {data['sequence']}]: "
            f"{data['total_slices']} slices ({w}x{h} px, step={data['triplet_step']}) "
            f"| triplets ({len(recommended_triplets)}): {recommended_triplets}"
        )

    with open(meta_path, "w", encoding="utf-8") as meta_file:
        json.dump(study_info, meta_file, ensure_ascii=False, indent=2)
    print(f"[META SAVED] {meta_path}")

def compute_intersecting_slice_span(
    src_geom: dict,
    src_slice_idx: int,
    dst_geom: dict,
    min_chord_norm: float = 0.05,
) -> tuple[list[str], float] | None:
    """
    Returns (slice_names, span_norm) for all dst slices whose plane intersects
    src_slice_idx inside the normalized [0, 1] FOV with chord length >= min_chord_norm.
    """
    dst_origins = (dst_geom or {}).get("slice_origins_mm") or []
    dst_count = len(dst_origins)
    if dst_count == 0:
        return None

    hit_indices: list[int] = []
    for idx in range(dst_count):
        seg = compute_cross_reference_segment(src_geom, src_slice_idx, dst_geom, idx)
        if seg is None:
            continue
        (u0, v0), (u1, v1) = seg
        p0 = (max(0.0, min(1.0, float(u0))), max(0.0, min(1.0, float(v0))))
        p1 = (max(0.0, min(1.0, float(u1))), max(0.0, min(1.0, float(v1))))
        chord = min(1.0, float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))
        if chord >= min_chord_norm:
            hit_indices.append(idx)

    if not hit_indices:
        return None

    first_idx, last_idx = hit_indices[0], hit_indices[-1]
    slice_range = [f"f{first_idx + 1:03d}", f"f{last_idx + 1:03d}"]
    span_norm = round((last_idx - first_idx + 1) / dst_count, 2)
    return slice_range, span_norm


def main(argv: list[str] | None = None, script_dir: str | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    directory = script_dir or os.path.dirname(os.path.abspath(__file__))
    config = load_config(DEFAULT_CONFIG, directory)
    force_reset = "--force" in arguments
    anonymize = "--anonymize" in arguments
    filtered_args = [arg for arg in arguments if arg not in ("--force", "--anonymize")]
    study_dir = os.path.abspath(filtered_args[0] if filtered_args else ".")
    extract(study_dir, config, force_reset, anonymize=anonymize)