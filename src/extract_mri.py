import os
import sys
import json
import shutil
from collections import defaultdict
import numpy as np
import pydicom
from PIL import Image, ImageDraw, ImageFont

def load_config():
    cfg = {
        "workspace_dir": "_agent_workspace",
        "slice_depths": [0.20, 0.35, 0.50, 0.65, 0.80],
        "edge_margin_slices": 2,
    }
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "mri_config.json"),
        os.path.join(os.path.expanduser("~"), ".config", "opencode", "mri_config.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as cf:
                cfg.update(json.load(cf))
            break
    return cfg

CONFIG = load_config()
FORCE_RESET = "--force" in sys.argv
args = [a for a in sys.argv[1:] if a != "--force"]

STUDY_DIR = os.path.abspath(args[0] if args else ".")
WORKSPACE_DIR = os.path.join(STUDY_DIR, CONFIG["workspace_dir"])
OUT_DIR = os.path.join(WORKSPACE_DIR, "renders")
REPORTS_DIR = os.path.join(WORKSPACE_DIR, "reports")
META_PATH = os.path.join(WORKSPACE_DIR, "study_meta.json")

if FORCE_RESET and os.path.exists(REPORTS_DIR):
    shutil.rmtree(REPORTS_DIR)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

def get_font(size=28):
    paths = (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    for p in paths:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def to_u8(arr, lo, hi):
    if hi <= lo:
        hi = lo + 1.0
    scaled = (arr.astype(np.float32) - lo) / (hi - lo) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)

series_items = defaultdict(list)
study_info = {
    "study_folder": os.path.basename(STUDY_DIR),
    "parent_folder": os.path.basename(os.path.dirname(STUDY_DIR)),
    "body_part": "",
    "study_description": "",
    "protocol_names": [],
    "slice_depths_used": CONFIG["slice_depths"],
    "series": {}
}

for root, _, files in os.walk(STUDY_DIR):
    if CONFIG["workspace_dir"] in root:
        continue
    for fn in sorted(files):
        _, ext = os.path.splitext(fn)
        if ext.lower() in (".exe", ".inf", ".jpg", ".jpeg", ".png", ".md", ".py", ".json", ".txt") or fn == "DICOMDIR":
            continue
        p = os.path.join(root, fn)
        try:
            ds = pydicom.dcmread(p, force=True)
            if getattr(ds, "Modality", None) != "MR" or not hasattr(ds, "pixel_array"):
                continue

            if not study_info["body_part"]:
                bp = str(getattr(ds, "BodyPartExamined", "")).strip()
                if bp:
                    study_info["body_part"] = bp
            if not study_info["study_description"]:
                sd = str(getattr(ds, "StudyDescription", "")).strip()
                if sd:
                    study_info["study_description"] = sd
            pn = str(getattr(ds, "ProtocolName", "")).strip()
            if pn and pn not in study_info["protocol_names"]:
                study_info["protocol_names"].append(pn)

            uid = str(getattr(ds, "SeriesInstanceUID", os.path.dirname(p)))
            raw_desc = str(getattr(ds, "SeriesDescription", "series"))
            desc = "".join(c if c.isalnum() or c in "-_" else "_" for c in raw_desc).strip("_") or "series"
            se_folder = os.path.basename(os.path.dirname(p))
            inst = int(getattr(ds, "InstanceNumber", 0))
            series_items[(uid, se_folder, desc)].append((inst, p))
        except Exception:
            continue

font = get_font(28)

for (uid, se_folder, desc), items in sorted(series_items.items()):
    items.sort(key=lambda pair: pair[0])
    frames = []
    for _, p in items:
        ds = pydicom.dcmread(p, force=True)
        px = np.asarray(ds.pixel_array, dtype=np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        px = px * slope + intercept
        if px.ndim == 2:
            frames.append(px)
        elif px.ndim == 3:
            for f in px:
                frames.append(f)

    if len(frames) < 6 or any(k in desc.lower() for k in ("scout", "localizer", "survey", "3plane", "loc", "calib")):
        print(f"[SKIP] {se_folder}_{desc}: {len(frames)} frames (scout/localizer)")
        continue

    stack = np.stack(frames, axis=0)
    lo, hi = float(np.percentile(stack, 0.5)), float(np.percentile(stack, 99.75))
    u8_list = [to_u8(f, lo, hi) for f in stack]

    series_name = f"{se_folder}_{desc}"
    se_dir = os.path.join(OUT_DIR, series_name)
    os.makedirs(se_dir, exist_ok=True)

    cols = min(6, len(u8_list))
    rows = (len(u8_list) + cols - 1) // cols
    cell = 320
    grid = Image.new("L", (cols * cell, rows * cell), 0)
    draw = ImageDraw.Draw(grid)

    for i, u8 in enumerate(u8_list):
        slice_path = os.path.join(se_dir, f"f{i + 1:03d}.png")
        Image.fromarray(u8).save(slice_path, format="PNG")

        tile = Image.fromarray(u8).resize((cell, cell), Image.LANCZOS)
        r, c = divmod(i, cols)
        x, y = c * cell, r * cell
        grid.paste(tile, (x, y))
        label = f"f{i + 1:02d}"
        draw.text((x + 7, y + 5), label, fill=0, font=font)
        draw.text((x + 6, y + 4), label, fill=255, font=font)

    grid_path = os.path.join(OUT_DIR, f"grid_{series_name}.png")
    grid.convert("RGB").save(grid_path, format="PNG")

    n = len(u8_list)
    margin = int(CONFIG.get("edge_margin_slices", 2))
    depths = CONFIG.get("slice_depths", [0.20, 0.35, 0.50, 0.65, 0.80])

    min_idx = min(n, margin + 1)
    max_idx = max(1, n - margin)

    rec_indices = sorted(set(
        max(min_idx, min(max_idx, int(round(n * float(d)))))
        for d in depths
    ))
    rec_files = [f"f{idx:03d}.png" for idx in rec_indices]

    study_info["series"][series_name] = {
        "total_slices": n,
        "recommended_slices": rec_files
    }

    h, w = u8_list[0].shape
    print(f"[OK] {series_name}: {n} slices ({w}x{h} px) | recommended ({len(rec_files)}): {rec_files}")

with open(META_PATH, "w", encoding="utf-8") as mf:
    json.dump(study_info, mf, ensure_ascii=False, indent=2)
print(f"[META SAVED] {META_PATH}")
