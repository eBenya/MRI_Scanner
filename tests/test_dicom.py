import json
import sys
from pathlib import Path

import math
from mri_scanner import dicom

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if not SRC_DIR.exists():
    SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mri_scanner import dicom


def _make_mr_dicom(
    filepath: Path,
    series_uid: str,
    series_desc: str,
    instance_num: int,
    position: tuple[float, float, float],
    orientation: tuple[float, float, float, float, float, float] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
    tr: float | None = 3000.0,
    te: float | None = 30.0,
    ti: float | None = None,
    scanning_seq: str = "SE",
    scan_options: str = "FS",
    contrast_agent: str = "",
    patient_name: str = "Ivanov^Ivan",
    patient_id: str = "123456",
    rows: int = 32,
    cols: int = 32,
    pixel_val: int = 100,
) -> Path:
    file_meta = pydicom.Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(filepath), {}, file_meta=file_meta, preamble=b"\0" * 128)
    ds.Modality = "MR"
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.PatientBirthDate = "19850515"
    ds.BodyPartExamined = "KNEE"
    ds.StudyDescription = "MRI Right Knee"
    ds.SeriesInstanceUID = series_uid
    ds.SeriesDescription = series_desc
    ds.InstanceNumber = instance_num
    ds.ImagePositionPatient = list(position)
    ds.ImageOrientationPatient = list(orientation)
    ds.SliceThickness = 3.0
    ds.PixelSpacing = [0.5, 0.5]
    ds.ScanningSequence = scanning_seq
    if scan_options:
        ds.ScanOptions = scan_options
    if tr is not None:
        ds.RepetitionTime = tr
    if te is not None:
        ds.EchoTime = te
    if ti is not None:
        ds.InversionTime = ti
    if contrast_agent:
        ds.ContrastBolusAgent = contrast_agent

    ds.Rows = rows
    ds.Columns = cols
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0

    arr = np.full((rows, cols), pixel_val, dtype=np.uint16)
    arr[8:24, 8:24] = pixel_val + 400
    ds.PixelData = arr.tobytes()

    ds.save_as(str(filepath), enforce_file_format=True)
    return filepath


@pytest.mark.parametrize(
    "orientation,expected_plane",
    [
        ((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), "Axial"),
        ((0.0, 1.0, 0.0, 0.0, 0.0, -1.0), "Sagittal"),
        ((1.0, 0.0, 0.0, 0.0, 0.0, -1.0), "Coronal"),
        ((1.0, 0.0, 0.0, 0.0, 0.7660, 0.6428), "Oblique Axial"),
        ((1.0, 0.0, 0.0, 0.0, 0.6428, -0.7660), "Oblique Coronal"),
    ],
)
def test_detect_anatomical_plane(orientation, expected_plane):
    ds = Dataset()
    ds.ImageOrientationPatient = list(orientation)
    assert dicom._detect_anatomical_plane(ds) == expected_plane


def test_detect_anatomical_plane_missing():
    ds = Dataset()
    assert dicom._detect_anatomical_plane(ds) == "Unknown"


@pytest.mark.parametrize(
    "kwargs,desc,expected_seq",
    [
        ({"scanning_seq": "SE", "tr": 550, "te": 14, "scan_options": ""}, "t1_se_cor", "T1"),
        ({"scanning_seq": "SE", "tr": 4200, "te": 95, "scan_options": ""}, "t2_tse_sag", "T2"),
        ({"scanning_seq": "SE", "tr": 3200, "te": 28, "scan_options": "FS"}, "pd_tse_fs_tra", "PD-FS"),
        ({"scanning_seq": "IR", "tr": 4000, "te": 45, "ti": 160, "scan_options": ""}, "stir_cor", "STIR"),
        ({"scanning_seq": "IR", "tr": 8500, "te": 110, "ti": 2500, "scan_options": ""}, "t2_flair_ax", "T2-FLAIR"),
        ({"scanning_seq": "EP", "tr": 4500, "te": 85, "scan_options": ""}, "dwi_b1000", "DWI"),
        ({"scanning_seq": "GR", "tr": 600, "te": 22, "scan_options": ""}, "t2_star_gre", "T2* GRE"),
        ({"scanning_seq": "SE", "tr": 500, "te": 12, "scan_options": "FS", "contrast_agent": "Gadovist"}, "t1_fs_c", "T1-FS+C"),
        ({"scanning_seq": "", "tr": None, "te": None, "scan_options": ""}, "pd_fs_sag_320", "PD-FS"),
    ],
)
def test_detect_pulse_sequence(kwargs, desc, expected_seq):
    ds = Dataset()
    if kwargs.get("scanning_seq"):
        ds.ScanningSequence = kwargs["scanning_seq"]
    if kwargs.get("scan_options"):
        ds.ScanOptions = kwargs["scan_options"]
    if kwargs.get("tr") is not None:
        ds.RepetitionTime = kwargs["tr"]
    if kwargs.get("te") is not None:
        ds.EchoTime = kwargs["te"]
    if kwargs.get("ti") is not None:
        ds.InversionTime = kwargs["ti"]
    if kwargs.get("contrast_agent"):
        ds.ContrastBolusAgent = kwargs["contrast_agent"]

    assert dicom._detect_pulse_sequence(ds, desc) == expected_seq


def test_spatial_sort_overrides_shuffled_instance_number():
    slices = []
    for inst, z_coord in [(10, 0.0), (2, 3.0), (7, 6.0)]:
        ds = Dataset()
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.ImagePositionPatient = [0.0, 0.0, z_coord]
        slices.append((dicom._spatial_sort_key(ds, inst), z_coord))

    slices.sort(key=lambda x: x[0])
    sorted_z = [item[1] for item in slices]
    assert sorted_z == [0.0, 3.0, 6.0]


def test_build_triplet_image_dimensions():
    frames = [np.full((64, 64), i * 20, dtype=np.uint8) for i in range(10)]
    img = dicom.build_triplet_image(frames, target_idx=5, step=1, tile_size=512)
    assert img.size == (1544, 546)


def test_build_triplet_image_overlay_only_on_target():
    frames = [np.full((64, 64), 120, dtype=np.uint8) for _ in range(5)]
    base_img = dicom.build_triplet_image(frames, target_idx=2, step=1, tile_size=128)
    ov_img = dicom.build_triplet_image(
        frames,
        target_idx=2,
        step=1,
        tile_size=128,
        target_overlays=[{"p0": (0.5, 0.0), "p1": (0.5, 1.0), "label": "SAG f03"}],
    )
    assert ov_img.size == base_img.size
    a = np.asarray(base_img)
    b = np.asarray(ov_img)
    header_px = 34
    div = 4
    # PREV panel unchanged
    assert np.array_equal(a[header_px:, :128], b[header_px:, :128])
    # NEXT panel unchanged
    assert np.array_equal(a[header_px:, 128 * 2 + div * 2 :], b[header_px:, 128 * 2 + div * 2 :])
    # TARGET panel changed
    assert not np.array_equal(a[header_px:, 128 + div : 128 * 2 + div], b[header_px:, 128 + div : 128 * 2 + div])


def test_compute_cross_reference_segment_orthogonal():
    axial = {
        "orientation_cosines": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "normal": [0.0, 0.0, 1.0],
        "origin_mm": [0.0, 0.0, 0.0],
        "slice_origins_mm": [[0.0, 0.0, 10.0]],
        "slice_positions_mm": [10.0],
        "pixel_spacing_mm": [1.0, 1.0],
        "matrix_shape": [100, 100],
    }
    sagittal = {
        "orientation_cosines": [0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        "normal": [-1.0, 0.0, 0.0],
        "origin_mm": [50.0, 0.0, 0.0],
        "slice_origins_mm": [[50.0, 0.0, 100.0]],
        "slice_positions_mm": [-50.0],
        "pixel_spacing_mm": [1.0, 1.0],
        "matrix_shape": [100, 100],
    }
    seg = dicom.compute_cross_reference_segment(axial, 0, sagittal, 0)
    assert seg is not None
    (u0, v0), (u1, v1) = seg
    assert 0.0 <= u0 <= 1.0 and 0.0 <= v0 <= 1.0
    assert 0.0 <= u1 <= 1.0 and 0.0 <= v1 <= 1.0
    assert abs(u0 - 0.5) < 1e-3 and abs(u1 - 0.5) < 1e-3


def test_compute_cross_reference_segment_parallel_and_missing():
    axial = {
        "orientation_cosines": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "normal": [0.0, 0.0, 1.0],
        "origin_mm": [0.0, 0.0, 0.0],
        "slice_origins_mm": [[0.0, 0.0, 0.0]],
        "slice_positions_mm": [0.0],
        "pixel_spacing_mm": [1.0, 1.0],
        "matrix_shape": [100, 100],
    }
    assert dicom.compute_cross_reference_segment(axial, 0, axial, 0) is None
    assert dicom.compute_cross_reference_segment({}, 0, axial, 0) is None


def test_strip_phi_from_dataset():
    ds = Dataset()
    ds.PatientName = "Petrov^Petr"
    ds.PatientID = "987654"
    ds.PatientBirthDate = "19900101"
    ds.InstitutionName = "City Hospital"
    ds.BodyPartExamined = "KNEE"

    dicom._strip_phi_from_dataset(ds)

    assert "PatientName" not in ds
    assert "PatientID" not in ds
    assert "PatientBirthDate" not in ds
    assert "InstitutionName" not in ds
    assert ds.BodyPartExamined == "KNEE"


def test_extract_filters_scout_and_creates_meta(tmp_path: Path):
    study_dir = tmp_path / "PatientStudy"
    scout_dir = study_dir / "SE1_localizer"
    diag_dir = study_dir / "SE2_pd_fs_sag"
    scout_dir.mkdir(parents=True)
    diag_dir.mkdir(parents=True)

    scout_uid = generate_uid()
    for i in range(3):
        _make_mr_dicom(
            scout_dir / f"s_{i}.dcm",
            series_uid=scout_uid,
            series_desc="localizer_3plane",
            instance_num=i + 1,
            position=(0.0, 0.0, float(i * 5)),
        )

    diag_uid = generate_uid()
    sag_orient = (0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
    for i in range(12):
        _make_mr_dicom(
            diag_dir / f"d_{i}.dcm",
            series_uid=diag_uid,
            series_desc="pd_tse_fs_sag_320",
            instance_num=12 - i,
            position=(float(i * 3.0), 0.0, 0.0),
            orientation=sag_orient,
            tr=3100.0,
            te=29.0,
            scanning_seq="SE",
            scan_options="FS",
            pixel_val=100 + i * 10,
        )

    cfg = {
        "workspace_dir": "_agent_workspace",
        "slice_depths": [0.25, 0.50, 0.75],
        "edge_margin_slices": 2,
        "triplet_tile_size": 256,
    }
    dicom.extract(str(study_dir), cfg, force_reset=True)

    meta_path = study_dir / "_agent_workspace" / "study_meta.json"
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["body_part"] == "KNEE"
    assert "SE1_localizer_localizer_3plane" not in meta["series"]

    series_key = "SE2_pd_fs_sag_pd_tse_fs_sag_320"
    assert series_key in meta["series"]
    s_info = meta["series"][series_key]
    assert s_info["plane"] == "Sagittal"
    assert s_info["sequence"] == "PD-FS"
    assert s_info["total_slices"] == 12
    assert len(s_info["recommended_slices"]) == 3
    assert "geometry" in s_info
    assert "cross_references" in s_info


def test_extract_anonymize_strips_folder_context(tmp_path: Path):
    patient_folder = tmp_path / "Иванов_Иван_Иванович_1985"
    study_dir = patient_folder / "Study_01"
    diag_dir = study_dir / "SE1_t1_cor"
    diag_dir.mkdir(parents=True)

    uid = generate_uid()
    for i in range(8):
        _make_mr_dicom(
            diag_dir / f"d_{i}.dcm",
            series_uid=uid,
            series_desc="t1_se_cor",
            instance_num=i + 1,
            position=(0.0, float(i * 3.0), 0.0),
            orientation=(1.0, 0.0, 0.0, 0.0, 0.0, -1.0),
            patient_name="Ivanov^Ivan",
        )

    cfg = {
        "workspace_dir": "_agent_workspace",
        "slice_depths": [0.50],
        "edge_margin_slices": 1,
        "triplet_tile_size": 128,
    }
    dicom.extract(str(study_dir), cfg, force_reset=True, anonymize=True)

    meta = json.loads((study_dir / "_agent_workspace" / "study_meta.json").read_text(encoding="utf-8"))
    assert meta["anonymized"] is True
    assert meta["study_folder"] == "ANONYMIZED_STUDY"
    assert meta["parent_folder"] == ""
    assert "Иванов" not in json.dumps(meta, ensure_ascii=False)

def test_compute_cross_reference_segment_oblique_and_clamped():
    # Косая плоскость ~20° вокруг оси Y относительно аксиального среза
    angle = math.radians(20.0)
    r2 = [math.cos(angle), 0.0, -math.sin(angle)]
    c2 = [0.0, 1.0, 0.0]

    src_geom = {
        "orientation_cosines": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "normal": [0.0, 0.0, 1.0],
        "origin_mm": [-80.0, -80.0, 0.0],
        "slice_origins_mm": [[-80.0, -80.0, 0.0]],
        "slice_positions_mm": [0.0],
        "pixel_spacing_mm": [0.5, 0.5],
        "matrix_shape": [320, 320],
    }
    dst_geom = {
        "orientation_cosines": r2 + c2,
        "normal": [math.sin(angle), 0.0, math.cos(angle)],
        "origin_mm": [-80.0, -80.0, 0.0],
        "slice_origins_mm": [[-80.0, -80.0, 0.0]],
        "slice_positions_mm": [0.0],
        "pixel_spacing_mm": [0.5, 0.5],
        "matrix_shape": [320, 320],
    }

    seg = dicom.compute_cross_reference_segment(src_geom, 0, dst_geom, 0)
    assert seg is not None
    (u0, v0), (u1, v1) = seg
    for coord in (u0, v0, u1, v1):
        assert 0.0 <= coord <= 1.0

    chord = math.hypot(u1 - u0, v1 - v0)
    assert 0.0 <= chord <= 1.0


def test_find_nearest_intersecting_slice_avoids_edge_and_bounds_chord():
    src_origins = [[-80.0, -80.0, z] for z in range(-40, 45, 5)]
    dst_origins = [[x, -80.0, -40.0] for x in range(-40, 45, 5)]

    src_geom = {
        "orientation_cosines": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "normal": [0.0, 0.0, 1.0],
        "origin_mm": src_origins[0],
        "slice_origins_mm": src_origins,
        "slice_positions_mm": [float(p[2]) for p in src_origins],
        "pixel_spacing_mm": [0.5, 0.5],
        "matrix_shape": [320, 320],
    }
    dst_geom = {
        "orientation_cosines": [0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        "normal": [-1.0, 0.0, 0.0],
        "origin_mm": dst_origins[0],
        "slice_origins_mm": dst_origins,
        "slice_positions_mm": [float(p[0]) for p in dst_origins],
        "pixel_spacing_mm": [0.5, 0.5],
        "matrix_shape": [320, 320],
    }

    mid_src = len(src_origins) // 2
    ref_idx = dicom.find_nearest_intersecting_slice(src_geom, mid_src, dst_geom)
    assert ref_idx is not None
    assert 0 < ref_idx < len(dst_origins) - 1

    seg = dicom.compute_cross_reference_segment(src_geom, mid_src, dst_geom, ref_idx)
    assert seg is not None
    (u0, v0), (u1, v1) = seg
    p0 = (max(0.0, min(1.0, float(u0))), max(0.0, min(1.0, float(v0))))
    p1 = (max(0.0, min(1.0, float(u1))), max(0.0, min(1.0, float(v1))))
    chord = min(1.0, math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    assert 0.05 <= chord <= 1.0