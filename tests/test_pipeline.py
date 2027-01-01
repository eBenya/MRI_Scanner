import json
import sys
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if not SRC_DIR.exists():
    SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mri_scanner import pipeline


def _setup_mock_workspace(tmp_path: Path, parent_name: str = "Сидоров_Пётр_Сергеевич") -> Path:
    study_dir = tmp_path / parent_name / "TestStudy"
    ws_dir = study_dir / "_agent_workspace"
    renders_dir = ws_dir / "renders" / "SE3_pd_fs_ax"
    reports_dir = ws_dir / "reports"
    renders_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)

    for fn in ("triplet_f004.png", "triplet_f010.png"):
        (renders_dir / fn).write_bytes(b"\x89PNG\r\n\x1a\nfake")

    meta = {
        "study_folder": "TestStudy",
        "parent_folder": parent_name,
        "body_part": "KNEE",
        "study_description": "Knee MRI",
        "protocol_names": ["pd_tse_fs_tra"],
        "slice_depths_used": [0.25, 0.75],
        "series": {
            "SE3_pd_fs_ax": {
                "plane": "Axial",
                "sequence": "PD-FS",
                "tr_ms": 3200,
                "te_ms": 30,
                "total_slices": 20,
                "triplet_step": 1,
                "slice_thickness_mm": 3.0,
                "pixel_spacing_mm": [0.5, 0.5],
                "recommended_slices": ["triplet_f004.png", "triplet_f010.png"],
                "cross_references": {
                    "triplet_f004.png": [
                        {
                            "target_series": "SE2_sag",
                            "target_plane": "Sagittal",
                            "ref_slice": "f006",
                            "approx_depth": 0.5,
                        }
                    ]
                },
            }
        },
    }
    (ws_dir / "study_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return study_dir


def _base_config() -> dict:
    return {
        "scripts_dir": str(SRC_DIR),
        "python_exe": sys.executable,
        "workspace_dir": "_agent_workspace",
        "api_url": "http://localhost:1234/v1/chat/completions",
        "vision_model": "medgemma-27b-it",
        "consensus_model": "medgemma-27b-it",
        "timeout_sec": 60,
        "temperature": 0.1,
        "max_tokens": 1000,
        "prompts": {
            "slice_system": "SYS: {study_context}",
            "slice_user": "USER: {series_name} | {slice_fn} ({total_in_series})",
            "consensus_system": "CONS_SYS: {study_context}",
            "consensus_user": "CONS_USER:\n{raw_findings}",
        },
    }


def test_parse_cli_options():
    args = [
        "/data/mri",
        "--focus",
        "оценка ПКС и менисков",
        "--reconsensus",
        "--no-prompt",
        "--anonymize",
    ]
    pos, force, recons, no_prompt, anonymize, focus = pipeline.parse_cli_options(args)
    assert pos == ["/data/mri"]
    assert force is False
    assert recons is True
    assert no_prompt is True
    assert anonymize is True
    assert focus == "оценка ПКС и менисков"


def test_pipeline_passes_verified_metadata_and_focus(tmp_path: Path):
    study_dir = _setup_mock_workspace(tmp_path)
    (study_dir / "clinical_note.txt").write_text("Боль по медиальной поверхности", encoding="utf-8")
    cfg = _base_config()

    recorded_calls = []

    def fake_call_llm(config, model, sys_prompt, user_prompt, image_path=None):
        recorded_calls.append(
            {
                "model": model,
                "sys": sys_prompt,
                "user": user_prompt,
                "image": image_path,
            }
        )
        if image_path:
            return "Slice finding: intact structures."
        return "# Final Report\nВсе структуры без особенностей."

    with patch("mri_scanner.pipeline.call_llm", side_effect=fake_call_llm):
        pipeline.run(
            cli_args=[str(study_dir)],
            config=cfg,
            script_dir=str(SRC_DIR),
            force_reset=False,
            reconsensus_only=False,
            no_prompt=True,
            anonymize=False,
            cli_focus="проверить задний рог медиального мениска",
        )

    assert len(recorded_calls) == 3

    first_vision = recorded_calls[0]
    assert first_vision["image"] is not None
    assert "VerifiedPlane=Axial" in first_vision["user"]
    assert "VerifiedSequence=PD-FS" in first_vision["user"]
    assert "SliceThickness=3.0mm" in first_vision["user"]
    assert "FolderContext=Сидоров_Пётр_Сергеевич" in first_vision["sys"]
    assert "Боль по медиальной поверхности" in first_vision["sys"]
    assert "проверить задний рог медиального мениска" in first_vision["sys"]

    consensus_call = recorded_calls[2]
    assert consensus_call["image"] is None
    assert "PLANE: Axial | SEQUENCE: PD-FS" in consensus_call["user"]

    final_report = study_dir / "_agent_workspace" / "reports" / "analysis_report.md"
    assert final_report.exists()
    assert "Final Report" in final_report.read_text(encoding="utf-8")


def test_pipeline_injects_cross_ref_context(tmp_path: Path):
    study_dir = _setup_mock_workspace(tmp_path)
    cfg = _base_config()
    cfg["prompts"]["slice_user"] = "USER: {series_name} | {slice_fn} | {cross_ref_context}"
    cfg["cross_reference_lines"] = True

    recorded_users = []

    def fake_call_llm(config, model, sys_prompt, user_prompt, image_path=None):
        if image_path:
            recorded_users.append(user_prompt)
            return "Slice ok."
        return "Consensus ok."

    with patch("mri_scanner.pipeline.call_llm", side_effect=fake_call_llm):
        pipeline.run(
            cli_args=[str(study_dir)],
            config=cfg,
            script_dir=str(SRC_DIR),
            force_reset=False,
            reconsensus_only=False,
            no_prompt=True,
            anonymize=False,
            cli_focus="",
        )

    assert "SE2_sag (Sagittal, ~f006)" in recorded_users[0]
    assert "unavailable" in recorded_users[1]


def test_pipeline_anonymize_hides_folder_context_from_llm(tmp_path: Path):
    study_dir = _setup_mock_workspace(tmp_path, parent_name="Сидоров_Пётр_Сергеевич")
    meta_file = study_dir / "_agent_workspace" / "study_meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["anonymized"] = True
    meta_file.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    cfg = _base_config()
    prompts_sent = []

    def fake_call_llm(config, model, sys_prompt, user_prompt, image_path=None):
        prompts_sent.append(sys_prompt + "\n" + user_prompt)
        return "Anonymized response."

    with patch("mri_scanner.pipeline.call_llm", side_effect=fake_call_llm):
        pipeline.run(
            cli_args=[str(study_dir)],
            config=cfg,
            script_dir=str(SRC_DIR),
            force_reset=False,
            reconsensus_only=False,
            no_prompt=True,
            anonymize=True,
            cli_focus="",
        )

    assert len(prompts_sent) == 3
    for prompt_text in prompts_sent:
        assert "Сидоров" not in prompt_text
        assert "FolderContext" not in prompt_text


def test_pipeline_reconsensus_uses_cached_slices(tmp_path: Path):
    study_dir = _setup_mock_workspace(tmp_path)
    reports_dir = study_dir / "_agent_workspace" / "reports"

    (reports_dir / "SE3_pd_fs_ax_triplet_f004.txt").write_text(
        "=== SERIES: SE3_pd_fs_ax | PLANE: Axial | SEQUENCE: PD-FS | SLICE: triplet_f004.png ===\nCached slice 4 finding with sufficient length.",
        encoding="utf-8",
    )
    (reports_dir / "SE3_pd_fs_ax_triplet_f010.txt").write_text(
        "=== SERIES: SE3_pd_fs_ax | PLANE: Axial | SEQUENCE: PD-FS | SLICE: triplet_f010.png ===\nCached slice 10 finding with sufficient length.",
        encoding="utf-8",
    )
    old_report = reports_dir / "analysis_report.md"
    old_report.write_text("OLD REPORT", encoding="utf-8")

    cfg = _base_config()
    calls = []

    def fake_call_llm(config, model, sys_prompt, user_prompt, image_path=None):
        calls.append(image_path)
        return "NEW CONSENSUS REPORT"

    with patch("mri_scanner.pipeline.call_llm", side_effect=fake_call_llm):
        pipeline.run(
            cli_args=[str(study_dir)],
            config=cfg,
            script_dir=str(SRC_DIR),
            force_reset=False,
            reconsensus_only=True,
            no_prompt=True,
            anonymize=False,
            cli_focus="",
        )

    assert calls == [None]
    assert old_report.read_text(encoding="utf-8").strip() == "NEW CONSENSUS REPORT"
