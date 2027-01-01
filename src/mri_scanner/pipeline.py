import json
import os
import shutil
import subprocess
import sys
import time

from .api import call_llm
from .config import load_config


DEFAULT_CONFIG = {
    "scripts_dir": "",
    "python_exe": sys.executable,
    "workspace_dir": "_agent_workspace",
    "api_url": "http://localhost:1234/v1/chat/completions",
    "vision_model": "medgemma-27b-it",
    "consensus_model": "medgemma-27b-it",
    "timeout_sec": 3600,
    "temperature": 0.1,
    "max_tokens": 2500,
    "anonymize": False,
    "cross_reference_lines": True,
    "prompts": {},
}


class _SafeDict(dict):
    def __missing__(self, key):
        return ""


def render_prompt(template_value, **kwargs) -> str:
    if isinstance(template_value, list):
        raw_text = "\n".join(str(line) for line in template_value)
    else:
        raw_text = str(template_value)
    return raw_text.format_map(_SafeDict(**kwargs))


def build_cross_ref_context(series_info: dict, slice_filename: str, enabled: bool) -> str:
    if not enabled:
        return "Cross-reference lines: disabled."
    xref_map = series_info.get("cross_references")
    if not isinstance(xref_map, dict) or slice_filename not in xref_map:
        return "Cross-reference lines: unavailable (missing DICOM geometry)."
    anchors = xref_map.get(slice_filename) or []
    if not anchors:
        return "Cross-reference lines: none intersecting this slice FOV."
    parts = [
        f"{a.get('target_series', '?')} ({a.get('target_plane', 'Unknown')}, ~{a.get('ref_slice', '?')})"
        for a in anchors
    ]
    return "Cross-reference lines on TARGET panel: intersected by " + "; ".join(parts) + "."


def parse_cli_options(argv: list[str]) -> tuple[list[str], bool, bool, bool, bool, str]:
    positional = []
    force_reset = False
    reconsensus_only = False
    no_prompt = False
    anonymize = False
    focus_note = ""

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--force":
            force_reset = True
        elif arg == "--reconsensus":
            reconsensus_only = True
        elif arg == "--no-prompt":
            no_prompt = True
        elif arg == "--anonymize":
            anonymize = True
        elif arg == "--focus" and i + 1 < len(argv):
            focus_note = argv[i + 1].strip()
            i += 1
        elif arg.startswith("--focus="):
            focus_note = arg.split("=", 1)[1].strip()
        else:
            positional.append(arg)
        i += 1

    return positional, force_reset, reconsensus_only, no_prompt, anonymize, focus_note


def resolve_study_dir(cli_args: list[str]) -> str:
    raw = cli_args[0] if cli_args else os.environ.get("MRI_TARGET", "")
    cleaned = raw.strip().strip('"').rstrip("\\/")
    if not cleaned:
        print(
            "[ERROR] Study directory argument is empty or malformed.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    return os.path.abspath(cleaned)


def prompt_interactive_focus() -> str:
    if not sys.stdin or not sys.stdin.isatty():
        return ""
    print("\n----------------------------------------------------------")
    print("Уточняющая клиническая задача для ИИ (опционально)")
    print("Например: «поиск очагов демиелинизации» или «оценка ПКС и менисков».")
    try:
        user_input = input("Введите задачу или нажмите Enter для стандартного обзора: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return ""
    print("----------------------------------------------------------")
    return user_input


def load_clinical_focus(study_dir: str, cli_focus: str, no_prompt: bool) -> str:
    notes = []
    note_file = os.path.join(study_dir, "clinical_note.txt")
    if os.path.exists(note_file):
        try:
            with open(note_file, "r", encoding="utf-8") as f:
                text = f.read().strip()
                if text:
                    notes.append(text)
                    print(f"[INFO] Загружен файл clinical_note.txt: {text}")
        except Exception:
            pass

    if cli_focus:
        notes.append(cli_focus)
    elif not no_prompt:
        interactive_text = prompt_interactive_focus()
        if interactive_text:
            notes.append(interactive_text)

    return " | ".join(notes)


def run(
    cli_args: list[str],
    config: dict,
    script_dir: str,
    force_reset: bool,
    reconsensus_only: bool,
    no_prompt: bool,
    cli_focus: str,
    anonymize: bool = False,
) -> None:
    start_time = time.time()
    is_anonymized = bool(anonymize or config.get("anonymize", False))
    enable_xref = bool(config.get("cross_reference_lines", True))
    study_dir = resolve_study_dir(cli_args)
    if not os.path.isdir(study_dir):
        print(f"[ERROR] Study directory not found: {study_dir}", file=sys.stderr)
        raise SystemExit(1)

    workspace_dir = os.path.join(study_dir, config["workspace_dir"])
    renders_dir = os.path.join(workspace_dir, "renders")
    reports_dir = os.path.join(workspace_dir, "reports")
    meta_path = os.path.join(workspace_dir, "study_meta.json")
    raw_findings_path = os.path.join(reports_dir, "raw_findings.txt")
    final_report_path = os.path.join(reports_dir, "analysis_report.md")

    prompts_config = config.get("prompts", {})
    required_keys = (
        "slice_system",
        "slice_user",
        "consensus_system",
        "consensus_user",
    )
    for key in required_keys:
        if key not in prompts_config:
            print(
                f"[ERROR] Missing prompt '{key}' in "
                "mri_config.json -> 'prompts'."
            )
            raise SystemExit(1)

    vision_model = config.get("vision_model") or config.get(
        "model",
        "medgemma-27b-it",
    )
    consensus_model = config.get("consensus_model") or vision_model

    if force_reset and os.path.exists(reports_dir):
        print("[FORCE] Clearing previous reports directory...")
        shutil.rmtree(reports_dir)
    elif reconsensus_only and os.path.exists(final_report_path):
        print("[RECONSENSUS] Removing previous analysis_report.md (keeping cached slices)...")
        os.remove(final_report_path)

    os.makedirs(reports_dir, exist_ok=True)

    clinical_focus = load_clinical_focus(study_dir, cli_focus, no_prompt)

    need_extract = not os.path.exists(meta_path) or force_reset
    if not need_extract and is_anonymized:
        try:
            with open(meta_path, "r", encoding="utf-8") as mf:
                existing_meta = json.load(mf)
            if not existing_meta.get("anonymized", False):
                print("[ANONYMIZE] Existing metadata is not anonymized. Re-extracting with PHI scrubbing...")
                need_extract = True
        except Exception:
            need_extract = True

    if not need_extract:
        print(
            "=== [STEP 1/3] SKIPPING EXTRACTION "
            f"(Found existing {os.path.basename(meta_path)}) ==="
        )
    else:
        print(
            f"=== [STEP 1/3] EXTRACTING DICOM SLICES IN: {study_dir} ==="
        )
        extract_script = os.path.join(script_dir, "extract_mri.py")
        if not os.path.exists(extract_script):
            extract_script = os.path.join(
                config["scripts_dir"],
                "extract_mri.py",
            )
        command = [config["python_exe"], extract_script, study_dir]
        if force_reset:
            command.append("--force")
        if is_anonymized:
            command.append("--anonymize")
        subprocess.run(command, check=True)

    if not os.path.exists(meta_path):
        print(f"[ERROR] {meta_path} was not created.")
        raise SystemExit(1)

    with open(meta_path, "r", encoding="utf-8") as meta_file:
        meta = json.load(meta_file)

    series_map = meta.get("series", {})
    if not series_map:
        print("[ERROR] No diagnostic MRI series found in study_meta.json.")
        raise SystemExit(1)

    context_parts = []
    if meta.get("body_part"):
        context_parts.append(f"BodyPartExamined={meta['body_part']}")
    if meta.get("study_description"):
        context_parts.append(
            f"StudyDescription={meta['study_description']}"
        )
    if meta.get("parent_folder") and not is_anonymized:
        context_parts.append(f"FolderContext={meta['parent_folder']}")

    if clinical_focus:
        context_parts.append(f"CLINICAL_FOCUS={clinical_focus}")
        print(f"[FOCUS] Active clinical task: {clinical_focus}")

    study_context = (
        "VERIFIED DICOM METADATA: " + ", ".join(context_parts) + ". "
        if context_parts
        else ""
    )
    slice_system_prompt = render_prompt(
        prompts_config["slice_system"],
        study_context=study_context,
    )

    total_slices = sum(
        len(info["recommended_slices"]) for info in series_map.values()
    )
    print(
        f"\n=== [STEP 2/3] ANALYZING {total_slices} SLICES "
        f"ACROSS {len(series_map)} SERIES "
        f"(Model: {vision_model}) ==="
    )

    raw_blocks = []
    processed_count = 0
    for series_name, info in series_map.items():
        recommended_slices = info.get("recommended_slices", [])
        total_in_series = info.get("total_slices", "?")
        plane = info.get("plane", "Unknown")
        sequence = info.get("sequence", "Unknown")
        tr_ms = info.get("tr_ms")
        te_ms = info.get("te_ms")
        thickness = info.get("slice_thickness_mm")
        spacing = info.get("pixel_spacing_mm")

        meta_notes = []
        if plane and plane != "Unknown":
            meta_notes.append(f"VerifiedPlane={plane}")
        if sequence and sequence != "Unknown":
            meta_notes.append(f"VerifiedSequence={sequence}")
        if tr_ms is not None and te_ms is not None:
            meta_notes.append(f"TR={tr_ms}ms/TE={te_ms}ms")
        if thickness is not None:
            meta_notes.append(f"SliceThickness={thickness}mm")
        if spacing is not None:
            meta_notes.append(f"PixelSpacing={spacing}mm")
        series_meta_str = f" ({', '.join(meta_notes)})" if meta_notes else ""

        for slice_filename in recommended_slices:
            processed_count += 1
            slice_path = os.path.join(
                renders_dir,
                series_name,
                slice_filename,
            )
            if not os.path.exists(slice_path):
                print(f"[WARN] Missing slice file: {slice_path}, skipping.")
                continue

            slice_output_path = os.path.join(
                reports_dir,
                f"{series_name}_{os.path.splitext(slice_filename)[0]}.txt",
            )
            if (
                os.path.exists(slice_output_path)
                and os.path.getsize(slice_output_path) > 50
                and not force_reset
            ):
                with open(
                    slice_output_path,
                    "r",
                    encoding="utf-8",
                ) as slice_file:
                    cached_report = slice_file.read().strip()
                if cached_report and not cached_report.startswith("[API ERROR]"):
                    raw_blocks.append(cached_report)
                    print(
                        f"[{processed_count}/{total_slices}] [CACHED] "
                        f"{series_name} / {slice_filename} -> Loaded from disk"
                    )
                    continue

            cross_ref_context = build_cross_ref_context(info, slice_filename, enable_xref)

            print(
                f"[{processed_count}/{total_slices}] "
                f"Analyzing {series_name} [{plane} | {sequence}] / {slice_filename} ...",
                flush=True,
            )
            start = time.time()
            user_prompt = render_prompt(
                prompts_config["slice_user"],
                study_context=study_context,
                series_name=f"{series_name}{series_meta_str}",
                slice_fn=slice_filename,
                total_in_series=total_in_series,
                cross_ref_context=cross_ref_context,
            )
            try:
                slice_report = call_llm(
                    config,
                    vision_model,
                    slice_system_prompt,
                    user_prompt,
                    image_path=slice_path,
                )
            except Exception as error:
                print(
                    f"[API ERROR] Failed on "
                    f"{series_name}/{slice_filename}: {error}"
                )
                print(
                    "[INFO] Progress is saved. "
                    "Fix the issue and re-run the same command to resume."
                )
                raise SystemExit(1)

            elapsed = time.time() - start
            header = f"=== SERIES: {series_name} | PLANE: {plane} | SEQUENCE: {sequence} | SLICE: {slice_filename} ==="
            formatted_report = f"{header}\n{slice_report.strip()}"
            with open(
                slice_output_path,
                "w",
                encoding="utf-8",
            ) as slice_file:
                slice_file.write(formatted_report + "\n")
            raw_blocks.append(formatted_report)
            print(
                f"    -> Done in {elapsed:.1f}s | "
                f"Saved: {os.path.basename(slice_output_path)}"
            )

    raw_findings_text = "\n\n".join(raw_blocks)
    with open(raw_findings_path, "w", encoding="utf-8") as findings_file:
        findings_file.write(
            "\n\n"
            + ("=" * 70 + "\n\n").join(raw_blocks)
            + "\n"
        )
    print(f"\n[SAVED ALL RAW FINDINGS] {raw_findings_path}")

    print(
        "\n=== [STEP 3/3] SYNTHESIZING FINAL REPORT "
        f"(Model: {consensus_model}) ==="
    )
    consensus_system_prompt = render_prompt(
        prompts_config["consensus_system"],
        study_context=study_context,
    )
    consensus_user_prompt = render_prompt(
        prompts_config["consensus_user"],
        study_context=study_context,
        raw_findings=raw_findings_text,
    )
    try:
        final_report = call_llm(
            config,
            consensus_model,
            consensus_system_prompt,
            consensus_user_prompt,
        )
    except Exception as error:
        print(f"[API ERROR] Final consensus failed: {error}")
        print(
            "[INFO] All slice reports are cached. "
            "Re-run the same command to retry final synthesis."
        )
        raise SystemExit(1)

    with open(final_report_path, "w", encoding="utf-8") as report_file:
        report_file.write(final_report + "\n")

    total_minutes = (time.time() - start_time) / 60.0
    print(
        f"\n[SUCCESS] Final report saved to: {final_report_path} "
        f"(Total time: {total_minutes:.1f} min)"
    )


def main(argv: list[str] | None = None, script_dir: str | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    directory = script_dir or os.path.dirname(os.path.abspath(__file__))
    defaults = DEFAULT_CONFIG.copy()
    defaults["scripts_dir"] = directory
    config = load_config(defaults, directory)
    positional, force_reset, reconsensus_only, no_prompt, anonymize, cli_focus = parse_cli_options(arguments)
    run(positional, config, directory, force_reset, reconsensus_only, no_prompt, cli_focus, anonymize=anonymize)
