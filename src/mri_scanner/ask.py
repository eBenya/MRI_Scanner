import base64
import glob
import json
import os
import re
import sys

from .api import call_llm_content
from .config import load_config


DEFAULT_CONFIG = {
    "api_url": "http://localhost:1234/v1/chat/completions",
    "model": "medgemma-27b-it",
    "timeout_sec": 3600,
    "temperature": 0.1,
    "max_tokens": 2000,
    "max_images_per_call": 1,
    "workspace_dir": "_agent_workspace",
}


def load_study_context(meta_path: str) -> str:
    if not os.path.exists(meta_path):
        return ""
    with open(meta_path, "r", encoding="utf-8") as meta_file:
        meta = json.load(meta_file)
    parts = []
    if meta.get("body_part"):
        parts.append(f"BodyPartExamined={meta['body_part']}")
    if meta.get("study_description"):
        parts.append(f"StudyDescription={meta['study_description']}")
    if meta.get("parent_folder"):
        parts.append(f"FolderContext={meta['parent_folder']}")
    if parts:
        return "VERIFIED DICOM METADATA: " + ", ".join(parts) + ". "
    return ""


def read_prompt(prompt_arg: str) -> str:
    if prompt_arg.startswith("@") and os.path.exists(prompt_arg[1:]):
        with open(prompt_arg[1:], "r", encoding="utf-8") as prompt_file:
            return prompt_file.read()
    return prompt_arg


def resolve_slice_path(raw_path: str, config: dict, prompt: str) -> str | None:
    base = os.path.basename(raw_path)
    if base.lower().startswith("grid_"):
        print(
            f"[ERROR] Contact sheets ({base}) are FORBIDDEN. "
            "Pass individual fXXX.png or triplet_fXXX.png slice paths inside the series subfolder!"
        )
        raise SystemExit(1)

    match = re.match(r"^(triplet_)?f(\d+)\.png$", base, re.IGNORECASE)
    candidates = [base]
    if match:
        prefix = match.group(1) or ""
        number = int(match.group(2))
        candidates.append(f"{prefix}f{number:03d}.png")
        candidates.append(f"{prefix}f{number:02d}.png")
        if not prefix:
            candidates.append(f"triplet_f{number:03d}.png")

    for candidate in candidates:
        direct = (
            os.path.join(os.path.dirname(raw_path), candidate)
            if os.path.dirname(raw_path)
            else candidate
        )
        if os.path.exists(direct):
            return direct
        matches = glob.glob(
            os.path.join(config["workspace_dir"], "renders", "*", candidate)
        )
        series_matches = [
            path
            for path in matches
            if any(
                part in prompt
                for part in os.path.basename(os.path.dirname(path)).split("_")
                if len(part) >= 5
            )
        ]
        if len(series_matches) == 1:
            return series_matches[0]
        if len(matches) == 1:
            return matches[0]
    return None


def build_system_prompt(study_context: str) -> str:
    return (
        f"You are a radiology AI assistant. {study_context}"
        "You are inspecting a 3-panel sequential MRI strip: LEFT = previous slice (N-step), CENTER = TARGET slice (N), RIGHT = next slice (N+step). "
        "Use the LEFT and RIGHT adjacent slices to verify 3D continuity (e.g., distinguishing tubular vessels/tendons from focal lesions, bone islands, or tears), "
        "while anchoring your findings strictly to the CENTER TARGET slice: "
        "1) key anatomical structures for this scanned body region (ligaments, tendons, fibrocartilage/menisci, discs/canal, or parenchyma); "
        "2) articular cartilage and joint surfaces if visible on this slice; "
        "3) bone marrow and osseous structures (check for focal sclerotic lesions, bone islands, cysts, marrow edema, or fractures); "
        "4) joint fluid/effusion and surrounding soft tissues. "
        "STRICT ANTI-HALLUCINATION RULES: "
        "- Stay strictly within the verified anatomical region from DICOM metadata (never misidentify an axial knee slice as foot/ankle, hip, or spine). "
        "- Do NOT list structures that are out-of-plane or not visible on this specific strip. "
        "- Do NOT overcall a meniscal or ligament tear unless a clear fluid-intensity linear defect extends unambiguously to the articular surface across adjacent slices. "
        "- Respect MRI signal physics: T1-WI without 'fs'/'stir' in the series name is NOT fat-suppressed (bright marrow on T1 is normal yellow fat; edema/sclerosis on T1 is dark/hypointense). "
        "- Cite the exact target slice filename. Never output code."
    )


def run(cli_args: list[str], config: dict) -> None:
    if len(cli_args) < 1:
        print('Usage: python ask_medgemma.py "<prompt_or_@file>" [triplet_f005.png]')
        raise SystemExit(1)

    reports_dir = os.path.join(config["workspace_dir"], "reports")
    raw_findings_path = os.path.join(reports_dir, "raw_findings.txt")
    consensus_path = os.path.join(reports_dir, "medgemma_consensus.md")
    meta_path = os.path.join(config["workspace_dir"], "study_meta.json")

    study_context = load_study_context(meta_path)
    prompt = read_prompt(cli_args[0])
    raw_paths = cli_args[1:]

    if len(raw_paths) > config["max_images_per_call"]:
        print(
            f"[ERROR] Too many images in one call "
            f"(max {config['max_images_per_call']}). "
            "Pass 1 triplet/slice per call for maximum accuracy."
        )
        raise SystemExit(1)

    content = [{"type": "text", "text": prompt}]
    resolved_slices = []
    detected_series = "unknown_series"

    for raw_path in raw_paths:
        resolved = resolve_slice_path(raw_path, config, prompt)
        if not resolved:
            available = [
                os.path.basename(directory)
                for directory in glob.glob(
                    os.path.join(config["workspace_dir"], "renders", "*")
                )
                if os.path.isdir(directory)
            ]
            print(
                f"[ERROR] File not found: {raw_path}. "
                "Use exact filename triplet_f005.png or f005.png inside one of: "
                f"{available}"
            )
            raise SystemExit(1)

        detected_series = os.path.basename(os.path.dirname(resolved))
        resolved_slices.append(os.path.basename(resolved))
        with open(resolved, "rb") as slice_file:
            encoded = base64.b64encode(slice_file.read()).decode("utf-8")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            }
        )

    try:
        answer = call_llm_content(
            config,
            config["model"],
            build_system_prompt(study_context),
            content,
        )
        os.makedirs(reports_dir, exist_ok=True)

        if raw_paths:
            slices_tag = "_".join(
                os.path.splitext(slice_name)[0] for slice_name in resolved_slices
            )
            slice_report_path = os.path.join(
                reports_dir,
                f"{detected_series}_{slices_tag}.txt",
            )
            header = (
                f"=== SERIES: {detected_series} | "
                f"SLICE: {', '.join(resolved_slices)} ===\n"
            )
            already_exists = os.path.exists(slice_report_path)
            with open(slice_report_path, "w", encoding="utf-8") as slice_file:
                slice_file.write(header + answer.strip() + "\n")

            if not os.path.exists(raw_findings_path):
                consensus_instruction = (
                    "Act as a senior radiologist. Cross-check these MRI triplet findings across all series and synthesize a unified conclusion. "
                    "Distinguish genuine pathology (confirmed across orthogonal planes or multiple slices, correlated between fluid-sensitive PD-FS/T2 and T1-WI sequences) "
                    "from isolated single-slice artifacts or normal anatomical variants. Ignore any isolated claim not supported across planes. "
                    "Write the final structured report in Russian.\n\n"
                )
                with open(raw_findings_path, "w", encoding="utf-8") as findings_file:
                    findings_file.write(consensus_instruction)

            if not already_exists:
                with open(raw_findings_path, "a", encoding="utf-8") as findings_file:
                    findings_file.write(
                        f"\n{header}{answer.strip()}\n" + "-" * 60 + "\n"
                    )
            print(f"[SAVED SLICE REPORT] {slice_report_path}")
        else:
            with open(consensus_path, "w", encoding="utf-8") as consensus_file:
                consensus_file.write(answer.strip() + "\n")
            print(f"[SAVED CONSENSUS REPORT] {consensus_path}")
        print(answer)
    except Exception as error:
        print(f"[API ERROR] {error}")
        raise SystemExit(1)


def main(argv: list[str] | None = None, script_dir: str | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    directory = script_dir or os.path.dirname(os.path.abspath(__file__))
    config = load_config(DEFAULT_CONFIG, directory)
    run(arguments, config)
