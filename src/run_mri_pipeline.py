import os
import sys
import json
import time
import base64
import shutil
import subprocess
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_config():
    cfg = {
        "scripts_dir": SCRIPT_DIR,
        "python_exe": sys.executable,
        "workspace_dir": "_agent_workspace",
        "api_url": "http://localhost:1234/v1/chat/completions",
        "vision_model": "medgemma-27b-it",
        "consensus_model": "medgemma-27b-it",
        "timeout_sec": 3600,
        "temperature": 0.1,
        "max_tokens": 2500,
        "prompts": {},
    }
    candidates = [
        os.path.join(SCRIPT_DIR, "mri_config.json"),
        os.path.join(os.path.expanduser("~"), ".config", "opencode", "mri_config.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as cf:
                cfg.update(json.load(cf))
            break
    return cfg


def render_prompt(template_val, **kwargs) -> str:
    if isinstance(template_val, list):
        raw_text = "\n".join(str(line) for line in template_val)
    else:
        raw_text = str(template_val)
    return raw_text.format(**kwargs)


CONFIG = load_config()
FORCE_RESET = "--force" in sys.argv
args = [a for a in sys.argv[1:] if a != "--force"]


def resolve_study_dir(cli_args: list[str]) -> str:
    raw = cli_args[0] if cli_args else os.environ.get("MRI_TARGET", "")
    cleaned = raw.strip().strip('"').rstrip("\\/")
    if not cleaned:
        print("[ERROR] Study directory argument is empty or malformed.", file=sys.stderr)
        sys.exit(1)
    return os.path.abspath(cleaned)


STUDY_DIR = resolve_study_dir(args)

if not os.path.isdir(STUDY_DIR):
    print(f"[ERROR] Study directory not found: {STUDY_DIR}", file=sys.stderr)
    sys.exit(1)

WORKSPACE_DIR = os.path.join(STUDY_DIR, CONFIG["workspace_dir"])
RENDERS_DIR = os.path.join(WORKSPACE_DIR, "renders")
REPORTS_DIR = os.path.join(WORKSPACE_DIR, "reports")
META_PATH = os.path.join(WORKSPACE_DIR, "study_meta.json")
RAW_FINDINGS_PATH = os.path.join(REPORTS_DIR, "raw_findings.txt")
FINAL_REPORT_PATH = os.path.join(REPORTS_DIR, "analysis_report.md")


def call_llm(model_name: str, system_prompt: str, user_text: str, image_path: str = None) -> str:
    content = [{"type": "text", "text": user_text}]
    if image_path:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"}
        })

    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ],
        "temperature": CONFIG["temperature"],
        "max_tokens": CONFIG["max_tokens"]
    }

    req = urllib.request.Request(
        CONFIG["api_url"],
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(req, timeout=CONFIG["timeout_sec"]) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


def main():
    t_start = time.time()
    prompts_cfg = CONFIG.get("prompts", {})
    required_keys = ("slice_system", "slice_user", "consensus_system", "consensus_user")
    for k in required_keys:
        if k not in prompts_cfg:
            print(f"[ERROR] Missing prompt '{k}' in mri_config.json -> 'prompts'.")
            sys.exit(1)

    vision_model = CONFIG.get("vision_model") or CONFIG.get("model", "medgemma-27b-it")
    consensus_model = CONFIG.get("consensus_model") or vision_model

    if FORCE_RESET and os.path.exists(REPORTS_DIR):
        print("[FORCE] Clearing previous reports directory...")
        shutil.rmtree(REPORTS_DIR)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # Шаг 1: Распаковка DICOM (пропускается, если study_meta.json уже есть и не задан --force)
    if os.path.exists(META_PATH) and not FORCE_RESET:
        print(f"=== [STEP 1/3] SKIPPING EXTRACTION (Found existing {os.path.basename(META_PATH)}) ===")
    else:
        print(f"=== [STEP 1/3] EXTRACTING DICOM SLICES IN: {STUDY_DIR} ===")
        extract_script = os.path.join(SCRIPT_DIR, "extract_mri.py")
        if not os.path.exists(extract_script):
            extract_script = os.path.join(CONFIG["scripts_dir"], "extract_mri.py")
        cmd = [CONFIG["python_exe"], extract_script, STUDY_DIR]
        if FORCE_RESET:
            cmd.append("--force")
        subprocess.run(cmd, check=True)

    if not os.path.exists(META_PATH):
        print(f"[ERROR] {META_PATH} was not created.")
        sys.exit(1)

    with open(META_PATH, "r", encoding="utf-8") as mf:
        meta = json.load(mf)

    series_map = meta.get("series", {})
    if not series_map:
        print("[ERROR] No diagnostic MRI series found in study_meta.json.")
        sys.exit(1)

    ctx_parts = []
    if meta.get("body_part"):
        ctx_parts.append(f"BodyPartExamined={meta['body_part']}")
    if meta.get("study_description"):
        ctx_parts.append(f"StudyDescription={meta['study_description']}")
    if meta.get("parent_folder"):
        ctx_parts.append(f"FolderContext={meta['parent_folder']}")
    study_context = ("VERIFIED DICOM METADATA: " + ", ".join(ctx_parts) + ". ") if ctx_parts else ""

    slice_system_prompt = render_prompt(prompts_cfg["slice_system"], study_context=study_context)

    total_slices_to_process = sum(len(info["recommended_slices"]) for info in series_map.values())
    print(f"\n=== [STEP 2/3] ANALYZING {total_slices_to_process} SLICES ACROSS {len(series_map)} SERIES (Model: {vision_model}) ===")

    raw_blocks = []
    processed_count = 0

    for series_name, info in series_map.items():
        rec_slices = info.get("recommended_slices", [])
        total_in_series = info.get("total_slices", "?")

        for slice_fn in rec_slices:
            processed_count += 1
            slice_path = os.path.join(RENDERS_DIR, series_name, slice_fn)
            if not os.path.exists(slice_path):
                print(f"[WARN] Missing slice file: {slice_path}, skipping.")
                continue

            slice_out_path = os.path.join(REPORTS_DIR, f"{series_name}_{os.path.splitext(slice_fn)[0]}.txt")

            # Чекпоинт: если отчёт по этому срезу уже сохранён, загружаем его и пропускаем запрос
            if os.path.exists(slice_out_path) and os.path.getsize(slice_out_path) > 50 and not FORCE_RESET:
                with open(slice_out_path, "r", encoding="utf-8") as sf:
                    cached_report = sf.read().strip()
                if cached_report and not cached_report.startswith("[API ERROR]"):
                    raw_blocks.append(cached_report)
                    print(f"[{processed_count}/{total_slices_to_process}] [CACHED] {series_name} / {slice_fn} -> Loaded from disk")
                    continue

            print(f"[{processed_count}/{total_slices_to_process}] Analyzing {series_name} / {slice_fn} ...", flush=True)
            t0 = time.time()

            user_prompt = render_prompt(
                prompts_cfg["slice_user"],
                study_context=study_context,
                series_name=series_name,
                slice_fn=slice_fn,
                total_in_series=total_in_series,
            )

            try:
                slice_report = call_llm(vision_model, slice_system_prompt, user_prompt, image_path=slice_path)
            except Exception as e:
                print(f"[API ERROR] Failed on {series_name}/{slice_fn}: {e}")
                print("[INFO] Progress is saved. Fix the issue and re-run the same command to resume.")
                sys.exit(1)

            elapsed = time.time() - t0
            with open(slice_out_path, "w", encoding="utf-8") as sf:
                sf.write(slice_report + "\n")

            raw_blocks.append(slice_report)
            print(f"    -> Done in {elapsed:.1f}s | Saved: {os.path.basename(slice_out_path)}")

    raw_findings_text = "\n\n".join(raw_blocks)
    with open(RAW_FINDINGS_PATH, "w", encoding="utf-8") as rf:
        rf.write("\n\n" + ("=" * 70 + "\n\n").join(raw_blocks) + "\n")
    print(f"\n[SAVED ALL RAW FINDINGS] {RAW_FINDINGS_PATH}")

    print(f"\n=== [STEP 3/3] SYNTHESIZING FINAL REPORT (Model: {consensus_model}) ===")
    consensus_system_prompt = render_prompt(prompts_cfg["consensus_system"], study_context=study_context)
    consensus_user_prompt = render_prompt(
        prompts_cfg["consensus_user"],
        study_context=study_context,
        raw_findings=raw_findings_text,
    )

    try:
        final_report = call_llm(consensus_model, consensus_system_prompt, consensus_user_prompt, image_path=None)
    except Exception as e:
        print(f"[API ERROR] Final consensus failed: {e}")
        print("[INFO] All slice reports are cached. Re-run the same command to retry final synthesis.")
        sys.exit(1)

    with open(FINAL_REPORT_PATH, "w", encoding="utf-8") as ff:
        ff.write(final_report + "\n")

    total_min = (time.time() - t_start) / 60.0
    print(f"\n[SUCCESS] Final report saved to: {FINAL_REPORT_PATH} (Total time: {total_min:.1f} min)")


if __name__ == "__main__":
    main()
