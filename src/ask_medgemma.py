import sys
import os
import re
import glob
import base64
import json
import urllib.request


def load_config():
    cfg = {
        "api_url": "http://localhost:1234/v1/chat/completions",
        "model": "medgemma-27b-it",
        "timeout_sec": 3600,
        "temperature": 0.1,
        "max_tokens": 2000,
        "max_images_per_call": 1,
        "workspace_dir": "_agent_workspace",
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

if len(sys.argv) < 2:
    print("Usage: python ask_medgemma.py \"<prompt_or_@file>\" [img1.png]")
    sys.exit(1)

REPORTS_DIR = os.path.join(CONFIG["workspace_dir"], "reports")
RAW_FINDINGS_PATH = os.path.join(REPORTS_DIR, "raw_findings.txt")
MEDGEMMA_CONSENSUS_PATH = os.path.join(REPORTS_DIR, "medgemma_consensus.md")
META_PATH = os.path.join(CONFIG["workspace_dir"], "study_meta.json")

study_context = ""
if os.path.exists(META_PATH):
    with open(META_PATH, "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    parts = []
    if meta.get("body_part"):
        parts.append(f"BodyPartExamined={meta['body_part']}")
    if meta.get("study_description"):
        parts.append(f"StudyDescription={meta['study_description']}")
    if meta.get("parent_folder"):
        parts.append(f"FolderContext={meta['parent_folder']}")
    if parts:
        study_context = "VERIFIED DICOM METADATA: " + ", ".join(parts) + ". "

prompt_arg = sys.argv[1]
if prompt_arg.startswith("@") and os.path.exists(prompt_arg[1:]):
    with open(prompt_arg[1:], "r", encoding="utf-8") as pf:
        prompt = pf.read()
else:
    prompt = prompt_arg

raw_paths = sys.argv[2:]

if len(raw_paths) > CONFIG["max_images_per_call"]:
    print(f"[ERROR] Too many images in one call (max {CONFIG['max_images_per_call']}). Pass 1 slice per call for maximum accuracy.")
    sys.exit(1)

content = [{"type": "text", "text": prompt}]
resolved_slices = []
detected_series = "unknown_series"

for p in raw_paths:
    base = os.path.basename(p)
    if base.lower().startswith("grid_"):
        print(f"[ERROR] Contact sheets ({base}) are FORBIDDEN. Pass individual fXXX.png slice paths inside the series subfolder!")
        sys.exit(1)

    m = re.match(r"^f(\d+)\.png$", base, re.IGNORECASE)
    candidates = [base]
    if m:
        num = int(m.group(1))
        candidates.append(f"f{num:03d}.png")
        candidates.append(f"f{num:02d}.png")

    resolved = None
    for cand in candidates:
        direct = os.path.join(os.path.dirname(p), cand) if os.path.dirname(p) else cand
        if os.path.exists(direct):
            resolved = direct
            break
        matches = glob.glob(os.path.join(CONFIG["workspace_dir"], "renders", "*", cand))
        series_matches = [
            path for path in matches
            if any(part in prompt for part in os.path.basename(os.path.dirname(path)).split("_") if len(part) >= 5)
        ]
        if len(series_matches) == 1:
            resolved = series_matches[0]
            break
        elif len(matches) == 1:
            resolved = matches[0]
            break

    if not resolved:
        avail = [os.path.basename(d) for d in glob.glob(os.path.join(CONFIG["workspace_dir"], "renders", "*")) if os.path.isdir(d)]
        print(f"[ERROR] File not found: {p}. Use exact 3-digit filename f001.png..f030.png inside one of: {avail}")
        sys.exit(1)

    detected_series = os.path.basename(os.path.dirname(resolved))
    resolved_slices.append(os.path.basename(resolved))

    with open(resolved, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    content.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{b64}"}
    })

system_prompt = (
    f"You are a radiology AI assistant. {study_context}"
    "Inspect the SINGLE attached full-resolution MRI slice carefully and describe ONLY structures actually visible on THIS exact frame: "
    "1) key anatomical structures for this scanned body region (ligaments, tendons, fibrocartilage/menisci, discs/canal, or parenchyma); "
    "2) articular cartilage and joint surfaces if visible on this slice; "
    "3) bone marrow and osseous structures (check for focal sclerotic lesions, bone islands, cysts, marrow edema, or fractures); "
    "4) joint fluid/effusion and surrounding soft tissues. "
    "STRICT ANTI-HALLUCINATION RULES: "
    "- Stay strictly within the verified anatomical region from DICOM metadata (never misidentify an axial knee slice as foot/ankle, hip, or spine). "
    "- Do NOT list structures that are out-of-plane or not visible on this specific slice. "
    "- Do NOT overcall a meniscal or ligament tear unless a clear fluid-intensity linear defect extends unambiguously to the articular surface (tangential/peripheral signal variation is normal). "
    "- Respect MRI signal physics: T1-WI without 'fs'/'stir' in the series name is NOT fat-suppressed (bright marrow on T1 is normal yellow fat; edema/sclerosis on T1 is dark/hypointense). "
    "- Cite the exact slice filename. Never output code."
)

payload = {
    "model": CONFIG["model"],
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

try:
    with urllib.request.urlopen(req, timeout=CONFIG["timeout_sec"]) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        answer = data["choices"][0]["message"]["content"]
        os.makedirs(REPORTS_DIR, exist_ok=True)

        if raw_paths:
            slices_tag = "_".join(os.path.splitext(s)[0] for s in resolved_slices)
            slice_report_path = os.path.join(REPORTS_DIR, f"{detected_series}_{slices_tag}.txt")
            header = f"=== SERIES: {detected_series} | SLICE: {', '.join(resolved_slices)} ===\n"

            already_exists = os.path.exists(slice_report_path)
            with open(slice_report_path, "w", encoding="utf-8") as sf:
                sf.write(header + answer.strip() + "\n")

            if not os.path.exists(RAW_FINDINGS_PATH):
                consensus_instruction = (
                    "Act as a senior radiologist. Cross-check these single-slice MRI findings across all series and synthesize a unified conclusion. "
                    "Distinguish genuine pathology (confirmed across orthogonal planes or multiple slices, correlated between fluid-sensitive PD-FS/T2 and T1-WI sequences) "
                    "from isolated single-slice artifacts or normal anatomical variants. Ignore any isolated claim not supported across planes. "
                    "Write the final structured report in Russian.\n\n"
                )
                with open(RAW_FINDINGS_PATH, "w", encoding="utf-8") as rf:
                    rf.write(consensus_instruction)

            if not already_exists:
                with open(RAW_FINDINGS_PATH, "a", encoding="utf-8") as rf:
                    rf.write(f"\n{header}{answer.strip()}\n" + "-" * 60 + "\n")

            print(f"[SAVED SLICE REPORT] {slice_report_path}")
        else:
            with open(MEDGEMMA_CONSENSUS_PATH, "w", encoding="utf-8") as cf:
                cf.write(answer.strip() + "\n")
            print(f"[SAVED CONSENSUS REPORT] {MEDGEMMA_CONSENSUS_PATH}")

        print(answer)
except Exception as e:
    print(f"[API ERROR] {e}")
    sys.exit(1)
