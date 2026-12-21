import json
import os


def load_config(defaults: dict, script_dir: str) -> dict:
    config = defaults.copy()
    candidates = [
        os.path.join(script_dir, "mri_config.json"),
        os.path.join(os.path.expanduser("~"), ".config", "opencode", "mri_config.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as config_file:
                config.update(json.load(config_file))
            break
    return config
