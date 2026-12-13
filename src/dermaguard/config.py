from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    config_path = ROOT / "configs" / "config.yaml" if path is None else Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["_config_path"] = str(config_path)
    return config


def resolve_path(config, key):
    value = config["paths"][key]
    path = Path(value)
    return path if path.is_absolute() else ROOT / path
