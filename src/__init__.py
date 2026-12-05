"""BIM-free perception-to-planning autonomous inspection framework."""

from pathlib import Path
import yaml


def load_config(config_path: str | Path | None = None) -> dict:
    """Load canonical YAML configuration."""
    if config_path is None:
        config_path = Path(__file__).resolve().parents[1] / "configs" / "default_config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


__all__ = ["load_config"]
