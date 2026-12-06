"""Explicit H5 channel selection; fit choices are made during analysis."""
from pathlib import Path
import math
import yaml


def load_analysis_input(path):
    settings = yaml.safe_load(Path(path).read_text())
    return validate_analysis_input(settings)


def validate_analysis_input(settings):
    if not isinstance(settings, dict):
        raise ValueError("Analysis config must be a mapping")
    settings = dict(settings)
    for key in ("dataset", "channel_type", "real_column", "analysis_prompt"):
        if key not in settings:
            raise ValueError(f"Analysis config missing {key}")
    if settings["channel_type"] not in ("meson", "baryon"):
        raise ValueError("channel_type must be meson or baryon")
    if not isinstance(settings["dataset"], str) or not settings["dataset"]:
        raise ValueError("dataset must be a nonempty H5 dataset path")
    if not isinstance(settings["analysis_prompt"], str) or not settings["analysis_prompt"].strip():
        raise ValueError("analysis_prompt must be a nonempty string")
    if type(settings["real_column"]) is not int or settings["real_column"] < 0:
        raise ValueError("real_column must be a nonnegative integer")
    settings.setdefault("mass_units", "lattice")
    if settings["mass_units"] not in ("lattice", "GeV"):
        raise ValueError("mass_units must be lattice or GeV")
    if settings["mass_units"] == "GeV":
        a = settings.get("a_fm")
        if isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) or a <= 0 or not settings.get("scale_source"):
            raise ValueError("GeV needs positive a_fm and explicit scale_source")
    return settings


def analysis_task(settings):
    return settings["analysis_prompt"].strip()


def selected_profile(data_path, task, settings):
    """Inspect one explicitly selected dataset, not all channels in the H5."""
    import h5py
    settings = validate_analysis_input(settings)
    path = Path(data_path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError("Current analysis Skill requires one H5 file with an explicit dataset selection")
    with h5py.File(path, "r") as handle:
        dataset = handle[settings["dataset"]]
        if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 3:
            raise ValueError("Selected H5 dataset must have axes (configuration, time, column)")
        n, nt, columns = dataset.shape
        dtype = str(dataset.dtype)
    if n < 2 or nt < 2 or settings["real_column"] >= columns:
        raise ValueError("Selected dataset requires at least two configurations, two time points and an existing real column")
    return {
        "task": task, "data_location": str(path), "analysis_input": settings,
        "ensemble": {"T": nt, "a_fm": settings.get("a_fm"), "scale_source": settings.get("scale_source")},
        "data_sources": [{"path": str(path), "format": "h5", "dataset": settings["dataset"],
                          "shape": [n, nt, columns], "dtype": dtype,
                          "n_configs": n, "real_column": settings["real_column"]}],
        "data_manifest": {"files": [str(path)], "file_count": 1,
                          "manifest": {"analysis_input": settings}},
        "anomalies": [],
        "inspection_scope": "Selected dataset structure only; no physical correctness certification",
    }


def normalize_run_input(data_path, task, explicit=None, profile=None):
    """Use explicit settings or producer metadata, never LLM-inferred mappings.

    The current Skill consumes one H5 dataset. Unsupported input or missing
    semantic metadata stops before code generation rather than guessing a channel.
    """
    path = Path(data_path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in {".h5", ".hdf5"}:
        raise ValueError("Current analysis Skill requires one H5 file; select a file and dataset explicitly")
    if explicit is not None:
        return validate_analysis_input(explicit)
    manifest = ((profile or {}).get("data_manifest") or {}).get("manifest") or {}
    source = manifest.get("analysis_input", manifest)
    if not isinstance(source, dict):
        source = {}
    allowed = ("dataset", "channel_type", "real_column", "mass_units", "a_fm", "scale_source")
    settings = {key: source[key] for key in allowed if key in source}
    settings["analysis_prompt"] = task
    missing = [key for key in ("dataset", "channel_type", "real_column") if key not in settings]
    if missing:
        raise ValueError("Missing confirmed input metadata: " + ", ".join(missing)
                         + "; supply --analysis-config or adjacent manifest.json analysis_input")
    return validate_analysis_input(settings)
