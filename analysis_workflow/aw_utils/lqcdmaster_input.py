"""Turn LQCDMaster output into the input the analysis reads.

What LQCDMaster writes (one file per configuration, no header):

    task_01_pion_cfg10000.txt      (or pion_2pt_cfg_10000.txt: see DATA_FILE_RE)
        0  1.1632582004519192e+00  1.4005672981522223e-19
        1  1.5899417138341790e-01 -5.6053213093206848e-20
        ...
        column 0 = t, column 1 = Re C(t), column 2 = Im C(t)

The column order comes from the LQCDMaster writing code itself (benchmark.py
and the pyquda-tool skill, "Save output"):
    t = np.arange(Nt)
    out = np.column_stack((t, C.real, C.imag))
    np.savetxt(out_path, out, fmt=["%d", "%.16e", "%.16e"])

What the analysis reads: one H5 file and an analysis config. We write

    out_dir/data.h5               one dataset named after the observable,
                                  shape (n_cfg, Nt, 3): [configuration, t, (t, Re, Im)]
    out_dir/analysis_config.yaml  dataset, channel_type, real_column = 1, analysis_prompt

Nothing is computed: the numbers are copied unchanged, only the storage changes.

Usage:
    python -m analysis_workflow.aw_utils.lqcdmaster_input --src data \
        --observable task_01_pion --channel meson \
        --prompt "Extract the pion ground-state mass" --out-dir runs/pion_input
"""
import argparse
import re
from pathlib import Path

import h5py
import numpy as np
import yaml


MESONS = {"pion", "kaon", "eta_s", "eta_c", "rho", "d", "d_s", "jpsi", "d_star", "d_s_star"}
BARYONS = {"proton", "lambda", "xi", "xi_minus", "sigma", "sigma_plus", "sigma_minus",
           "lambda_c", "xi_c_plus", "xi_c_zero", "omega_c_zero", "sigma_c_plus",
           "xi_cc", "omega_cc"}


def guess_channel_type(hadron):
    name = hadron.lower()
    if name in MESONS:
        return "meson"
    if name in BARYONS:
        return "baryon"
    return None  # unknown: the spec must say meson or baryon


# "<observable>_cfg<number>.txt" or "<observable>_cfg_<number>.txt": LQCDMaster
# only requires the configuration number in the name, so both spellings occur
# ("task_01_pion_cfg10050.txt", "pion_2pt_cfg_10050.txt").
DATA_FILE_RE = re.compile(r"^(?P<observable>.+?)_cfg_?(?P<cfg>\d+)\.txt$")


def group_files(src_dir):
    """All per-configuration txt files in src_dir, grouped by observable.

    Returns {observable: [(cfg_number, path), ...]} sorted by configuration.
    Files whose name does not end in _cfg<number>.txt are ignored
    (e.g. "task_01_pion_cfg10050_old.txt").
    """
    groups = {}
    for path in Path(src_dir).iterdir():
        match = DATA_FILE_RE.match(path.name)
        if match and path.is_file():
            groups.setdefault(match["observable"], []).append((int(match["cfg"]), path))
    return {observable: sorted(found) for observable, found in sorted(groups.items())}


def find_files(src_dir, observable):
    """Find the files of one observable and sort them by configuration number.

    A file belongs to the observable if its name is exactly
    "<observable>_cfg<number>.txt" or "<observable>_cfg_<number>.txt".
    Returns two lists in the same order: configuration numbers and paths.
    """
    found = group_files(src_dir).get(observable, [])   # list of (cfg_number, path)

    for (previous_cfg, previous_path), (cfg, path) in zip(found, found[1:]):
        if cfg == previous_cfg:
            raise ValueError(f"Duplicate cfg {cfg} for {observable}: {previous_path.name} and {path.name}")

    if len(found) < 2:
        raise ValueError(f"Need at least 2 files named {observable}_cfg<number>.txt in {src_dir}, found {len(found)}")

    cfg_numbers = [cfg for cfg, path in found]
    paths = [path for cfg, path in found]
    return cfg_numbers, paths


def read_one_file(path):
    """Read one configuration and check that it is a 't Re Im' file.

    Returns an array of shape (Nt, 3).
    Check 1: exactly three columns.
    Check 2: column 0 is t = 0, 1, 2, ..., Nt-1 (so column 0 really is time
             and no time slice is missing or out of order).
    Which of columns 1 and 2 is Re and which is Im cannot be seen from the
    numbers; it is fixed by the LQCDMaster writing code (module docstring).
    """
    rows = np.loadtxt(path, ndmin=2)
    n_time, n_columns = rows.shape
    if n_columns != 3:
        raise ValueError(f"{path.name}: has {n_columns} columns, expected 3 (t Re Im)")
    expected_t = np.arange(n_time)
    if not np.array_equal(rows[:, 0], expected_t):
        raise ValueError(f"{path.name}: column 0 is not t = 0..{n_time - 1}")
    return rows


def convert(src_dir, observable, out_h5):
    """Copy all configurations of one observable into one H5 dataset."""
    cfg_numbers, paths = find_files(src_dir, observable)

    # Read every file. All files must have the same number of time slices,
    # otherwise they are not the same measurement and cannot be stacked.
    configurations = []
    for path in paths:
        rows = read_one_file(path)
        if configurations and rows.shape != configurations[0].shape:
            raise ValueError(f"{path.name}: shape {rows.shape}, but {paths[0].name} has {configurations[0].shape}")
        configurations.append(rows)

    # Stack along a new first axis: data[i] is the file for cfg_numbers[i].
    data = np.array(configurations)              # shape (n_cfg, Nt, 3)

    with h5py.File(out_h5, "w") as handle:
        dataset = handle.create_dataset(observable, data=data)
        dataset.attrs["columns"] = "t,re,im"
        dataset.attrs["cfg_list"] = cfg_numbers
        dataset.attrs["source_dir"] = str(Path(src_dir).resolve())

    # For the person running this: how large is Im compared with Re?
    # (Printed only. A zero-momentum pion has Im ~ 1e-20; a large ratio can
    # also be physical, so it is not treated as an error.)
    largest_im_over_re = float(np.max(np.abs(data[:, :, 2])) / np.max(np.abs(data[:, :, 1])))
    return {"dataset": observable, "shape": list(data.shape), "cfg_list": cfg_numbers,
            "max_abs_im_over_max_abs_re": largest_im_over_re}


def write_config(out_yaml, observable, channel_type, analysis_prompt, research_question=None):
    """Write the analysis config the analysis run reads with --analysis-config.

    research_question (optional): why this analysis is run and what result would
    answer it. The analysis does not use it; the final assessment reads it.
    """
    settings = {
        "dataset": observable,          # name of the dataset inside data.h5
        "channel_type": channel_type,   # meson or baryon: given by the caller, never guessed
        "real_column": 1,               # column 0 = t, column 1 = Re, column 2 = Im
        "mass_units": "lattice",
        "analysis_prompt": analysis_prompt,
    }
    if research_question:
        settings["research_question"] = research_question
    Path(out_yaml).write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return settings


def main():
    parser = argparse.ArgumentParser(description="Turn LQCDMaster txt output into analysis input")
    parser.add_argument("--src", required=True, help="Directory with <observable>_cfg<number>.txt files")
    parser.add_argument("--observable", required=True, help="File-name prefix, e.g. task_01_pion")
    parser.add_argument("--channel", required=True, choices=["meson", "baryon"])
    parser.add_argument("--prompt", required=True, help="Analysis task in one sentence")
    parser.add_argument("--question", default=None, help="Optional research question, read by the final assessment")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = convert(args.src, args.observable, out_dir / "data.h5")
    write_config(out_dir / "analysis_config.yaml", args.observable, args.channel, args.prompt, args.question)

    print(f"{info['dataset']}: shape {info['shape']}, cfg {info['cfg_list'][0]}..{info['cfg_list'][-1]}, "
          f"max|Im| / max|Re| = {info['max_abs_im_over_max_abs_re']:.1e}")
    print(f"Run: python analysis_workflow/run.py --data {out_dir / 'data.h5'} "
          f"--analysis-config {out_dir / 'analysis_config.yaml'} --non-interactive")


if __name__ == "__main__":
    main()
