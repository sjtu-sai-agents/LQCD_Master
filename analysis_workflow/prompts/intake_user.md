# Data Intake — User Prompt

Using the task description and the raw data inspection results below, produce a
verified data profile as JSON.

The raw data file structure, shapes and dtypes are described in the inspection
results. The `sidecar` section contains authoritative producer metadata extracted
from `main.py` / `generation.json` / `critique.json` next to the data — treat
those facts (column semantics, lattice size, boundary conditions, projection,
ensemble) as ground truth and do not re-derive or contradict them from data
features alone. Describe what you actually observe — do not speculate about data
you cannot see.
