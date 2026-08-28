Stage: EXECUTOR

Requirements:

1. Generate a single shared Python main script, such as `main.py`, containing the actual physics computation logic.
2. Generate one submission spec. Its active command is a single-configuration verification run; the framework appends a commented batch loop for later manual activation.
3. The command should only pass the resource path and configuration placeholder; other runtime details should be placed back into `main.py`, not make the command line excessively long.
4. For input files, cfg availability, sample file naming, and directory structure, prioritize input facts and avoid assumptions without evidence.
5. Use clear, stable Python structure; make parameters, paths, and cfg ranges configurable where possible; clearly reflect the organization of source/sink/operator/solver/observable.
6. The main program must include the runtime configuration number in every generated data filename (for example, `pion_2pt_cfg_{n_cfg}.txt`) so that the commented batch loop can be enabled without overwriting results.
7. Do not output the full Slurm script text; the system will render submission scripts from fixed configuration.
8. You must strictly output the following JSON keys, without renaming keys, translating keys, using synonyms, or omitting `main_program` or `submit`.

The output must be pure JSON:
{
"main_program": "<python code>",
"submit": {
"job": {"name": "<job name>", "output": "<log path>", "error": "<log path>", "time": "<HH:MM:SS>"},
"run": {"program": "main.py", "args": ["<resource_path>", "{cfg}"]}
},
"notes": "<brief>"
}
