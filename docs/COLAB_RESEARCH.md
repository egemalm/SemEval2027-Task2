# Controlled research runs on Google Colab

The completed seed-42 comparisons cover class weighting, NLI initialization,
two ensemble rules and label smoothing. The next trial uses the
[large-model notebook](../notebooks/track1_large_colab.ipynb). Upload it to a
Colab GPU runtime and choose **Run all**. It locates the original frozen
partitions and baseline on Drive, runs three candidate fits and exports a
review ZIP. If this notebook is already running, let it finish in its existing
runtime. [Results and selection rule](HANDOFF.md)

For reproduction of the earlier ensemble evaluation, paste the supplied
`NEXT_COLAB_CELL.txt` into one new cell and run it. It installs the reviewed
postprocessing script in the session and reads the two completed base suites
from Drive. It scores both 50/50 pooling methods, then prints the grouped
comparison. Each method gets its own directory under `research/experiments`.
This step uses the CPU and existing outer-fold logits. If the updated script
is already present in a fresh code checkout, the equivalent Colab command is
`python scripts/evaluate_grouped_ensemble.py` from the repository root.

The following setup is for a fresh training session. Use a GPU for training
and save the outputs to Drive.

The local changes are not pushed. Upload the provided `dico-nli-colab-source.zip`
bundle to Colab, then extract it into a fresh code directory. It contains source,
configs, tests and curated historical evidence; no data, environments or weights.
It is a snapshot, not a Git checkout; each actual run still saves source hashes
and source bytes, and Git metadata will be null unless run inside a real checkout.

```python
from google.colab import files, drive
from pathlib import Path
import zipfile, subprocess, sys, os

uploaded = files.upload()  # Select dico-nli-colab-source.zip.
archive = next(name for name in uploaded if name.endswith(".zip"))
repo = Path("/content/DiCoNLI-research")
assert not repo.exists(), "Use a fresh source directory; preserve previous runs."
repo.mkdir()
with zipfile.ZipFile(archive) as bundle:
    bundle.extractall(repo)
os.chdir(repo)
subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".[dev]"], check=True)
subprocess.run([sys.executable, "scripts/fetch_official_assets.py", "--include-scorer"], check=True)
drive.mount("/content/drive")
storage = Path("/content/drive/MyDrive/DiCoNLI/research")
storage.mkdir(parents=True, exist_ok=True)
```

Create partitions **once**. This reads public training labels for partitioning
and reference alignment, and dev texts for duplicate auditing. It does not train
or score a model. It prints the directory to reuse for every recipe and seed.

```python
subprocess.run([
    sys.executable, "-m", "dico_nli.validation",
    "--output-dir", str(storage / "validation"),
    "--seed", "2027", "--folds", "3",
    "--holdout-fraction", "0.2", "--selection-fraction", "0.2",
    "--near-threshold", "0.92",
], check=True)
```

Set `partitions` to that exact printed path. Inspect `duplicate_audit.json`,
`assignments.csv`, and `partition_manifest.json`. Preserve the reserved files;
they are not inputs to any commands below. Hash mismatches cause an error.
The reservation cannot retroactively make the old full-train models independent.

```python
partitions = storage / "validation" / "PASTE_PRINTED_DIRECTORY_NAME"
assert (partitions / "partition_manifest.json").is_file()

def run_recipe(recipe, seed=42, execute=False):
    command = [
        sys.executable, "-u", "scripts/run_grouped_experiment.py",
        "--partitions", str(partitions), "--recipe", recipe, "--seed", str(seed),
        "--output-dir", str(storage / "experiments"),
    ]
    if execute:
        command.append("--execute")
    subprocess.run(command, check=True)

run_recipe("base_none")  # Plan only: inspect the generated commands.json.
```

For actual training, select a GPU runtime and confirm CUDA. One execution runs
three training folds. Begin with the baseline; the next two cells are separate
controlled recipes, not automatic exhaustive tuning.

```python
import torch
assert torch.cuda.is_available(), "Select a Colab GPU runtime."
print(torch.__version__, torch.cuda.get_device_name(0))
run_recipe("base_none", seed=42, execute=True)
```

```python
run_recipe("base_balanced", seed=42, execute=True)
```

```python
run_recipe("nli_none", seed=42, execute=True)
```

Use this comparison for **outer assessment**, rather than the ordinary command
that lists inner-selection development scores:

```python
subprocess.run([
    sys.executable, "-m", "dico_nli.compare", "--grouped",
    "--results-dir", str(storage / "experiments"),
], check=True)
```

It reports pooled official metrics and descriptive fold mean/SD with partition
hashes and seeds. Compare only matching manifests and paired seeds. Each suite
also has `assessment_summary.json`, `fold_metrics.csv`, `out_of_fold/` official
reports, full per-class diagnostics, and child training runs containing original
checkpoints, logs, input provenance, source/software/hardware records, saved
assessment logits, and both prediction files. Source model revisions and the
NLI head-reset policy are recorded. No outer labels enter training or decoding.

If the seed-42 comparison is useful, run seeds 43 and 44 for `base_none` and the
same candidate; retain all results. Compare the same decoder as an ablation and
also report both decoders. Do not pick the best seed. Each recipe/seed invocation
creates a fresh directory. Interrupted optimization cannot resume yet; failed
runs remain marked failed and must not be included as completed suites.

The optional cheapest experiment is a fixed ensemble screen of the two archived
seed-42 checkpoints. It verifies their source evidence and scores both fixed
50/50 methods, with both decoders and paired source-group intervals for all
three metrics. It does not search weights or temperatures. It is exploratory
public-dev analysis, not CV evidence or a replacement for the single-model
baseline. Run it in Colab only:

```python
subprocess.run([
    sys.executable, "-u", "scripts/evaluate_fixed_ensembles.py",
    "--output-dir", str(storage / "ensemble_screen"),
], check=True)
```

No extra model architecture, loss, calibration, ensemble decoder or default
configuration is activated automatically by its outcome. Preserve the full
Drive folders. Share `assessment_summary.json`, `fold_metrics.csv`,
`run_config.json`, and pooled official reports for review; weights are only
needed for fresh model inference. No submission or publishing step is included.
