# sam-honours

Phylogeny-guided alignment of organelle **intergenic regions (IGRs)**. For each subgroup of
genomes (e.g. Solanaceae plastomes, `plants_plt/solanaceae`), IGRs are grouped by the genes that flank them
(**gene pairs**, e.g. `RBCL_ACCD_++`), and each gene pair is aligned with PRANK using a guide
tree derived from a CDS species tree. Alignment metrics are then computed per gene pair and
per sequence.

## Pipelines

The work is split into two sets of notebooks:

| Folder | What it does | How often |
|---|---|---|
| [`notebooks/`](notebooks) | The main analysis: get data, build gene pairs, align with PRANK, compute metrics | Every time the analysis changes |
| [`guide_trees/`](guide_trees) | Builds the species tree and, from it, one PRANK guide tree per gene pair | Once per subgroup (see its [README](guide_trees/README.md)) |

Run order for a new subgroup:

```
notebooks/01_get_data → notebooks/02_gene_pairs
  → guide_trees/01 … 07   (species tree, guide trees, scale fit; see guide_trees/README.md)
  → notebooks/03_prank → notebooks/04_aln_analysis
```

| Notebook | Input | Output (in `<group>/<subgroup>/`) |
|---|---|---|
| `01_get_data` | the atlas (`source_path`), NCBI Taxonomy | `<subgroup>.tsv`, `<subgroup>_summary_atlas.tsv`, `source/` |
| `02_gene_pairs` | subgroup atlas, `source/igr_by_genome/` | `gene_pairs/igr_qc.tsv`, `gene_pairs/gene_pairs*.tsv`, `gene_pairs/igr_by_pair/` |
| `03_prank` | `gene_pairs/igr_by_pair/`, `guide_trees/<run>/` | `alignments/<prank run>/` |
| `04_aln_analysis` | an alignment run | `alignments/<run>/metrics_by_pair.tsv`, `metrics_by_seq.tsv` |

`02_gene_pairs` is the only filter on individual IGRs: after renaming with `gene_synonyms`, it
leaves out IGRs with an unknown polarity (only `++`, `--`, `+-`, `-+` are kept) and IGRs with
more than `n_perc` % non-ACGT bases, then builds the gene-pair tables from what is left. Every
IGR and the reason it was left out (if it was) is in `gene_pairs/igr_qc.tsv`; later steps read
IGR lengths from there, not from the atlas.

## Setup

**Python** ≥ 3.10 with `polars`, `numpy`, `biopython`, `ete4`, `pyyaml`, `python-dotenv`, `gdt` and `jupytext`.

**Tools** (paths or commands set in `config.yaml` → `tools:`):
[PRANK](https://github.com/ariloytynoja/prank-msa),
[Clustal Omega](http://www.clustal.org/omega/),
[MAFFT](https://mafft.cbrc.jp/alignment/software/),
[IQ-TREE 3](https://iqtree.github.io/).

**NCBI** (used by `01_get_data` for lineages): a `.env` file at the repo root, not committed:

```
ENTREZ_EMAIL=you@example.org
ENTREZ_API_KEY=...        # optional, raises the request limit
```

**Input data**: the atlas folder set by `source_path` in `config.yaml`, laid out as

```
<source_path>/<group>/
  <group>.tsv  <group>_summary_atlas.tsv  <group>.gdict  tree.nwk
  <AN>/<AN>.fasta  <AN>/<AN>.gff3  <AN>/<AN>_intergenic.fasta
```

## Notebooks and scripts (jupytext)

The notebooks in `notebooks/` and `guide_trees/` are stored in git as plain Python scripts in
[jupytext](https://jupytext.readthedocs.io) "percent" format (e.g. `05_igr_rates.py`; cells start
with `# %%`). The `.ipynb` files are not tracked: they are local copies, paired with the scripts
by `jupytext.toml`, so diffs and merges only show code.

```bash
pip install jupytext
jupytext --sync notebooks/*.py guide_trees/*.py   # after cloning or pulling: (re)create the .ipynb
```

- **Interactive:** open the `.ipynb`. In JupyterLab / Notebook, saving updates both files. In
  VS Code, install the "Jupytext Sync" extension (on the remote host if you use Remote SSH) so
  saving updates both files; without it, run `jupytext --sync <notebook>.ipynb` before committing.
- **Unattended:** run the script from the repo root (it also works from its own folder), with
  flags for the run-control settings (`--help` lists them and their defaults):
  ```bash
  mkdir -p logs
  nohup python -u notebooks/05_igr_rates.py --groups plants_plt/poaceae --workers 16 \
      > logs/05_igr_rates_poaceae.log 2>&1 &
  ```
  Shell lines (`!grep ...`) are comments in the script, so they are skipped.

### Run-control settings

Settings that only control a run, not its results, are set at the top of each notebook with
`params()`: which subgroups (`groups`), whether to redo finished work (`overwrite`) and how
many parallel jobs (`workers`), where the step has them. In a notebook, edit the defaults in
that cell; as a script, override them with flags:

```python
P = params(groups="all", overwrite=False, workers=32)  # the defaults
ALL = get_all(P.groups)
```

```bash
python notebooks/05_igr_rates.py --groups plants_plt/poaceae plants_plt/solanaceae --overwrite
python notebooks/05_igr_rates.py --groups plants_plt --workers 8   # every listed plants_plt subgroup
python notebooks/05_igr_rates.py --help
```

`--groups` takes `all`, a group from `config.yaml`, or single subgroups as `group/subgroup`.
Settings that change the results (models, thresholds, seeds) stay as constants in the notebook
and are recorded in `run.json`.
- Commit the `.py` files. Outputs (tables, plots) stay in your local `.ipynb`; results that
  matter are written to the run folders.

## Configuration

Settings live in two places; notebooks read them through `project.py`.

**`config.yaml`** (repo root): shared by everything.

| Key | Meaning |
|---|---|
| `source_path` | the atlas folder, relative to the repo root |
| `tools` | command or path for each external tool |
| `groups` | the subgroups that exist, `{group: [subgroup, ...]}` |
| `gene_synonyms` | old gene name -> current name, for gene labels (`guide_trees/01`) and IGR names (`02_gene_pairs`) |
| `defaults` | default settings, overridable per subgroup (e.g. the gene-pair filter thresholds) |
| `runs` | default run name for each step, overridable per subgroup |

**`<group>/<subgroup>/<subgroup>.yaml`**: one per subgroup, next to its TSV. Anything set here
wins over `config.yaml` (`defaults:` keys at the top level, run names under `runs:`).

| Key | Used by | Meaning |
|---|---|---|
| `lineage_keywords` | `01_get_data` | keep genomes whose NCBI lineage contains any of these taxa |
| `min_genomes`, `min_genome_frac`, `min_mean_len` | `02_gene_pairs` | keep a gene pair if `mean_len > min_mean_len` and it is in ≥ `max(min_genomes, min_genome_frac × n)` genomes |
| `gene_synonyms` | `guide_trees/01`, `02_gene_pairs`, `05`, `07` | replaces the `config.yaml` list whole (not merged); `{}` turns renaming off |
| `n_perc` | `02_gene_pairs` | leave out an IGR if more than `n_perc` % of its bases are not A/C/G/T (one decimal, e.g. `10.0`) |
| `outgroup` | `guide_trees/04` | ANs the species tree is rooted on (must form a clade) |
| `guide_tree_scale`, `guide_tree_scale_source` | `guide_trees/05` | branch-length scale for the guide trees (set by hand, see `guide_trees/README.md`) |
| `exclude_pairs` | `guide_trees/05`–`07`, `03_prank`, `04` | gene pairs left out of every step after `02_gene_pairs` (recorded as `excluded` in each `run.json`) |
| `runs` | all | per-subgroup run names |

Settings that belong to one run (thresholds, tool flags) stay as constants at the top of each
notebook and are recorded in that run's `run.json`.

### `project.py`

```python
import sys
from pathlib import Path
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(_here.parent))   # repo root: notebooks live one level down
from project import get_info, get_all, params, tool, log

info = get_info("plants_plt", "solanaceae")
info["paths"]["igr_by_pair"]   # every folder and file of the subgroup
info["runs"]["prank"]          # run names (config.yaml, overridden by <subgroup>.yaml)
info["config"]["outgroup"]     # defaults + <subgroup>.yaml

get_all()                       # {group: {subgroup: info}} for every subgroup in config.yaml
get_all(["plants_plt/poaceae"]) # only some (also a group name, or "all")
params(groups="all", workers=32)  # run-control defaults, overridden by command-line flags
```

Each notebook starts with `P = params(...)` and `ALL = get_all(P.groups)` (see
[Run-control settings](#run-control-settings)).

## Runs

Every step that runs a tool writes into a named run folder (`alignments/<run>/`,
`species_tree/mafft/<run>/`, ...) with a `run.json` recording its settings, inputs, tool
versions, status and the runs it was built on. This makes it possible to keep several versions
side by side (e.g. PRANK with different flags) and to trace any output back to its inputs.

- To try new settings, use a **new run name** (in `<subgroup>.yaml` → `runs:`).
- Re-running an existing run with **different settings** stops with an error, unless the
  step is run with `--overwrite` (or `overwrite=True` in its `params()` cell).
- Each step **refuses to start** unless the run it depends on has `status: complete`.
- `notebooks/03_prank` refuses guide trees whose scale was never fitted, unless `ALLOW_UNSCALED = True`.

### Pipeline status

`status.py` reads every `run.json` (nothing is changed) and prints where each subgroup is:

```bash
python status.py                              # every subgroup in config.yaml
python status.py --groups plants_plt/poaceae  # some (same names as the steps' --groups)
python status.py --long                       # one line per step, with run names and errors
python status.py --all                        # also run folders other than the configured ones
```

Each cell is the run the subgroup is configured to use, as `<status> <MM-DD>`: `ok`,
`err` (complete with errors), `part` (first half done), `FAIL`, `int` (interrupted), `run`
(running, or died without a trace), `-` (not run). Failures and errors are listed under the
tables. `ok*` means there is no `run.json` (output made before run records existed), so the
date is the output file's.

### Logs and launch records

While a step works on a subgroup, `log()` also appends to a `run.log` in that step's output
folder (next to its `run.json`; `01_get_data` uses `source/`, `02_gene_pairs` uses
`gene_pairs/`, `06` uses `alignments/<run>/polarity/`, `07` uses `<group>/cross_family/<run>/`).

- Each launch starts with a header: date, step, notebook or script, host, the `params()`
  settings, the git commit (and any uncommitted changes) and the command line.
- The same is recorded in `run.json` under `launches.<step>`, so committed results say which
  code produced them.
- If a script stops with an error, the traceback goes to `run.log` and `run.json` gets
  `status: failed` with the `error`. Ctrl-C or `kill <pid>` gives `status: interrupted`.
  `04` and `06` only add a section to the alignment run's `run.json`, so their errors are
  recorded under `launches.<step>` and the alignment run's own status is left alone.
- In a notebook, errors are shown by Jupyter as usual and are not recorded.
- `run.log` files are not tracked by git (`*.log`); `run.json` files are.

## Adding a subgroup

1. Add it under `groups:` in `config.yaml`.
2. Create `<group>/<subgroup>/<subgroup>.yaml` with at least `lineage_keywords` (and
   `qc_excluded_ANs.tsv`, one `AN` column, if genomes must be excluded).
3. Run `01_get_data` and `02_gene_pairs`.
4. Add `outgroup` to the YAML and build the guide trees (`guide_trees/README.md`).
5. Run `03_prank` and `04_aln_analysis`.

## Layout

```
config.yaml             project settings
project.py              helpers used by every notebook
status.py               where each subgroup is in the pipeline (reads the run.json files)
jupytext.toml           pairs every notebook with a .py script (the tracked copy)
notebooks/              main pipeline (.py tracked, .ipynb local)
guide_trees/            species tree and guide trees (.py tracked, .ipynb local)
<group>/
  <group>.tsv, <group>_summary_atlas.tsv, tree.nwk     copied from the atlas
  <subgroup>/
    <subgroup>.yaml, <subgroup>.tsv, <subgroup>_summary_atlas.tsv, qc_excluded_ANs.tsv
    source/             genomes/, gff3/, igr_by_genome/   (copies from the atlas)
    gene_pairs/         gene_pairs*.tsv, igr_by_pair/
    species_tree/       cds/<run>/, mafft/<run>/, iqtree/<run>/
    guide_trees/<run>/  one guide tree per gene pair, scale/<clustalo run>/
    alignments/<run>/   one alignment per gene pair, run.json, metrics
```

**In git:** configuration, notebooks, every `run.json`, QC and summary tables, and the final
species trees. **Not in git** (re-created by the notebooks): copies from the atlas, FASTAs,
alignments, per-gene-pair trees, logs and per-sequence tables. See `.gitignore`.