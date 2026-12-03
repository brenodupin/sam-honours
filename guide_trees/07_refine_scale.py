# %%
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from Bio import SeqIO
from ete4 import Tree

# project.py is in the repo root, one level up from this file (or from the notebook's folder)
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(_here.parent))
from project import (
    check_run_settings,
    end_run_log,
    excluded_pairs,
    get_all,
    iqtree_finished,
    log,
    params,
    start_run_log,
    tool,
    update_run_json,
)

# %%
# run control; as a script: --groups plants_plt/poaceae --overwrite --workers 16 (see --help)
#   overwrite: rerun every fit and allow changing the settings of an existing estimate
#   workers: IQ-TREE runs in parallel, one thread each
P = params(groups=["plants_plt"], overwrite=False, workers=32)
ALL = get_all(P.groups)
OVERWRITE = P.overwrite
WORKERS = P.workers

ALN_PATTERN = "gp_{gp}_aligned.fasta"
MODEL = "GTR+F+G4"  # one fixed model for every gene pair, so the scales are comparable
SEED = 12345
MIN_VARIABLE_SITES = 10  # gene pairs with fewer variable columns are kept in the table but left out of the summary

IQTREE = tool("iqtree")
if shutil.which(IQTREE) is None:
    raise FileNotFoundError(f"'{IQTREE}' not found in PATH")
iqtree_version = (
    subprocess.run([IQTREE, "--version"], capture_output=True, text=True)
    .stdout.splitlines()[0]
    .strip()
)
print(f"IQ-TREE: {iqtree_version}")


# %%
def tree_length(newick: str) -> float:
    return sum(n.dist or 0.0 for n in Tree(newick, parser=5).traverse())


def alignment_stats(records: list) -> dict:
    """Number of sequences, length, variable columns (>= 2 different bases, gaps ignored), gap %."""
    mat = np.array([list(str(r.seq).upper()) for r in records], dtype="U1")
    gaps = (mat == "-") | (mat == "N")
    variable = sum(len(set(col[~gap_col])) > 1 for col, gap_col in zip(mat.T, gaps.T))
    return {
        "n_seqs": mat.shape[0],
        "aln_len": mat.shape[1],
        "variable_sites": int(variable),
        "gap_pct": round(100 * float(gaps.mean()), 2),
    }


def fit_scale(gp, aln: Path, tree_file: Path, out_dir: Path) -> dict:
    """Fit one scaling factor for the fixed tree (topology and relative branch lengths kept).
    A fit counts as done only if IQ-TREE finished it (iqtree_finished): one killed halfway is
    refitted."""
    prefix = out_dir / f"gp_{gp}"
    treefile = Path(f"{prefix}.treefile")
    if OVERWRITE or not iqtree_finished(prefix):
        cmd = [
            IQTREE,
            "-s",
            str(aln),
            "-te",
            str(tree_file),
            "-blscale",
            "-m",
            MODEL,
            "-keep-ident",
            "-T",
            "1",
            "--seed",
            str(SEED),
            "--prefix",
            str(prefix),
            "--quiet",
            "-redo",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not iqtree_finished(prefix):
            Path(f"{prefix}.error.log").write_text(res.stdout + res.stderr)
            return {
                "gene_pair": gp,
                "status": f"iqtree_error (exit {res.returncode})",
                "scale": None,
            }
    Path(f"{prefix}.error.log").unlink(
        missing_ok=True
    )  # from an earlier failed attempt
    scale = tree_length(treefile.read_text()) / tree_length(tree_file.read_text())
    return {"gene_pair": gp, "status": "ok", "scale": scale}


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2)])


# %%
for g, subs in ALL.items():
    for subg, info in subs.items():
        end_run_log()  # log() stops writing to the previous subgroup's run.log
        p = info["paths"]
        guide_run, aln_run = info["runs"]["guide_trees"], info["runs"]["clustalo"]
        tree_run_dir = p["guide_trees"] / guide_run
        aln_dir = p["alignments"] / aln_run
        out_dir = tree_run_dir / "scale" / aln_run
        run_json = out_dir / "run.json"
        log(f"{g}/{subg} | guide trees: {guide_run} | alignments: {aln_run}")

        tree_json = tree_run_dir / "run.json"
        if not tree_json.exists():
            raise FileNotFoundError(f"{tree_json} not found; run 05_igr_tree first")
        if not (aln_dir / "run.json").exists():
            raise FileNotFoundError(
                f"{aln_dir} has no run.json; run 06_clustalo.ipynb first"
            )
        tree_info = json.loads(tree_json.read_text())
        input_scale = float(tree_info.get("scale", 1.0))

        settings = {
            "tree_run_name": guide_run,
            "aln_run_name": aln_run,
            "model": MODEL,
            "seed": SEED,
            "min_variable_sites": MIN_VARIABLE_SITES,
            "excluded": sorted(excluded_pairs(info)),
        }
        check_run_settings(run_json, settings, OVERWRITE)
        out_dir.mkdir(parents=True, exist_ok=True)
        start_run_log(out_dir, run_json)  # log() also -> out_dir/run.log

        # --- pass 1: every gene pair with a tree needs an alignment with exactly the same IGR IDs
        tree_files = sorted(tree_run_dir.glob("gp_*.nwk"))
        exclude = excluded_pairs(info, [f.stem.removeprefix("gp_") for f in tree_files])
        tree_files = [
            f for f in tree_files if f.stem.removeprefix("gp_") not in exclude
        ]
        if exclude:
            log(f"  excluded (exclude_pairs): {sorted(exclude)}")
        jobs, stats, problems = [], {}, []
        for tree_file in tree_files:
            gp = tree_file.stem.removeprefix("gp_")
            aln = aln_dir / ALN_PATTERN.format(gp=gp)
            if not aln.exists():
                problems.append(f"{gp}: missing {aln.name}")
                continue
            records = list(SeqIO.parse(aln, "fasta"))
            tips = {
                leaf.name for leaf in Tree(tree_file.read_text(), parser=5).leaves()
            }
            ids = {r.id for r in records}
            if ids != tips:
                problems.append(
                    f"{gp}: alignment and tree differ ({len(ids - tips)} only in alignment, {len(tips - ids)} only in tree)"
                )
                continue
            stats[gp] = alignment_stats(records)
            jobs.append((gp, aln, tree_file))

        if problems:
            print(f"  {len(problems)} of {len(tree_files)} gene pairs have problems:")
            for prob in problems:
                print(f"    {prob}")
            raise RuntimeError(
                f"{g}/{subg}: alignments do not match the guide trees; nothing was fitted."
            )
        log(
            f"  {len(jobs)} gene pairs | fitting one scale each with {MODEL} ({WORKERS} in parallel)"
        )

        update_run_json(
            run_json,
            status="running",
            date_started=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            date_finished=None,
            **settings,
            group=g,
            subgroup=subg,
            input_tree_scale=input_scale,
            tree_run_dir=str(tree_run_dir.relative_to(p["dir"])),
            aln_dir=str(aln_dir.relative_to(p["dir"])),
            iqtree=IQTREE,
            iqtree_version=iqtree_version,
        )

        # --- pass 2: fit (gene pairs with no variable site have nothing to fit)
        rows = [
            {"gene_pair": gp, "status": "no_variation", "scale": None}
            for gp, _, _ in jobs
            if stats[gp]["variable_sites"] == 0
        ]
        to_fit = [
            (gp, aln, tf) for gp, aln, tf in jobs if stats[gp]["variable_sites"] > 0
        ]
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = [
                executor.submit(fit_scale, gp, aln, tf, out_dir)
                for gp, aln, tf in to_fit
            ]
            for i, future in enumerate(as_completed(futures), 1):
                rows.append(future.result())
                if i % 25 == 0 or i == len(futures):
                    log(f"    {i}/{len(futures)} fitted")

        est = (
            pl.DataFrame(
                rows,
                schema={
                    "gene_pair": pl.String,
                    "status": pl.String,
                    "scale": pl.Float64,
                },
            )
            .join(
                pl.DataFrame([{"gene_pair": gp, **s} for gp, s in stats.items()]),
                on="gene_pair",
                how="left",
            )
            .with_columns(
                (
                    (pl.col("status") == "ok")
                    & (pl.col("variable_sites") >= MIN_VARIABLE_SITES)
                ).alias("used_in_summary")
            )
            .sort("scale", descending=True, nulls_last=True)
        )
        est.write_csv(out_dir / "scale_estimates.tsv", separator="\t")

        # --- summary: scale relative to the input trees, and the guide_tree_scale to use in 05
        used = est.filter("used_in_summary")
        vals = used["scale"].to_numpy()
        weights = used["variable_sites"].to_numpy().astype(float)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        wmed = weighted_median(vals, weights)
        suggested = input_scale * wmed

        update_run_json(
            run_json,
            status="complete",
            date_finished=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            n_gene_pairs=len(jobs),
            n_used=used.height,
            median=float(med),
            weighted_median=wmed,
            q25=float(q25),
            q75=float(q75),
            suggested_scale=suggested,
        )

        print(est.group_by("status").agg(pl.len().alias("gene_pairs")))
        print(
            f"  used: {used.height}/{len(jobs)} (status ok, >= {MIN_VARIABLE_SITES} variable sites)"
            f" | scale median {med:.2f} [IQR {q25:.2f}-{q75:.2f}] | weighted median (by variable sites) {wmed:.2f}"
            f" | min {vals.min():.2f} | max {vals.max():.2f}"
        )
        print(
            f"  input trees had scale {input_scale}; suggested for {p['yaml'].name}:\n"
            f"    guide_tree_scale: {suggested:.3f}\n"
            f"    guide_tree_scale_source: {out_dir.relative_to(p['dir'])} (weighted median)"
        )

# %%
# Per gene pair: largest scales first (fast-evolving IGRs), with alignment size and variation; last subgroup
est.select(
    "gene_pair",
    "status",
    "scale",
    "n_seqs",
    "aln_len",
    "variable_sites",
    "gap_pct",
    "used_in_summary",
)
