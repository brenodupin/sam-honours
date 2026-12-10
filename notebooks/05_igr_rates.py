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
from ete4 import Tree
from scipy.optimize import minimize_scalar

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
#   overwrite: refit every gene pair and allow changing the settings of an existing run
#   workers: IQ-TREE runs in parallel, one thread each
P = params(groups="all", overwrite=False, workers=32)
ALL = get_all(P.groups)
OVERWRITE = P.overwrite
WORKERS = P.workers

# One rate per IGR: IQ-TREE keeps the PRANK guide tree (topology and relative branch lengths, i.e.
# the CDS species tree pruned to the pair's genomes) and fits a single factor that stretches it to
# the IGR's substitutions (-blscale), as guide_trees/07_refine_scale does on Clustal Omega
# alignments. The guide tree was already scaled by guide_tree_scale, so
#   rate_vs_cds = fitted factor x guide_tree_scale   (IGR substitutions per CDS substitution)
# Gaps are missing data: this is a substitution rate; indels are measured by 04_aln_analysis.
MODEL = "GTR+F+G4"  # one fixed model for every gene pair, so rates are comparable (same as 07)
SEED = 12345
MIN_VARIABLE_SITES = (
    10  # fewer variable columns: rate kept in the table but flagged unreliable
)

# Length evolution: for each gene pair, a Brownian-motion (BM) rate of log IGR length on the CDS
# species tree pruned to the pair's genomes (branch lengths in CDS substitutions/site), fitted by
# REML with a nugget (extra variance at the tips, e.g. annotation noise in where an IGR starts and
# ends, or IGR copies that differ). length_rate = BM variance of ln(length) per CDS substitution
# per site: 0 = length never changes; larger = length drifts faster along the tree. Uses the
# atlas IGR lengths (all genomes that have the pair), not the alignments.
MIN_GENOMES_LENGTH = 5  # fewer genomes: no length rate

ALN_PATTERN = "gp_{gp}_aligned.fasta"

IQTREE = tool("iqtree")
if shutil.which(IQTREE) is None:
    raise FileNotFoundError(
        f"'{IQTREE}' not found in PATH; check tools.iqtree in config.yaml"
    )
iqtree_version = (
    subprocess.run([IQTREE, "--version"], capture_output=True, text=True)
    .stdout.splitlines()[0]
    .strip()
)
print(f"IQ-TREE: {iqtree_version}")


# %%
def read_aln(path: Path) -> tuple[list[str], np.ndarray]:
    """Aligned FASTA -> (ids, 2D uint8 array of upper-case ASCII codes, n x L)."""
    ids, chunks = [], []
    with open(path, "rb") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(b">"):
                ids.append(line[1:].split()[0].decode())
                chunks.append([])
            elif line:
                chunks[-1].append(line)
    seqs = [b"".join(c).upper() for c in chunks]
    L = len(seqs[0]) if seqs else 0
    if any(len(s) != L for s in seqs):
        raise ValueError(f"{path}: sequences have different lengths")
    return ids, np.frombuffer(b"".join(seqs), dtype=np.uint8).reshape(len(seqs), L)


def alignment_stats(M: np.ndarray) -> dict:
    """Sequences, columns, variable columns (>= 2 of A/C/G/T; gaps, N and IUPAC ignored), gap %."""
    present = np.stack([(M == ord(b)).any(axis=0) for b in "ACGT"])  # (4, L)
    return {
        "n_seqs": int(M.shape[0]),
        "aln_len": int(M.shape[1]),
        "variable_sites": int((present.sum(axis=0) >= 2).sum()),
        "gap_pct": round(100 * float((M == ord("-")).mean()), 2),
    }


def tree_length(newick: str) -> float:
    return sum(n.dist or 0.0 for n in Tree(newick, parser=5).traverse())


def read_lnl(iqtree_report: Path) -> float | None:
    for line in iqtree_report.read_text().splitlines():
        if line.startswith("Log-likelihood of the tree:"):
            return float(line.split(":")[1].split()[0])
    return None


def fit_rate(gp: str, aln: Path, tree_file: Path, out_dir: Path) -> dict:
    """Fit one factor for the fixed guide tree; reuse an earlier fit unless OVERWRITE.
    A fit counts as done only if IQ-TREE finished it (iqtree_finished): one killed halfway is
    refitted."""
    prefix = out_dir / "iqtree" / f"gp_{gp}"
    treefile = Path(f"{prefix}.treefile")
    if OVERWRITE or not iqtree_finished(prefix):
        cmd = [
            IQTREE, "-s", str(aln), "-te", str(tree_file), "-blscale",
            "-m", MODEL, "-keep-ident", "-T", "1", "--seed", str(SEED),
            "--prefix", str(prefix), "--quiet", "-redo",
        ]  # fmt: skip
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not iqtree_finished(prefix):
            Path(f"{prefix}.error.log").write_text(res.stdout + res.stderr)
            return {"gene_pair": gp, "status": f"iqtree_error (exit {res.returncode})"}
    Path(f"{prefix}.error.log").unlink(
        missing_ok=True
    )  # from an earlier failed attempt
    fitted, guide = tree_length(treefile.read_text()), tree_length(
        tree_file.read_text()
    )
    return {
        "gene_pair": gp,
        "status": "ok",
        "factor": fitted / guide,
        "tree_length": fitted,
        "guide_tree_length": guide,
        "lnL": read_lnl(Path(f"{prefix}.iqtree")),
    }


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2)])


def shared_path_matrix(tree: Tree) -> tuple[list[str], np.ndarray]:
    """Tip names and the BM covariance matrix C: C[i, j] = branch length from the root shared by
    tips i and j (C[i, i] = root-to-tip depth). For a subset of tips, the submatrix is the pruned
    tree's matrix up to a constant, which the REML fit below ignores."""
    names = [leaf.name for leaf in tree.leaves()]
    index = {n: i for i, n in enumerate(names)}
    C = np.zeros((len(names), len(names)))
    for node in tree.traverse():
        if node.is_root or not node.dist:
            continue
        idx = np.array([index[leaf.name] for leaf in node.leaves()])
        C[np.ix_(idx, idx)] += node.dist
    return names, C


def bm_length_rate(y: np.ndarray, C: np.ndarray) -> dict:
    """REML fit of y ~ mean, Var = sigma2 * (C + delta * I): BM rate sigma2 plus a nugget
    tau2 = delta * sigma2. One eigen-decomposition, then a 1-D search over log(delta).
    """
    n = len(y)
    lam, Q = np.linalg.eigh(C)
    lam = np.clip(lam, 0, None)
    z, u = Q.T @ y, Q.T @ np.ones(n)
    scale = max(float(np.mean(np.diag(C))), 1e-12)

    def fit(log_delta):
        d = lam + np.exp(log_delta)
        w = u**2 / d
        mu = (u * z / d).sum() / w.sum()
        r = z - u * mu
        s2 = (r**2 / d).sum() / (n - 1)
        nll = 0.5 * (
            (n - 1) * np.log(max(s2, 1e-300)) + np.log(d).sum() + np.log(w.sum())
        )
        return nll, s2, mu

    lo, hi = np.log(scale * 1e-6), np.log(scale * 1e3)
    best = minimize_scalar(lambda x: fit(x)[0], bounds=(lo, hi), method="bounded")
    nll, s2, mu = fit(best.x)
    delta = float(np.exp(best.x))
    return {
        "length_rate": float(s2),
        "length_nugget": float(s2 * delta),
        "length_mean_log": float(mu),
    }


def length_rates(info: dict, pairs: list[str], species_tree: Path) -> pl.DataFrame:
    """One BM length rate per gene pair, from the lengths of the IGRs 02_gene_pairs kept
    (gene_pairs/igr_qc.tsv) and the CDS species tree."""
    tree = Tree(species_tree.read_text(), parser=5)
    names, C = shared_path_matrix(tree)
    index = {n: i for i, n in enumerate(names)}
    # IGRs that passed 02's per-IGR filters (polarity, n_perc), names already renamed
    atlas = pl.read_csv(
        info["paths"]["igr_qc"], separator="\t", infer_schema_length=None,
        schema_overrides={"AN": pl.String, "ID": pl.String},
    ).filter(pl.col("drop_reason").is_null())
    per_genome = (
        atlas.filter(
            pl.col("gene_pair").is_in(pairs)
            & pl.col("AN").is_in(names)
            & (pl.col("Length") > 0)
        )
        .group_by("gene_pair", "AN")
        .agg(
            pl.col("Length").median().log().alias("log_len")
        )  # IGR copies in one genome: median
    )
    rows = []
    for (gp,), d in per_genome.group_by("gene_pair"):
        row = {"gene_pair": gp, "n_genomes_length": d.height}
        if d.height >= MIN_GENOMES_LENGTH:
            idx = np.array([index[a] for a in d["AN"]])
            row |= bm_length_rate(d["log_len"].to_numpy(), C[np.ix_(idx, idx)])
        rows.append(row)
    schema = {"gene_pair": pl.String, "n_genomes_length": pl.Int64, "length_rate": pl.Float64,
              "length_nugget": pl.Float64, "length_mean_log": pl.Float64}  # fmt: skip
    return pl.DataFrame(rows, schema=schema)


# %%
for g, subs in ALL.items():
    for subg, info in subs.items():
        end_run_log()  # log() stops writing to the previous subgroup's run.log
        p = info["paths"]
        prank_run = info["runs"]["prank"]
        rates_run = info["runs"].get("igr_rates")
        if rates_run is None:
            raise KeyError(
                "no run name for igr_rates; add `igr_rates: <name>` under runs: in config.yaml"
            )
        aln_dir = p["alignments"] / prank_run
        out_dir = aln_dir / "rates" / rates_run
        run_json = out_dir / "run.json"
        log(f"{g}/{subg} | prank run: {prank_run} | rates run: {rates_run}")

        # --- the PRANK run must be complete; its own run.json names the guide trees it used
        aln_json = aln_dir / "run.json"
        if not aln_json.exists():
            log(f"  no {aln_json.relative_to(p['dir'])}, run 03_prank first; skipping")
            continue
        aln_info = json.loads(aln_json.read_text())
        if aln_info.get("status") != "complete":
            raise RuntimeError(
                f"{aln_dir.relative_to(p['dir'])} has status {aln_info.get('status')!r}; "
                "rates need a complete PRANK run (complete_with_errors: fix or exclude those pairs)"
            )
        guide_run = aln_info["guide_trees_run_name"]
        tree_dir = p["guide_trees"] / guide_run
        tree_info = json.loads((tree_dir / "run.json").read_text())
        guide_scale = float(tree_info.get("scale", 1.0))
        log(f"  guide trees: {guide_run} (scale {guide_scale})")

        exclude = set(aln_info.get("excluded") or []) | excluded_pairs(info)
        settings = {
            "prank_run_name": prank_run,
            "guide_trees_run_name": guide_run,
            "model": MODEL,
            "seed": SEED,
            "min_variable_sites": MIN_VARIABLE_SITES,
            "min_genomes_length": MIN_GENOMES_LENGTH,
            "excluded": sorted(exclude),
        }
        check_run_settings(run_json, settings, OVERWRITE)
        start_run_log(out_dir, run_json)  # log() also -> out_dir/run.log

        # --- every gene pair needs an alignment and a guide tree with exactly the same IDs
        gp_df = pl.read_csv(p["gene_pairs_filtered"], separator="\t")
        pairs = [str(gp) for gp in gp_df["gene_pair"] if str(gp) not in exclude]
        jobs, stats, problems = [], {}, []
        for gp in pairs:
            aln, tree_file = (
                aln_dir / ALN_PATTERN.format(gp=gp),
                tree_dir / f"gp_{gp}.nwk",
            )
            if not aln.exists():
                problems.append(f"{gp}: missing {aln.name}")
                continue
            if not tree_file.exists():
                problems.append(f"{gp}: missing tree {tree_file.name}")
                continue
            ids, M = read_aln(aln)
            tips = {
                leaf.name for leaf in Tree(tree_file.read_text(), parser=5).leaves()
            }
            if set(ids) != tips:
                problems.append(
                    f"{gp}: alignment and tree differ ({len(set(ids) - tips)} only in alignment, "
                    f"{len(tips - set(ids))} only in tree)"
                )
                continue
            stats[gp] = alignment_stats(M)
            jobs.append((gp, aln, tree_file))
        if problems:
            log(f"  {len(problems)} of {len(pairs)} gene pairs have problems:")
            for prob in problems:
                print(f"    {prob}")
            raise RuntimeError(
                f"{g}/{subg}: alignments do not match the guide trees; nothing was fitted."
            )

        (out_dir / "iqtree").mkdir(parents=True, exist_ok=True)
        update_run_json(
            run_json,
            run_name=rates_run,
            group=g,
            subgroup=subg,
            status="running",
            date_started=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            date_finished=None,
            **settings,
            guide_tree_scale=guide_scale,
            guide_tree_scale_source=tree_info.get("scale_source"),
            iqtree_run_name=tree_info.get("iqtree_run_name"),
            cds_run_name=tree_info.get("cds_run_name"),
            iqtree=IQTREE,
            iqtree_version=iqtree_version,
            n_gene_pairs=len(jobs),
        )

        # --- fit (gene pairs with no variable column have nothing to fit)
        rows = [
            {"gene_pair": gp, "status": "no_variation"}
            for gp, _, _ in jobs
            if stats[gp]["variable_sites"] == 0
        ]
        to_fit = [job for job in jobs if stats[job[0]]["variable_sites"] > 0]
        log(f"  {len(to_fit)} gene pairs to fit with {MODEL} ({WORKERS} in parallel)")
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = [
                executor.submit(fit_rate, gp, aln, tf, out_dir)
                for gp, aln, tf in to_fit
            ]
            for i, future in enumerate(as_completed(futures), 1):
                rows.append(future.result())
                if i % 25 == 0 or i == len(futures):
                    log(f"    {i}/{len(futures)} fitted")

        schema = {
            "gene_pair": pl.String, "status": pl.String, "factor": pl.Float64,
            "tree_length": pl.Float64, "guide_tree_length": pl.Float64, "lnL": pl.Float64,
        }  # fmt: skip
        rates = (
            pl.DataFrame(rows, schema=schema)
            .join(pl.DataFrame([{"gene_pair": gp, **s} for gp, s in stats.items()]), on="gene_pair", how="left")
            .with_columns(
                (pl.col("factor") * guide_scale).alias("rate_vs_cds"),
                ((pl.col("status") == "ok") & (pl.col("variable_sites") >= MIN_VARIABLE_SITES)).alias("reliable"),
            )
            .select(
                "gene_pair", "status", "rate_vs_cds", "factor", "tree_length", "guide_tree_length",
                "lnL", "n_seqs", "aln_len", "variable_sites", "gap_pct", "reliable",
            )  # fmt: skip
        )
        rates = (
            gp_df.select("gene_pair")
            .cast(pl.String)
            .join(rates, on="gene_pair", how="inner", maintain_order="left")
        )

        # --- length evolution on the CDS species tree (the tree the guide trees were made from)
        species_tree = (
            p["species_tree"]
            / "iqtree"
            / str(tree_info.get("iqtree_run_name"))
            / "tree.nwk"
        )
        if species_tree.exists():
            lengths = length_rates(info, rates["gene_pair"].to_list(), species_tree)
            rates = rates.join(lengths, on="gene_pair", how="left")
            log(
                f"  length rates for {lengths['length_rate'].drop_nulls().len()} gene pairs (species tree {species_tree.relative_to(p['dir'])})"
            )
        else:
            log(
                f"  no species tree at {species_tree.relative_to(p['dir'])}; length rates skipped"
            )
        rates.write_csv(out_dir / "rates_by_pair.tsv", separator="\t")

        ok = rates.filter(pl.col("reliable"))
        errors = rates.filter(pl.col("status").str.starts_with("iqtree_error"))[
            "gene_pair"
        ].to_list()
        summary = {}
        if ok.height:
            r, w = ok["rate_vs_cds"].to_numpy(), ok["variable_sites"].to_numpy().astype(
                float
            )
            summary = {
                "n_reliable": ok.height,
                "median_rate_vs_cds": round(float(np.median(r)), 3),
                "weighted_median_rate_vs_cds": round(weighted_median(r, w), 3),
                "q25_q75_rate_vs_cds": [
                    round(float(q), 3) for q in np.quantile(r, [0.25, 0.75])
                ],
            }
        update_run_json(
            run_json,
            status="complete" if not errors else "complete_with_errors",
            date_finished=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            counts=rates["status"].value_counts().sort("status").rows(),
            errors=errors,
            summary=summary,
            species_tree=(
                str(species_tree.relative_to(p["dir"]))
                if species_tree.exists()
                else None
            ),
            files=["rates_by_pair.tsv"],
        )
        log(
            f"  {rates.height} gene pairs -> {(out_dir / 'rates_by_pair.tsv').relative_to(p['dir'])} | {summary}"
        )
        if errors:
            log(
                f"  [ERROR] IQ-TREE failed for {len(errors)}: {errors} (see iqtree/*.error.log)"
            )
        print(
            rates.select("gene_pair", "rate_vs_cds", "variable_sites", "reliable")
            .sort("rate_vs_cds", descending=True, nulls_last=True)
            .head(10)
        )

# %%
import polars as pl
from project import ROOT

fam = ROOT / "plants_plt" / "brassicaceae"
r = pl.read_csv(
    f"{fam}/alignments/prank_v2/rates/rates_v1/rates_by_pair.tsv", separator="\t"
)
c = pl.read_csv(
    f"{fam}/guide_trees/v2_first_pass/scale/clustalo_v2/scale_estimates.tsv",
    separator="\t",
)
m = (
    r.filter("reliable")
    .join(
        c.select(
            "gene_pair",
            pl.col("scale").alias("clustalo_rate"),
            pl.col("aln_len").alias("clustalo_len"),
            pl.col("gap_pct").alias("clustalo_gap"),
        ),
        on="gene_pair",
    )
    .with_columns((pl.col("rate_vs_cds") / pl.col("clustalo_rate")).alias("ratio"))
)
print(m["ratio"].describe())
print(
    "rank agreement PRANK vs Clustal:",
    m.select(pl.corr("rate_vs_cds", "clustalo_rate", method="spearman")).item(),
)
print(
    "ratio vs PRANK gap %:",
    m.select(pl.corr("ratio", "gap_pct", method="spearman")).item(),
)
print(
    m.sort("ratio")
    .select(
        "gene_pair",
        "rate_vs_cds",
        "clustalo_rate",
        "aln_len",
        "clustalo_len",
        "gap_pct",
        "clustalo_gap",
    )
    .head(8)
)
