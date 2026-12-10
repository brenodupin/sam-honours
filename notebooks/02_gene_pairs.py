# %%
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import polars as pl
from Bio import SeqIO

# project.py is in the repo root, one level up from this file (or from the notebook's folder)
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(_here.parent))
from project import (
    POLARITY,
    apply_gene_synonyms,
    end_run_log,
    get_all,
    log,
    params,
    start_run_log,
    update_run_json,
)

# %%
# run control; as a script: --groups plants_plt/poaceae (see --help)
#P = params(groups=["plants_plt/brassicaceae"])
P = params(groups="all")
ALL = get_all(P.groups)

for g, subs in ALL.items():
    print(f"{g}: {list(subs)}")

# %% [markdown]
# ## Gene-pair tables

# %%
for g, subs in ALL.items():
    for subg, info in subs.items():
        end_run_log()  # log() stops writing to the previous subgroup's run.log
        p, cfg = info["paths"], info["config"]
        if not p["atlas"].exists():
            log(f"{g}/{subg}: no {p['atlas'].name}, run 01 first; skipping")
            continue
        # log() also -> gene_pairs/run.log; the run is recorded in gene_pairs/run.json
        start_run_log(p["gene_pairs_dir"], p["gene_pairs_dir"] / "run.json")

        n_genomes_total = pl.read_csv(p["tsv"], separator="\t").height
        atlas = pl.read_csv(p["atlas"], separator="\t")
        # old gene names -> current ones (gene_synonyms), before anything is counted
        atlas, n_renamed = apply_gene_synonyms(atlas, info["gene_synonyms"])
        if n_renamed:
            log(f"{g}/{subg}: {n_renamed} IGRs renamed with gene_synonyms")

        # only IGRs with a known polarity (++, --, +-, -+); TIGRE marks an unresolved strand '?'
        # (e.g. trans-spliced rps12), which has no polarity class
        strands = pl.col("gene_pair").cast(pl.String).str.extract(r"_([^_]*)$")
        known = strands.is_in(list(POLARITY)).fill_null(False)
        unknown_pairs = sorted(atlas.filter(~known)["gene_pair"].unique().to_list())
        n_unknown = atlas.height - atlas.filter(known).height
        atlas = atlas.filter(known)
        if n_unknown:
            log(
                f"{g}/{subg}: {n_unknown} IGRs with an unknown polarity left out"
                f" ({len(unknown_pairs)} gene pairs: {unknown_pairs})"
            )

        gene_pairs = (
            atlas.group_by("gene_pair")
            .agg(
                pl.col("AN").n_unique().alias("n_genomes"),
                pl.len().alias("igr_count"),
                pl.col("Length").mean().alias("mean_len"),
                pl.col("Length").median().alias("median_len"),
                pl.col("Length").std().alias("std_len"),
                pl.col("Length").quantile(0.25).alias("q1_len"),
                pl.col("Length").quantile(0.5).alias("q2_len"),
                pl.col("Length").quantile(0.75).alias("q3_len"),
                pl.col("Length").quantile(0.99).alias("q99_len"),
                pl.col("Length").min().alias("min_len"),
                pl.col("Length").max().alias("max_len"),
            )
            .with_columns((pl.col("n_genomes") / n_genomes_total).alias("genome_frac"))
            .select(
                "gene_pair",
                "n_genomes",
                "genome_frac",
                pl.exclude("gene_pair", "n_genomes", "genome_frac"),
            )
            .sort("n_genomes", "igr_count", descending=True)
            .with_columns(pl.col(pl.Float32, pl.Float64).round(2))
        )

        # gene pairs that also occur with the opposite polarity
        flipped = (
            gene_pairs.with_columns(
                pl.col("gene_pair")
                .str.replace(r"_[+-]{2}$", "")
                .alias("gene_pair_cleaned")
            )
            .filter(pl.len().over("gene_pair_cleaned") > 1)
            .sort("gene_pair")
        )

        min_genomes = max(cfg["min_genomes"], cfg["min_genome_frac"] * n_genomes_total)
        filtered = gene_pairs.filter(
            pl.col("n_genomes") >= min_genomes,
            pl.col("mean_len") > cfg["min_mean_len"],
        ).sort("std_len")

        p["gene_pairs_dir"].mkdir(parents=True, exist_ok=True)
        gene_pairs.write_csv(p["gene_pairs"], separator="\t")
        flipped.write_csv(p["gene_pairs_flipped"], separator="\t")
        filtered.write_csv(p["gene_pairs_filtered"], separator="\t")
        log(
            f"{g}/{subg}: {gene_pairs.height} gene pairs | {filtered.height} kept"
            f" (n_genomes >= {min_genomes:g} of {n_genomes_total}, mean_len > {cfg['min_mean_len']})"
            f" | {flipped.height} in flipped"
        )
        update_run_json(
            p["gene_pairs_dir"] / "run.json",
            step="02_gene_pairs",
            status="tables_done",  # "complete" once the FASTAs below are written
            date=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            min_genomes=cfg["min_genomes"],
            min_genome_frac=cfg["min_genome_frac"],
            min_mean_len=cfg["min_mean_len"],
            n_genomes=n_genomes_total,
            n_gene_pairs=gene_pairs.height,
            n_kept=filtered.height,
            gene_synonyms=info["gene_synonyms"],
            n_renamed_igrs=n_renamed,
            allowed_polarity=sorted(POLARITY),
            n_igrs_unknown_polarity=n_unknown,
            gene_pairs_unknown_polarity=unknown_pairs,
        )

# %% [markdown]
# ## One IGR FASTA per kept gene pair

# %%
for g, subs in ALL.items():
    for subg, info in subs.items():
        end_run_log()  # log() stops writing to the previous subgroup's run.log
        p = info["paths"]
        if not p["gene_pairs_filtered"].exists():
            continue
        start_run_log(p["gene_pairs_dir"], p["gene_pairs_dir"] / "run.json")

        atlas, _ = apply_gene_synonyms(
            pl.read_csv(p["atlas"], separator="\t"), info["gene_synonyms"]
        )
        kept = pl.read_csv(p["gene_pairs_filtered"], separator="\t")[
            "gene_pair"
        ].to_list()

        # AN -> {IGR ID: gene_pair}, only for the kept gene pairs
        wanted = atlas.filter(pl.col("gene_pair").is_in(kept)).select(
            "AN", pl.col("ID").cast(pl.String), "gene_pair"
        )
        id_to_gp_by_an: dict[str, dict[str, str]] = {}
        for an, igr_id, gp in wanted.iter_rows():
            id_to_gp_by_an.setdefault(an, {})[igr_id] = gp

        # parse each genome's IGR FASTA once, dispatching records to their gene pair
        records_by_gp = defaultdict(list)
        missing = []
        for an, id_to_gp in id_to_gp_by_an.items():
            fasta = p["igr_by_genome"] / f"{an}_intergenic.fasta"
            if not fasta.exists():
                missing.append(an)
                continue
            for rec in SeqIO.parse(fasta, "fasta"):
                gp = id_to_gp.get(rec.id)
                if gp is not None:
                    records_by_gp[gp].append(rec)

        # rebuilt from scratch, so gene pairs that no longer pass the filter don't linger
        out_dir = p["igr_by_pair"]
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        for gp, records in records_by_gp.items():
            SeqIO.write(records, out_dir / f"gp_{gp}.fasta", "fasta")

        n_found = sum(len(r) for r in records_by_gp.values())
        log(
            f"{g}/{subg}: {len(records_by_gp)}/{len(kept)} FASTAs written | {n_found}/{wanted.height} IGRs found"
            + (
                f" | no IGR FASTA for {len(missing)} ANs: {missing[:5]}"
                if missing
                else ""
            )
        )
        update_run_json(
            p["gene_pairs_dir"] / "run.json",
            status="complete",
            date=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            n_fastas=len(records_by_gp),
            n_igrs=n_found,
            n_genomes_without_igr_fasta=len(missing),
            genomes_without_igr_fasta_first10=missing[:10],
        )
