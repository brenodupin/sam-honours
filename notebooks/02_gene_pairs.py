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

# %%
def n_perc_cutoff(value) -> float:
    """`n_perc` from the config: a percentage, 0-100, with at most one decimal (NN.N)."""
    v = float(value)
    if not 0 <= v <= 100 or round(v, 1) != v:
        raise ValueError(f"n_perc must be a percentage (0-100, one decimal), not {value!r}")
    return v


def igr_seq_stats(igr_by_genome: Path, ids_by_an: dict[str, set[str]]) -> pl.DataFrame:
    """seq_len and n_perc (% of bases that are not A/C/G/T, one decimal) of the wanted IGRs,
    read from each genome's IGR FASTA. IGRs without a FASTA record are simply absent."""
    rows = []
    for an, ids in ids_by_an.items():
        fasta = igr_by_genome / f"{an}_intergenic.fasta"
        if not fasta.exists():
            continue
        for rec in SeqIO.parse(fasta, "fasta"):
            if rec.id not in ids:
                continue
            seq = str(rec.seq).upper()
            acgt = sum(seq.count(b) for b in "ACGT")
            n_perc = round(100 * (len(seq) - acgt) / len(seq), 1) if seq else 0.0
            rows.append((an, rec.id, len(seq), n_perc))
    schema = {"AN": pl.String, "ID": pl.String, "seq_len": pl.Int64, "n_perc": pl.Float64}
    return pl.DataFrame(rows, schema=schema, orient="row")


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

        # --- per-IGR filters, before anything is counted; every IGR and why it was left out
        # (if it was) -> gene_pairs/igr_qc.tsv, which every later step reads instead of the atlas
        #   unknown_polarity: only ++, --, +-, -+ are kept; TIGRE marks an unresolved strand '?'
        #                     (e.g. trans-spliced rps12), which has no polarity class
        #   n_perc:           more than n_perc % of the IGR is not A/C/G/T (N and other IUPAC codes)
        n_cut = n_perc_cutoff(cfg["n_perc"])
        atlas = atlas.with_columns(pl.col("AN").cast(pl.String), pl.col("ID").cast(pl.String))
        ids_by_an: dict[str, set[str]] = {}
        for an, igr_id in atlas.select("AN", "ID").iter_rows():
            ids_by_an.setdefault(an, set()).add(igr_id)
        strands = pl.col("gene_pair").cast(pl.String).str.extract(r"_([^_]*)$")
        igr = atlas.join(
            igr_seq_stats(p["igr_by_genome"], ids_by_an), on=["AN", "ID"], how="left"
        ).with_columns(
            pl.when(~strands.is_in(list(POLARITY)).fill_null(False))
            .then(pl.lit("unknown_polarity"))
            .when(pl.col("n_perc") > n_cut)
            .then(pl.lit("n_perc"))
            .otherwise(pl.lit(None, dtype=pl.String))
            .alias("drop_reason")
        )
        p["gene_pairs_dir"].mkdir(parents=True, exist_ok=True)
        igr.write_csv(p["igr_qc"], separator="\t")

        def dropped(reason: str) -> pl.DataFrame:
            return igr.filter(pl.col("drop_reason") == reason)

        unknown_pairs = sorted(dropped("unknown_polarity")["gene_pair"].unique().to_list())
        n_unknown = dropped("unknown_polarity").height
        n_n_perc = dropped("n_perc").height
        n_no_seq = igr.filter(pl.col("seq_len").is_null()).height
        atlas = igr.filter(pl.col("drop_reason").is_null())
        n_igrs_start, n_igrs_passed = igr.height, atlas.height
        if n_unknown:
            log(
                f"{g}/{subg}: {n_unknown} IGRs with an unknown polarity left out"
                f" ({len(unknown_pairs)} gene pairs: {unknown_pairs})"
            )
        log(f"{g}/{subg}: {n_n_perc} IGRs with > {n_cut:.1f}% non-ACGT bases left out")
        if n_no_seq:
            log(f"  note: {n_no_seq} IGRs have no sequence in igr_by_genome (kept, n_perc empty)")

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
        # IGRs in the kept gene pairs: what goes on to igr_by_pair/ and every later step
        n_igrs_final = atlas.filter(pl.col("gene_pair").is_in(filtered["gene_pair"].implode())).height

        p["gene_pairs_dir"].mkdir(parents=True, exist_ok=True)
        gene_pairs.write_csv(p["gene_pairs"], separator="\t")
        flipped.write_csv(p["gene_pairs_flipped"], separator="\t")
        filtered.write_csv(p["gene_pairs_filtered"], separator="\t")
        log(
            f"{g}/{subg}: {gene_pairs.height} gene pairs | {filtered.height} kept"
            f" (n_genomes >= {min_genomes:g} of {n_genomes_total}, mean_len > {cfg['min_mean_len']})"
            f" | {flipped.height} in flipped"
        )
        log(
            f"{g}/{subg}: IGRs {n_igrs_start} in the atlas"
            f" -> {n_igrs_passed} after the per-IGR filters"
            f" (-{n_unknown} unknown polarity, -{n_n_perc} n_perc)"
            f" -> {n_igrs_final} in the {filtered.height} kept gene pairs"
            f" ({100 * n_igrs_final / max(n_igrs_start, 1):.1f}% of the start)"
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
            n_perc=n_cut,
            n_igrs_n_perc=n_n_perc,
            n_igrs_without_sequence=n_no_seq,
            n_igrs_start=n_igrs_start,
            n_igrs_after_igr_filters=n_igrs_passed,
            n_igrs_in_kept_pairs=n_igrs_final,
        )

# %% [markdown]
# ## One IGR FASTA per kept gene pair

# %%
for g, subs in ALL.items():
    for subg, info in subs.items():
        end_run_log()  # log() stops writing to the previous subgroup's run.log
        p = info["paths"]
        if not (p["gene_pairs_filtered"].exists() and p["igr_qc"].exists()):
            continue
        start_run_log(p["gene_pairs_dir"], p["gene_pairs_dir"] / "run.json")

        # IGRs that passed the per-IGR filters above (names already renamed)
        atlas = pl.read_csv(
            p["igr_qc"], separator="\t", schema_overrides={"AN": pl.String, "ID": pl.String}
        ).filter(pl.col("drop_reason").is_null())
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
