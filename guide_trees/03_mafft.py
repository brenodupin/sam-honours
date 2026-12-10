# %%
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from Bio import SeqIO

# project.py is in the repo root, one level up from this file (or from the notebook's folder)
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(_here.parent))
from project import (
    check_run_settings,
    end_run_log,
    get_all,
    log,
    params,
    start_run_log,
    tool,
    update_run_json,
)

# %%
# run control; as a script: --groups plants_plt/poaceae --overwrite --workers 16 (see --help)
#   overwrite: re-align every gene and allow changing the settings of an existing run
#   workers: MAFFT threads (--thread); speed only, so not a setting of the run
P = params(groups="all", overwrite=False, workers=32)
ALL = get_all(P.groups)
OVERWRITE = P.overwrite

MODE = "nt"  # "nt": plain nucleotide alignment ("codon" will be added later)
MAFFT_ARGS = ["--auto"]  # MAFFT picks the strategy; --thread comes from workers above
THREADS = P.workers

# thresholds for flagging, not for removing anything
GAPPY_COL = (
    0.5  # a column is 'gappy' if more than this fraction of sequences has a gap there
)
LOW_IDENTITY = (
    0.9  # flag sequences whose identity to the column consensus is below this
)

if MODE != "nt":
    raise NotImplementedError(f"MODE={MODE!r} is not implemented yet; use 'nt'")
MAFFT = tool("mafft")
if shutil.which(MAFFT) is None:
    raise FileNotFoundError(f"'{MAFFT}' not found in PATH")
mafft_version = subprocess.run(
    [MAFFT, "--version"], capture_output=True, text=True
).stderr.strip()
print(f"MAFFT: {mafft_version}")


# %%
def read_fasta(path: Path) -> dict[str, str]:
    return {rec.id: str(rec.seq).upper() for rec in SeqIO.parse(path, "fasta")}


def run_mafft(fasta_in: Path, aln_out: Path, log_file: Path) -> None:
    """Align one gene; write to a temporary file first so a crash never leaves a partial alignment."""
    cmd = [MAFFT, *MAFFT_ARGS, "--thread", str(THREADS), str(fasta_in)]
    tmp = aln_out.with_suffix(".tmp")
    with open(tmp, "w") as out, open(log_file, "a") as log_fh:
        log_fh.write(
            f"\n# {datetime.now():%Y-%m-%d %H:%M:%S} | {' '.join(cmd)} > {aln_out.name}\n"
        )
        log_fh.flush()
        result = subprocess.run(cmd, stdout=out, stderr=log_fh)
    if result.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"MAFFT failed on {fasta_in.name} (exit {result.returncode}), see {log_file.name}"
        )
    tmp.replace(aln_out)


def check_alignment(
    label: str, unaligned: dict[str, str], aligned: dict[str, str]
) -> tuple[dict, list[dict]]:
    """Per-gene summary and per-sequence rows for one alignment."""
    ids = list(aligned)
    mat = np.array([list(aligned[i]) for i in ids], dtype="U1")
    n_seq, aln_len = mat.shape
    gaps = mat == "-"

    # consensus = most common non-gap base per column; identity counted on the sequence's own non-gap sites
    consensus = []
    for col in mat.T:
        bases, counts = np.unique(col[col != "-"], return_counts=True)
        consensus.append(bases[counts.argmax()] if len(bases) else "-")
    consensus = np.array(consensus, dtype="U1")
    matches = (mat == consensus) & ~gaps
    non_gap = (~gaps).sum(axis=1)
    identity = np.where(non_gap > 0, matches.sum(axis=1) / np.maximum(non_gap, 1), 0.0)

    gap_frac_seq = gaps.mean(axis=1)
    max_in_len = max(len(s) for s in unaligned.values())

    gene_row = {
        "label": label,
        "n_seqs_in": len(unaligned),
        "n_seqs_aln": n_seq,
        "same_ids": set(unaligned) == set(aligned),
        "same_sequences": all(
            aligned[i].replace("-", "") == unaligned.get(i) for i in ids
        ),
        "max_unaligned_len": max_in_len,
        "aln_len": aln_len,
        "inflation": round(aln_len / max_in_len, 3),
        "gap_pct": round(100 * gaps.mean(), 2),
        "gappy_cols": int((gaps.mean(axis=0) > GAPPY_COL).sum()),
        "min_identity": round(float(identity.min()), 3),
        "min_identity_AN": ids[int(identity.argmin())],
        "n_low_identity": int((identity < LOW_IDENTITY).sum()),
    }
    seq_rows = [
        {
            "label": label,
            "AN": an,
            "ungapped_len": int(non_gap[k]),
            "gap_frac": round(float(gap_frac_seq[k]), 3),
            "identity_to_consensus": round(float(identity[k]), 3),
        }
        for k, an in enumerate(ids)
    ]
    return gene_row, seq_rows


# %%
for g, subs in ALL.items():
    for subg, info in subs.items():
        end_run_log()  # log() stops writing to the previous subgroup's run.log
        p = info["paths"]
        cds_run, mafft_run = info["runs"]["cds"], info["runs"]["mafft"]
        cds_dir = p["species_tree"] / "cds" / cds_run
        fasta_dir = cds_dir / "fasta"
        qc_file = cds_dir / "label_qc.tsv"
        run_dir = p["species_tree"] / "mafft" / mafft_run
        aln_dir = run_dir / "aln"
        log_file = run_dir / "mafft.log"
        run_json = run_dir / "run.json"
        log(f"{g}/{subg} | mafft run: {mafft_run} | cds run: {cds_run}")

        # --- the cds run must be complete (01 and 02 both done with the same settings)
        cds_json = cds_dir / "run.json"
        cds_info = json.loads(cds_json.read_text()) if cds_json.exists() else {}
        if cds_info.get("status") != "complete":
            raise RuntimeError(
                f"cds/{cds_run} is not complete (status: {cds_info.get('status')}); run 01 and 02"
            )

        settings = {"cds_run_name": cds_run, "mode": MODE, "mafft_args": MAFFT_ARGS}
        check_run_settings(run_json, settings, OVERWRITE)
        aln_dir.mkdir(parents=True, exist_ok=True)
        start_run_log(run_dir, run_json)  # log() also -> run_dir/run.log

        # --- genes and expected sequences come from the QC table, not from the folder contents
        qc = pl.read_csv(qc_file, separator="\t", infer_schema_length=0)
        kept = qc.filter(
            (pl.col("label_included") == "true") & (pl.col("status") == "kept")
        )
        expected = {lab: set(df["AN"]) for (lab,), df in kept.group_by("label")}
        labels = sorted(expected)
        log(f"  {len(labels)} genes included in cds/{cds_run}")

        # --- every input FASTA must exist and match the QC exactly
        unaligned, input_problems = {}, []
        for label in labels:
            fasta = fasta_dir / f"{label}.fasta"
            if not fasta.exists():
                input_problems.append(f"{label}: missing {fasta.name}")
                continue
            seqs = read_fasta(fasta)
            missing, extra = expected[label] - set(seqs), set(seqs) - expected[label]
            if missing or extra:
                input_problems.append(
                    f"{label}: FASTA does not match QC ({len(missing)} missing, {len(extra)} extra)"
                )
                continue
            unaligned[label] = seqs
        if input_problems:
            for prob in input_problems:
                print(f"    {prob}")
            raise RuntimeError(
                "Input FASTAs do not match the QC table; re-run 02_cds_fasta first"
            )

        # --- run.json is written before aligning (status 'running') and completed at the end,
        # so an interrupted run is still recorded with its settings
        update_run_json(
            run_json,
            run_name=mafft_run,
            group=g,
            subgroup=subg,
            status="running",
            date_started=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            date_finished=None,
            **settings,
            mafft_threads=THREADS,
            cds_settings={
                k: cds_info.get(k)
                for k in ("coverage_min", "min_rel_len", "gene_synonyms", "label_synonyms", "gene_types")
            },
            mafft=MAFFT,
            mafft_path=shutil.which(MAFFT),
            mafft_version=mafft_version,
            input_dir=str(cds_dir.relative_to(p["dir"])),
            n_genes=len(labels),
            genes=labels,
        )

        # --- align
        n_run = n_skip = 0
        for label in labels:
            fasta, aln = fasta_dir / f"{label}.fasta", aln_dir / f"{label}.fasta"
            if (
                not OVERWRITE
                and aln.exists()
                and aln.stat().st_mtime >= fasta.stat().st_mtime
            ):
                n_skip += 1
                continue
            run_mafft(fasta, aln, log_file)
            n_run += 1
        log(
            f"  aligned {n_run}, skipped {n_skip} (up to date) -> {aln_dir.relative_to(p['dir'])}/"
        )

        # --- check every alignment
        gene_rows, seq_rows = [], []
        for label in labels:
            gene_row, rows = check_alignment(
                label, unaligned[label], read_fasta(aln_dir / f"{label}.fasta")
            )
            gene_rows.append(gene_row)
            seq_rows.extend(rows)
        aln_qc = pl.DataFrame(gene_rows)
        seq_qc = pl.DataFrame(seq_rows)
        aln_qc.write_csv(run_dir / "aln_qc.tsv", separator="\t")
        seq_qc.write_csv(run_dir / "aln_seq_qc.tsv", separator="\t")

        update_run_json(
            run_json,
            status="complete",
            date_finished=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
            total_aln_len=int(aln_qc["aln_len"].sum()),
        )

        # --- summary
        broken = aln_qc.filter(~pl.col("same_ids") | ~pl.col("same_sequences"))
        print(f"  alignments that lost or changed sequences: {broken.height}")
        print(
            f"  total alignment length: {aln_qc['aln_len'].sum():,} bp"
            f" | median gap %: {aln_qc['gap_pct'].median()}"
            f" | median inflation: {aln_qc['inflation'].median()}"
        )
        print("  genes sorted by gap % (top 10):")
        print(
            aln_qc.sort("gap_pct", descending=True)
            .select(
                "label",
                "n_seqs_aln",
                "max_unaligned_len",
                "aln_len",
                "inflation",
                "gap_pct",
                "gappy_cols",
                "min_identity",
                "min_identity_AN",
            )
            .head(10)
        )
        low = seq_qc.filter(pl.col("identity_to_consensus") < LOW_IDENTITY).sort(
            "identity_to_consensus"
        )
        print(f"  sequences with identity to consensus < {LOW_IDENTITY}: {low.height}")
        if low.height:
            print(
                low.group_by("AN")
                .agg(pl.len().alias("genes"), pl.col("label").str.join(","))
                .sort("genes", descending=True)
            )

        stale = {f.stem for f in aln_dir.glob("*.fasta")} - set(labels)
        if stale:
            print(
                f"  note: {len(stale)} alignments in aln/ are from genes no longer included: {sorted(stale)}"
            )

# %%
# Per-sequence view for one gene, worst first; last subgroup
seq_qc.filter(pl.col("label") == "PLT-YCF1").sort("identity_to_consensus")
