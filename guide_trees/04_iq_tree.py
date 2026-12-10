# %%
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import polars as pl
from Bio import SeqIO
from ete4 import Tree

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
#   overwrite: rerun IQ-TREE from scratch and allow changing the settings of an existing run
#   workers: most threads IQ-TREE may use (with THREADS = "AUTO")
#P = params(groups=["plants_plt"], overwrite=False, workers=32)
P = params(groups=["plants_plt/poaceae", "plants_plt/asteraceae"], overwrite=True, workers=28)
ALL = get_all(P.groups)
OVERWRITE = P.overwrite

THREADS = P.workers # fixed thread count (or "AUTO": IQ-TREE picks, up to THREADS_MAX)
# ... up to this many (only used with "AUTO"; or set THREADS to a number)
THREADS_MAX = P.workers
MODEL = "MFP+MERGE"  # ModelFinder per partition, merging similar partitions
RCLUSTER = 10  # % of partition pairs examined while merging (keeps MERGE fast)
UFBOOT = 1000  # ultrafast bootstrap replicates
ALRT = 1000  # SH-aLRT replicates
PARTITION_BY_CODON = (
    False  # one partition per codon position; only for codon-aware alignments
)
SEED = 12345  # fixed seed, so a rerun gives the same tree
EXTRA_ARGS: list[str] = []  # anything else to pass to IQ-TREE

# flagging thresholds, nothing is removed
LOW_UFBOOT = 95
LOW_ALRT = 80
LONG_BRANCH_RATIO = (
    5  # terminal branch this many times longer than its sister clade's average depth
)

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
def charset_name(label: str) -> str:
    """NEXUS-safe partition name (no hyphens)."""
    return label.replace("-", "_")


def write_partitions(path: Path, aln_files: dict[str, Path], by_codon: bool) -> None:
    """NEXUS partition file pointing at each gene alignment by absolute path."""
    lines = ["#nexus", "begin sets;"]
    for label, aln in aln_files.items():
        name = charset_name(label)
        if by_codon:
            for pos in (1, 2, 3):
                lines.append(
                    f"    charset {name}_pos{pos} = {aln.resolve()}: {pos}-.\\3;"
                )
        else:
            lines.append(f"    charset {name} = {aln.resolve()}: *;")
    lines.append("end;")
    path.write_text("\n".join(lines) + "\n")


def run_iqtree(cmd: list[str], log_file: Path) -> None:
    """Run IQ-TREE; full output goes to a log, key lines are echoed here."""
    keys = (
        "Best-fit",
        "BEST SCORE",
        "Log-likelihood of the tree",
        "Total wall-clock",
        "Analysis results written",
        "Merging",
        "Optimal log-likelihood",
    )
    with open(log_file, "a") as log_fh:
        log_fh.write(f"\n# {datetime.now():%Y-%m-%d %H:%M:%S} | {' '.join(cmd)}\n")
        log_fh.flush()
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        for line in proc.stdout:
            log_fh.write(line)
            if line.startswith(keys) or any(k in line for k in ("ERROR", "WARNING")):
                print(f"    {line.rstrip()}")
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"IQ-TREE failed (exit {proc.returncode}), see {log_file}")


def split_support(name: str | None) -> tuple[float | None, float | None]:
    """IQ-TREE labels internal nodes as 'SH-aLRT/UFBoot'."""
    if not name or "/" not in name:
        return None, None
    alrt, ufb = name.split("/")[:2]
    try:
        return float(alrt), float(ufb)
    except ValueError:
        return None, None


def root_on(tree: Tree, outgroup: list[str]) -> bool:
    """Root the tree on the outgroup clade; returns False if the outgroup is not monophyletic."""
    leaves = {leaf.name for leaf in tree.leaves()}
    # move the root away from the outgroup first, so their common ancestor is a proper node
    ingroup_leaf = next(n for n in sorted(leaves) if n not in outgroup)
    tree.set_outgroup(tree[ingroup_leaf])
    mrca = tree.common_ancestor(outgroup) if len(outgroup) > 1 else tree[outgroup[0]]
    if {leaf.name for leaf in mrca.leaves()} != set(outgroup):
        return False
    tree.set_outgroup(mrca)
    return True


def root_split(tree: Tree) -> frozenset[frozenset[str]]:
    """The two leaf sets on either side of the root."""
    return frozenset(
        frozenset(leaf.name for leaf in child.leaves()) for child in tree.children
    )


# %%
for g, subs in ALL.items():
    for subg, info in subs.items():
        end_run_log()  # log() stops writing to the previous subgroup's run.log
        p = info["paths"]
        mafft_run, iqtree_run = info["runs"]["mafft"], info["runs"]["iqtree"]
        mafft_dir = p["species_tree"] / "mafft" / mafft_run
        run_dir = p["species_tree"] / "iqtree" / iqtree_run
        run_json = run_dir / "run.json"
        prefix = run_dir / "iqtree"
        log(f"{g}/{subg} | iqtree run: {iqtree_run} | mafft run: {mafft_run}")

        # --- the alignment run: must be complete; its mode decides what partitioning is allowed
        mafft_json = mafft_dir / "run.json"
        mafft_info = json.loads(mafft_json.read_text()) if mafft_json.exists() else {}
        if mafft_info.get("status") != "complete":
            raise RuntimeError(
                f"mafft/{mafft_run} is not complete (status: {mafft_info.get('status')}); run 03_mafft"
            )
        if PARTITION_BY_CODON and mafft_info.get("mode") != "codon":
            raise ValueError(
                f"PARTITION_BY_CODON needs codon-aware alignments, mafft/{mafft_run} is mode={mafft_info.get('mode')!r}"
            )

        # --- alignments: exactly the genes listed in the MAFFT run, each one rectangular
        aln_files, taxa_per_gene, aln_problems = {}, {}, []
        for label in mafft_info["genes"]:
            aln = mafft_dir / "aln" / f"{label}.fasta"
            if not aln.exists():
                aln_problems.append(f"{label}: missing {aln.name}")
                continue
            records = list(SeqIO.parse(aln, "fasta"))
            if len({len(r.seq) for r in records}) != 1:
                aln_problems.append(
                    f"{label}: sequences of different lengths (not an alignment)"
                )
                continue
            aln_files[label] = aln
            taxa_per_gene[label] = {r.id for r in records}
        if aln_problems:
            for prob in aln_problems:
                print(f"    {prob}")
            raise RuntimeError(f"Problems with alignments in mafft/{mafft_run}")
        all_taxa = set().union(*taxa_per_gene.values())

        # --- outgroup from <subgroup>.yaml; rooted after IQ-TREE, not passed with -o
        # (-o can crash ModelFinder when an outgroup taxon lacks some genes)
        outgroup = info["config"].get("outgroup") or []
        missing_out = [t for t in outgroup if t not in all_taxa]
        if not outgroup or missing_out:
            raise ValueError(
                f"outgroup in {p['yaml'].name} is empty or has taxa not in the alignments: {missing_out}"
            )
        log(f"  {len(aln_files)} genes | {len(all_taxa)} taxa | outgroup: {outgroup}")

        settings = {
            "mafft_run_name": mafft_run,
            "model": MODEL,
            "rcluster": RCLUSTER,
            "ufboot": UFBOOT,
            "alrt": ALRT,
            "partition_by_codon": PARTITION_BY_CODON,
            #"outgroup": outgroup, # outgroup is not a setting of the IQ-TREE run: it is only used to root the finished tree, so changing it re-roots without rerunning IQ-TREE
            "seed": SEED,
            "extra_args": EXTRA_ARGS,
        }
        check_run_settings(run_json, settings, OVERWRITE)
        run_dir.mkdir(parents=True, exist_ok=True)
        start_run_log(run_dir, run_json)  # log() also -> run_dir/run.log

        partition_file = run_dir / "partitions.nex"
        cmd = [
            IQTREE,
            "-p",
            str(partition_file),
            "-m",
            MODEL,
            "-B",
            str(UFBOOT),
            "--alrt",
            str(ALRT),
            "-T",
            str(THREADS),
            "--seed",
            str(SEED),
            "--prefix",
            str(prefix),
        ]
        if THREADS == "AUTO":
            cmd += ["--threads-max", str(THREADS_MAX)]
        if "MERGE" in MODEL:
            cmd += ["-rcluster", str(RCLUSTER)]
        cmd += EXTRA_ARGS

        old_info = json.loads(run_json.read_text()) if run_json.exists() else {}
        done = (
            old_info.get("status") == "complete" and Path(f"{prefix}.treefile").exists()
        )

        # --- run IQ-TREE (skipped when this run already finished)
        if done and not OVERWRITE:
            log(
                f"  IQ-TREE already finished for {iqtree_run}, skipping (OVERWRITE = True to redo)"
            )
        else:
            if OVERWRITE:
                cmd.append("-redo")
            write_partitions(partition_file, aln_files, PARTITION_BY_CODON)
            update_run_json(
                run_json,
                run_name=iqtree_run,
                group=g,
                subgroup=subg,
                status="running",
                date_started=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                date_finished=None,
                **settings,
                cds_run_name=mafft_info.get("cds_run_name"),
                mafft_mode=mafft_info.get("mode"),
                mafft_args=mafft_info.get("mafft_args"),
                mafft_version=mafft_info.get("mafft_version"),
                iqtree=IQTREE,
                iqtree_path=shutil.which(IQTREE),
                iqtree_version=iqtree_version,
                threads=THREADS,
                threads_max=THREADS_MAX,
                command=" ".join(cmd),
                n_genes=len(aln_files),
                n_taxa=len(all_taxa),
            )
            log(f"  running: {' '.join(cmd)}")
            run_iqtree(cmd, run_dir / "iqtree_stdout.log")

        # --- root, write the final trees
        ml_tree = Tree(Path(f"{prefix}.treefile").read_text(), parser=1)
        tree = ml_tree.copy()
        outgroup_ok = root_on(tree, outgroup)
        if not outgroup_ok:
            log(
                f"  WARNING: outgroup {outgroup} is not monophyletic in the ML tree; tree left as IQ-TREE wrote it"
            )

        midpoint = ml_tree.copy()
        midpoint.set_outgroup(midpoint.get_midpoint_outgroup())
        midpoint_agrees = outgroup_ok and root_split(midpoint) == root_split(tree)

        tree.write(
            outfile=str(run_dir / "tree_support.nwk"), parser=1
        )  # with SH-aLRT/UFBoot labels
        tree.write(
            outfile=str(run_dir / "tree.nwk"), parser=5
        )  # branch lengths only, for the guide trees

        # --- checks
        leaves = list(tree.leaves())
        leaf_names = {leaf.name for leaf in leaves}
        internal = [n for n in tree.traverse() if not n.is_leaf and not n.is_root]
        supports = [split_support(n.name) for n in internal]
        alrt_vals = [a for a, _ in supports if a is not None]
        ufb_vals = [u for _, u in supports if u is not None]
        bifurcating = all(
            len(n.children) == 2 for n in tree.traverse() if not n.is_leaf
        )

        rows = []
        for leaf in leaves:
            parent = leaf.up
            sister_tips = [
                t for s in parent.children if s is not leaf for t in s.leaves()
            ]
            sister_avg = (
                sum(parent.get_distance(parent, t) for t in sister_tips)
                / len(sister_tips)
                if sister_tips
                else None
            )
            rows.append(
                {
                    "AN": leaf.name,
                    "terminal_branch": leaf.dist,
                    "sister_avg_depth": sister_avg,
                    "ratio_to_sister": (leaf.dist / sister_avg) if sister_avg else None,
                    "n_genes": sum(
                        leaf.name in taxa for taxa in taxa_per_gene.values()
                    ),
                    "in_outgroup": leaf.name in outgroup,
                }
            )
        tree_qc = pl.DataFrame(rows)
        # long branch: longer than LONG_BRANCH_RATIO x the sister clade's average depth, with the
        # tree's median terminal branch as a floor (sisters that are identical have depth ~0)
        floor = float(tree_qc["terminal_branch"].median())
        tree_qc = tree_qc.with_columns(
            (
                pl.col("terminal_branch")
                > LONG_BRANCH_RATIO
                * pl.max_horizontal(
                    pl.col("sister_avg_depth").fill_null(0.0), pl.lit(floor)
                )
            ).alias("long_branch")
        ).sort("terminal_branch", descending=True)
        tree_qc.write_csv(run_dir / "tree_qc.tsv", separator="\t")

        n_zero = tree_qc.filter(pl.col("terminal_branch") < 1e-5).height
        long_tips = tree_qc.filter("long_branch")
        max_depth = max(tree.get_distance(tree, leaf) for leaf in leaves)

        run_info = update_run_json(
            run_json,
            status="complete",
            outgroup=outgroup,
            outgroup_monophyletic=outgroup_ok,
            midpoint_root_agrees=midpoint_agrees,
            tree=str((run_dir / "tree.nwk").relative_to(p["dir"])),
        )
        if not run_info.get("date_finished"):
            update_run_json(
                run_json, date_finished=f"{datetime.now():%Y-%m-%d %H:%M:%S}"
            )

        # --- summary
        print(
            f"  taxa in tree: {len(leaf_names)} / {len(all_taxa)} in alignments | bifurcating: {bifurcating}"
        )
        if leaf_names != all_taxa:
            print(
                f"  WARNING: missing from tree: {sorted(all_taxa - leaf_names)} | extra: {sorted(leaf_names - all_taxa)}"
            )
        print(
            f"  outgroup monophyletic: {outgroup_ok} | midpoint root agrees: {midpoint_agrees}"
        )
        print(
            f"  max root-to-tip: {max_depth:.4f} subst/site | tree length: {sum(n.dist or 0 for n in tree.traverse()):.4f}"
        )
        print(
            f"  internal nodes: {len(internal)} | UFBoot < {LOW_UFBOOT}: {sum(u < LOW_UFBOOT for u in ufb_vals)}"
            f" | SH-aLRT < {LOW_ALRT}: {sum(a < LOW_ALRT for a in alrt_vals)}"
        )
        print(
            f"  zero-length terminal branches (< 1e-5, identical or nearly identical sequences): {n_zero}"
        )
        print(
            f"  long terminal branches (> {LONG_BRANCH_RATIO}x max(sister depth, median terminal {floor:.5f})): {long_tips.height}"
        )
        if long_tips.height:
            print(
                long_tips.select(
                    "AN",
                    "terminal_branch",
                    "sister_avg_depth",
                    "ratio_to_sister",
                    "n_genes",
                )
            )
