# %%
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy import stats

# project.py is in the repo root, one level up from this file (or from the notebook's folder)
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(_here.parent))
from project import (
    ROOT,
    add_polarity,
    apply_gene_synonyms,
    end_run_log,
    get_all,
    log,
    params,
    reverse_gene_pair,
    start_run_log,
    update_run_json,
)

# %%
# run control; as a script: --groups plants_plt (see --help)
# needs >= 2 subgroups of a group that have run 02_gene_pairs
P = params(groups="all")
ALL = get_all(P.groups)

# Is IGR length more conserved between families when the IGR is divergent? (after He et al. 2010,
# Genetics 185: 695, who compared A. thaliana and A. lyrata upstream regions). For every pair of
# families in a group, the same IGR (same flanking genes and orientation, named either way round)
# is matched, and its median length in one family is compared with the other:
#   - correlation and slope of log10 length, per polarity class, and whether the slope differs by
#     class (interaction, joint Wald test)
#   - how much length changed: |log2(length B / length A)| (absolute) and log2(length B / length A)
#     (signed: < 0 = shorter in B), with 95% bootstrap intervals of the medians, compared across
#     all classes (Kruskal-Wallis) and between every two classes (Mann-Whitney, Holm)
#   - optionally without the IGRs at the IR boundaries (EXCLUDE_IR_BOUNDARY, next cell)
# Alignment-free: uses only gene_pairs/gene_pairs_filtered.tsv from 02. Writes to
# <group>/cross_family/length/.
RUN_NAME = "length"
CLASSES = ["tandem", "convergent", "divergent"]
N_BOOT = 5000  # bootstrap resamples for the 95% intervals of the medians
SEED = 12345

# ======================================================================================
# EXCLUDING IGRs AT THE INVERTED-REPEAT (IR) BOUNDARIES
# ======================================================================================
# The four junctions between the IR and the single-copy regions move between lineages (IR
# expansion and contraction). An IGR next to a junction can then change length because the
# junction moved, not because of how it evolves. Switch this on to leave those IGRs out.
#
#   EXCLUDE_IR_BOUNDARY = False -> every shared IGR is used (results in cross_family/length/)
#   EXCLUDE_IR_BOUNDARY = True  -> IGRs at an IR boundary are dropped (results in
#                                  cross_family/length_no_ir_boundary[_any]/), and the dropped
#                                  IGRs are listed in excluded_igrs.tsv with the reason
#
# An IGR is "at an IR boundary" when one of its flanking genes is in IR_BOUNDARY_GENES and:
#   IR_BOUNDARY_RULE = "single_copy" -> the IGR is single-copy in that family (not listed both
#                                       ways), i.e. it touches or spans a junction instead of
#                                       sitting inside the IR
#   IR_BOUNDARY_RULE = "any"         -> always (also IGRs inside the IR next to a junction gene)
# It is excluded when it is at a boundary in EITHER family of a comparison.
#
# IR_BOUNDARY_GENES: genes that flank the junctions in most land-plant plastomes (rps19, rpl22,
# rpl2, trnH at the LSC/IR junctions; ycf1, ndhF, rps15, trnN at the SSC/IR junctions). Names as
# in the gene-pair names. Edit for other groups; mitochondria have no IR: leave the switch off.
EXCLUDE_IR_BOUNDARY = False
IR_BOUNDARY_RULE = "single_copy"  # "single_copy" or "any"
IR_BOUNDARY_GENES = ["RPS19", "RPL22", "RPL2", "TH", "YCF1", "NDHF", "RPS15", "TN"]

# Any other IGRs to leave out, by name in either orientation, e.g. annotation problems:
EXTRA_EXCLUDE: list[str] = []  # e.g. ["TL1|2_YCF2_+-"]
# ======================================================================================
CLASS_COLOR = {"tandem": "#2a78d6", "convergent": "#eb6834", "divergent": "#1baf7a"}
MIN_CLASS_N = 5  # classes with fewer matched IGRs are left out of the tests

matplotlib.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555",
})  # fmt: skip


# %%
def family_table(info: dict) -> pl.DataFrame | None:
    """One row per IGR of a family: canonical name (same for A_B_xy and its reverse), polarity,
    median length."""
    f = info["paths"]["gene_pairs_filtered"]
    if not f.exists():
        return None
    gp, _ = apply_gene_synonyms(
        pl.read_csv(f, separator="\t", infer_schema_length=None), info["gene_synonyms"]
    )
    gp = add_polarity(gp)  # merges IR copies listed both ways
    return gp.select(
        pl.col("gene_pair").map_elements(lambda x: min(x, reverse_gene_pair(x)), return_dtype=pl.String).alias("igr"),
        "gene_a", "gene_b", "polarity", "reverse_listed", "median_len", "n_genomes",
    )  # fmt: skip


def at_ir_boundary(t: pl.DataFrame) -> pl.Series:
    """True for the IGRs of one family that are at an IR boundary (see the settings above)."""
    touches = pl.col("gene_a").is_in(IR_BOUNDARY_GENES) | pl.col("gene_b").is_in(
        IR_BOUNDARY_GENES
    )
    rule = (
        touches & ~pl.col("reverse_listed")
        if IR_BOUNDARY_RULE == "single_copy"
        else touches
    )
    return t.select(rule.alias("b"))["b"]


def ols_hc3(y, X, names):
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    V = XtX_inv @ (X.T * (e**2 / (1 - h) ** 2)) @ X @ XtX_inv
    se = np.sqrt(np.diag(V))
    return beta, se, V, 2 * stats.t.sf(np.abs(beta / se), n - k)


def boot_ci(x: np.ndarray, rng) -> tuple[float, float]:
    """95% bootstrap interval of the median."""
    meds = np.median(rng.choice(x, (N_BOOT, len(x))), axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def rank_biserial(x, y) -> float:
    """> 0: values in x tend to be larger than in y."""
    return 2 * stats.mannwhitneyu(x, y).statistic / (len(x) * len(y)) - 1


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out.tolist()


def compare(m: pl.DataFrame, classes: list[str]):
    """Per class: correlation, slope, length change (absolute and signed, with bootstrap
    intervals). Across classes: slope interaction, correlation and change tests. Pairwise:
    Mann-Whitney between every two classes, on the absolute and on the signed change."""
    rng = np.random.default_rng(SEED)
    xa, xb = np.log10(m["len_a"].to_numpy()), np.log10(m["len_b"].to_numpy())
    signed = np.log2(
        m["len_b"].to_numpy() / m["len_a"].to_numpy()
    )  # > 0: longer in family B
    change = {c: np.abs(signed[(m["polarity"] == c).to_numpy()]) for c in classes}
    direction = {c: signed[(m["polarity"] == c).to_numpy()] for c in classes}
    rows = []
    for c in classes:
        sel = (m["polarity"] == c).to_numpy()
        r = stats.pearsonr(xa[sel], xb[sel])
        lo, hi = boot_ci(change[c], rng)
        slo, shi = boot_ci(direction[c], rng)
        rows.append({
            "class": c, "n": int(sel.sum()), "pearson_r": r.statistic, "pearson_p": r.pvalue,
            "slope": np.polyfit(xa[sel], xb[sel], 1)[0],
            "median_abs_log2_change": float(np.median(change[c])), "abs_ci_low": lo, "abs_ci_high": hi,
            "median_signed_log2_change": float(np.median(direction[c])), "signed_ci_low": slo, "signed_ci_high": shi,
            "frac_changed_10pct": float((change[c] > np.log2(1.1)).mean()),
            "frac_changed_2fold": float((change[c] > 1).mean()),
            "frac_shorter_in_b": float((direction[c] < 0).mean()),
        })  # fmt: skip
    # slope differences: log10 len_b ~ class + log10 len_a + class x log10 len_a (tandem = reference)
    xc = xa - xa.mean()
    cols, names = [np.ones(len(xa)), xc], ["intercept", "log10_len_a"]
    for c in classes[1:]:
        d = (m["polarity"] == c).to_numpy().astype(float)
        cols += [d, d * xc]
        names += [c, f"{c} x log10_len_a"]
    beta, se, V, p = ols_hc3(xb, np.column_stack(cols), names)
    idx = [i for i, n in enumerate(names) if " x " in n]
    tests = {
        "n": len(xa),
        "slope_interaction_wald_p": float(
            stats.chi2.sf(
                beta[idx] @ np.linalg.pinv(V[np.ix_(idx, idx)]) @ beta[idx], len(idx)
            )
        ),
        **{
            f"slope_diff_{n.split(' x ')[0]}_vs_tandem": float(beta[i])
            for i, n in enumerate(names)
            if " x " in n
        },
        **{
            f"slope_diff_{n.split(' x ')[0]}_vs_tandem_p": float(p[i])
            for i, n in enumerate(names)
            if " x " in n
        },
        "abs_change_kruskal_p": float(stats.kruskal(*change.values()).pvalue),
        "signed_change_kruskal_p": float(stats.kruskal(*direction.values()).pvalue),
    }
    rt = rows[0]  # correlations: Fisher z test of each class against tandem
    for row in rows[1:]:
        z = (np.arctanh(row["pearson_r"]) - np.arctanh(rt["pearson_r"])) / np.sqrt(
            1 / (row["n"] - 3) + 1 / (rt["n"] - 3)
        )
        tests[f"r_{row['class']}_vs_tandem_p"] = float(2 * stats.norm.sf(abs(z)))
    pairwise = []
    for measure, values in (("abs_change", change), ("signed_change", direction)):
        block = []
        for c1, c2 in combinations(classes, 2):
            block.append({"measure": measure, "class_1": c1, "class_2": c2,
                          "median_1": float(np.median(values[c1])), "median_2": float(np.median(values[c2])),
                          "mw_p": stats.mannwhitneyu(values[c1], values[c2]).pvalue,
                          "rank_biserial": rank_biserial(values[c1], values[c2])})  # fmt: skip
        for row, ph in zip(block, holm([r["mw_p"] for r in block])):
            row["mw_p_holm"] = ph
        pairwise += block
    return rows, tests, pairwise


def plot_pair(m, classes, fa, fb, path):
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for c in classes:
        d = m.filter(pl.col("polarity") == c)
        ax.scatter(d["len_a"], d["len_b"], s=30, color=CLASS_COLOR[c], alpha=0.8, edgecolor="white",
                   linewidth=0.8, label=f"{c} (n={d.height})", zorder=3)  # fmt: skip
    lo, hi = (
        m.select(pl.min_horizontal("len_a", "len_b").min()).item(),
        m.select(pl.max_horizontal("len_a", "len_b").max()).item(),
    )
    ax.plot([lo, hi], [lo, hi], color="#999", lw=1, ls="--", label="same length")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(f"median IGR length in {fa} (bp)")
    ax.set_ylabel(f"median IGR length in {fb} (bp)")
    ax.grid(color="#eee")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(f"Same IGR in {fa} and {fb}", fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fmt(df: pl.DataFrame) -> str:
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, float_precision=4,
                   tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):  # fmt: skip
        return str(df)


# %%
if IR_BOUNDARY_RULE not in ("single_copy", "any"):
    raise ValueError(
        f"IR_BOUNDARY_RULE must be 'single_copy' or 'any', not {IR_BOUNDARY_RULE!r}"
    )
extra = {min(x, reverse_gene_pair(x)) for x in EXTRA_EXCLUDE}  # either orientation
run_name = RUN_NAME
if EXCLUDE_IR_BOUNDARY:
    run_name += "_no_ir_boundary" + ("_any" if IR_BOUNDARY_RULE == "any" else "")
log(
    f"IR-boundary IGRs: {'EXCLUDED (rule: ' + IR_BOUNDARY_RULE + ')' if EXCLUDE_IR_BOUNDARY else 'kept'}"
    f" | extra exclusions: {sorted(extra) or 'none'} | output: cross_family/{run_name}/"
)

for g, subs in ALL.items():
    end_run_log()  # log() stops writing to the previous group's run.log
    tables = {s: t for s, info in subs.items() if (t := family_table(info)) is not None}
    log(f"{g}: families with gene pairs: {list(tables)}")
    if len(tables) < 2:
        log(
            f"  {g}: needs >= 2 families with gene_pairs_filtered.tsv (list them under groups: in config.yaml); skipping"
        )
        continue
    # flag each family's IR-boundary IGRs (used only when EXCLUDE_IR_BOUNDARY is True)
    tables = {
        f: t.with_columns(at_ir_boundary(t).alias("ir_boundary"))
        for f, t in tables.items()
    }
    out_dir = ROOT / g / "cross_family" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    start_run_log(out_dir, out_dir / "run.json")  # log() also -> out_dir/run.log

    class_rows, test_rows, pair_rows, matched, flipped, excluded = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for fa, fb in combinations(tables, 2):
        a, b = tables[fa], tables[fb]
        m = a.join(b.select("igr", pl.col("polarity").alias("polarity_b"), pl.col("median_len").alias("len_b"),
                            pl.col("n_genomes").alias("n_genomes_b"), pl.col("ir_boundary").alias("ir_boundary_b")),
                   on="igr")  # fmt: skip
        m = m.rename({"median_len": "len_a", "n_genomes": "n_genomes_a", "ir_boundary": "ir_boundary_a"}).with_columns(
            pl.lit(fa).alias("family_a"), pl.lit(fb).alias("family_b"),
            (pl.col("len_b") / pl.col("len_a")).log(2).alias("signed_log2_change"))  # fmt: skip
        matched.append(m)
        # the same two genes next to each other, but in another orientation: inversions between families
        genes = lambda t: t.with_columns(
            pl.concat_list(
                pl.min_horizontal("gene_a", "gene_b"),
                pl.max_horizontal("gene_a", "gene_b"),
            )
            .list.join("+")
            .alias("genes")
        )  # noqa: E731
        fl = (
            genes(a)
            .join(genes(b), on="genes", suffix="_b")
            .filter(pl.col("igr") != pl.col("igr_b"))
        )
        flipped.append(fl.select(pl.lit(fa).alias("family_a"), pl.lit(fb).alias("family_b"), "genes",
                                 pl.col("igr").alias("igr_a"), "igr_b", pl.col("polarity").alias("polarity_a"),
                                 "polarity_b", pl.col("median_len").alias("len_a"), pl.col("median_len_b").alias("len_b")))  # fmt: skip

        # --- exclusions: IR boundary (in either family) and EXTRA_EXCLUDE
        reason = (
            pl.when(pl.col("igr").is_in(list(extra))).then(pl.lit("EXTRA_EXCLUDE"))
            .when(pl.lit(EXCLUDE_IR_BOUNDARY) & pl.col("ir_boundary_a")).then(pl.lit(f"IR boundary in {fa}"))
            .when(pl.lit(EXCLUDE_IR_BOUNDARY) & pl.col("ir_boundary_b")).then(pl.lit(f"IR boundary in {fb}"))
        )  # fmt: skip
        m = m.with_columns(reason.alias("excluded_because"))
        dropped = m.filter(pl.col("excluded_because").is_not_null())
        excluded.append(dropped.select("family_a", "family_b", "igr", "polarity", "len_a", "len_b",
                                       "signed_log2_change", "excluded_because"))  # fmt: skip
        m = m.filter(pl.col("excluded_because").is_null())

        counts = dict(
            zip(*m["polarity"].value_counts().to_dict(as_series=False).values())
        )
        classes = [c for c in CLASSES if counts.get(c, 0) >= MIN_CLASS_N]
        log(
            f"  {fa} vs {fb}: {m.height + dropped.height} IGRs in both | {dropped.height} excluded | {m.height} used {counts}"
        )
        if dropped.height:
            log(f"    excluded: {dropped['igr'].to_list()}")
        if "tandem" not in classes or len(classes) < 2:
            log(
                f"    too few IGRs per class (need tandem + one other with >= {MIN_CLASS_N}); skipping tests"
            )
            continue
        m = m.filter(pl.col("polarity").is_in(classes))
        rows, tests, pairs = compare(m, classes)
        class_rows += [{"family_a": fa, "family_b": fb, **r} for r in rows]
        test_rows.append({"family_a": fa, "family_b": fb, **tests})
        pair_rows += [{"family_a": fa, "family_b": fb, **r} for r in pairs]
        plot_pair(m, classes, fa, fb, out_dir / f"fig_length_{fa}_vs_{fb}.png")

    by_class, tests, pairwise = (
        pl.DataFrame(class_rows),
        pl.DataFrame(test_rows),
        pl.DataFrame(pair_rows),
    )
    matched = pl.concat(matched, how="diagonal")
    flipped = pl.concat(flipped, how="diagonal")
    excluded = pl.concat(excluded, how="diagonal")
    outputs = ((by_class, "length_by_class"), (tests, "length_tests"), (pairwise, "length_pairwise"),
               (matched, "matched_igrs"), (flipped, "orientation_changes"), (excluded, "excluded_igrs"))  # fmt: skip
    for t, f in outputs:
        t.write_csv(out_dir / f"{f}.tsv", separator="\t")

    show = ["family_a", "family_b", "class", "n", "pearson_r", "slope", "median_abs_log2_change", "abs_ci_low",
            "abs_ci_high", "median_signed_log2_change", "signed_ci_low", "signed_ci_high", "frac_shorter_in_b"]  # fmt: skip
    exclusion_note = (
        f"IR-boundary IGRs EXCLUDED (rule: {IR_BOUNDARY_RULE}; genes: {', '.join(IR_BOUNDARY_GENES)})"
        if EXCLUDE_IR_BOUNDARY
        else "IR-boundary IGRs kept (EXCLUDE_IR_BOUNDARY = False)"
    ) + (f"; also excluded by name: {', '.join(sorted(extra))}" if extra else "")
    report = [
        f"# Cross-family IGR length: {g} ({run_name})",
        f"\n{datetime.now():%Y-%m-%d %H:%M}. Families: {', '.join(tables)}. Same IGR = same flanking genes and orientation.",
        f"\n**{exclusion_note}.** {excluded.height} IGR comparisons left out (excluded_igrs.tsv).",
        "\n## By class\n\nslope / r: log10 median length in family B against family A (1 = lengths scale together). "
        "abs change: |log2(length B / length A)|, the distance from the same-length line (0.14 = about 10%, 1 = twofold). "
        "signed change: log2(length B / length A), < 0 = shorter in family B. ci = 95% bootstrap interval of the median.\n\n"
        f"```\n{fmt(by_class.select(show)) if by_class.height else 'no comparisons'}\n```",
        "\n## Tests across classes\n\nslope_interaction_wald_p: do the classes differ in slope? r_*_vs_tandem_p: Fisher z "
        "test of the correlation against tandem. *_change_kruskal_p: do the classes differ in absolute / signed change?\n\n"
        f"```\n{fmt(tests) if tests.height else 'no comparisons'}\n```",
        "\n## Pairwise: every two classes\n\nMann-Whitney on the absolute and on the signed change; rank_biserial > 0 = "
        f"class_1 higher; Holm within each measure.\n\n```\n{fmt(pairwise) if pairwise.height else 'no comparisons'}\n```",
        f"\n## Orientation changes\n\n{flipped.height} gene neighbourhoods have a different orientation in two families "
        "(listed in orientation_changes.tsv): the same flanking genes, a different polarity class.",
    ]  # fmt: skip
    (out_dir / "results.md").write_text("\n".join(report) + "\n")
    update_run_json(
        out_dir / "run.json",
        run_name=run_name,
        group=g,
        status="complete",
        date=f"{datetime.now():%Y-%m-%d %H:%M:%S}",
        families=list(tables),
        min_class_n=MIN_CLASS_N,
        exclude_ir_boundary=EXCLUDE_IR_BOUNDARY,
        ir_boundary_rule=IR_BOUNDARY_RULE if EXCLUDE_IR_BOUNDARY else None,
        ir_boundary_genes=IR_BOUNDARY_GENES if EXCLUDE_IR_BOUNDARY else None,
        extra_exclude=sorted(extra),
        n_excluded=excluded.height,
        n_boot=N_BOOT,
        seed=SEED,
        files=sorted(f.name for f in out_dir.iterdir()),
    )
    log(f"  -> {out_dir.relative_to(ROOT)}/")
    if by_class.height:
        print(fmt(by_class.select("family_a", "family_b", "class", "n", "median_abs_log2_change", "abs_ci_low",
                                  "abs_ci_high", "median_signed_log2_change")))  # fmt: skip
        print(
            fmt(
                pairwise.select(
                    "family_a",
                    "family_b",
                    "measure",
                    "class_1",
                    "class_2",
                    "mw_p",
                    "mw_p_holm",
                )
            )
        )
