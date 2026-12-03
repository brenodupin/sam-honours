# %%
import json
import sys
from datetime import datetime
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
    POLARITY,
    add_polarity,
    end_run_log,
    excluded_pairs,
    get_all,
    log,
    params,
    reverse_gene_pair,
    start_run_log,
    update_run_json,
)

# %%
# run control; as a script: --groups plants_plt/poaceae (see --help)
P = params(groups="all")
ALL = get_all(P.groups)

# Does gene-pair polarity (tandem ++/--, convergent +-, divergent -+) go with how fast IGRs evolve,
# and with how conserved their length is? Reads 04_aln_analysis metrics and, when it exists, the
# 05_igr_rates table (tree-based substitution rate and length rate). Writes to
# alignments/<prank run>/polarity/ and records a `polarity` section in that run's run.json.
RUN_KEY = "prank"  # alignment run to analyse (as in 04)

# metrics: name -> (label, transform used by the models and the spread tests)
#   logit: a proportion of columns (empirical logit, so zeros are fine)
#   log:   a positive rate that is not a proportion
#   log+c: log(x + c), for measures that can be exactly 0 (c in OFFSET)
RATE_METRICS = {
    "p_distance": ("p-distance (1 - mean pid, unique haplotypes)", "logit"),
    "var_rate": ("variable sites / core column", "logit"),
    "indel_rate": ("indel events / core column", "log"),
    "rate_vs_cds": (
        "IGR rate / CDS rate (05, tree-based)",
        "log",
    ),  # only if 05 has run
}
LENGTH_METRICS = {
    "len_iqr_rel": ("length spread: IQR / median (02)", "log+c"),
    "length_rate": (
        "length rate: BM rate of ln(length) on the tree (05)",
        "log+c",
    ),  # only if 05 has run
}
METRICS = RATE_METRICS | LENGTH_METRICS
OFFSET = {
    "len_iqr_rel": 0.01,
    "length_rate": 0.01,
}  # c in log(x + c); many IGRs have identical lengths
LOG_Y = {
    "rate_vs_cds"
}  # metrics plotted on a log axis (those in OFFSET get a symlog axis)

COVARIATES = [
    "reverse_listed",
    "log_len",
    "genome_frac",
]  # any that do not vary are dropped
SENSITIVITY_MIN_GENOME_FRAC = (
    0.9  # models refitted on gene pairs present in >= 90% of genomes
)
MIN_CLASS_N = 5  # a polarity class with fewer IGRs is left out of the tests
TAIL_Q = 0.75  # fast tail: IGRs above this quantile of a metric (top 25%)

CLASSES = ["tandem", "convergent", "divergent"]
CLASS_COLOR = {"tandem": "#2a78d6", "convergent": "#eb6834", "divergent": "#1baf7a"}
REGION_STYLE = {
    False: ("single copy", "#2a78d6", "o"),
    True: ("listed both ways (IR)", "#eb6834", "^"),
}

matplotlib.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555",
})  # fmt: skip


# %%
def load_table(info: dict) -> tuple[pl.DataFrame, dict]:
    """04 metrics (+ 05 rates if complete) -> one row per IGR with polarity and all metrics."""
    p, runs = info["paths"], info["runs"]
    aln_dir = p["alignments"] / runs[RUN_KEY]
    metrics = pl.read_csv(
        aln_dir / "metrics_by_pair.tsv", separator="\t", infer_schema_length=None
    )
    sources = {
        "metrics": str((aln_dir / "metrics_by_pair.tsv").relative_to(p["dir"])),
        "rates": None,
    }

    rates_run = runs.get("igr_rates")
    rates_dir = aln_dir / "rates" / rates_run if rates_run else None
    if rates_dir is not None and (rates_dir / "run.json").exists():
        r_info = json.loads((rates_dir / "run.json").read_text())
        if str(r_info.get("status", "")).startswith("complete"):
            rates = pl.read_csv(
                rates_dir / "rates_by_pair.tsv",
                separator="\t",
                infer_schema_length=None,
            )
            cols = [
                pl.when(pl.col("reliable"))
                .then(pl.col("rate_vs_cds"))
                .alias("rate_vs_cds")
            ]
            if (
                "length_rate" in rates.columns
            ):  # 05 versions before the length fit have no length_rate
                cols.append(pl.col("length_rate"))
            metrics = metrics.join(
                rates.select("gene_pair", *cols), on="gene_pair", how="left"
            )
            sources["rates"] = str(
                (rates_dir / "rates_by_pair.tsv").relative_to(p["dir"])
            )
        else:
            log(
                f"  05 rates run {rates_run} is {r_info.get('status')!r}; using 04 metrics only"
            )

    # --- exclude_pairs from <subgroup>.yaml, in either orientation (A_B_xy or its reverse)
    exclude = excluded_pairs(info)

    def listed(gp: str) -> bool:
        if gp in exclude:
            return True
        return gp.rsplit("_", 1)[-1] in POLARITY and reverse_gene_pair(gp) in exclude

    dropped = [gp for gp in metrics["gene_pair"].cast(pl.String) if listed(gp)]
    if dropped:
        log(f"  excluded (exclude_pairs in {info['paths']['yaml'].name}): {dropped}")
        metrics = metrics.filter(~pl.col("gene_pair").cast(pl.String).is_in(dropped))
    unknown = sorted(
        exclude
        - set(dropped)
        - {reverse_gene_pair(gp) for gp in dropped if gp.rsplit("_", 1)[-1] in POLARITY}
    )
    if unknown:
        log(
            f"  note: exclude_pairs has gene pairs not in this run's metrics: {unknown}"
        )
    sources["excluded"] = dropped

    # same gene on both sides (e.g. CLPP_CLPP_--) is usually an intron between annotated gene
    # pieces, not an IGR: flagged here, so it can be added to exclude_pairs
    def same_gene(gp: str) -> bool:
        genes = gp.rsplit("_", 1)[0].split("_", 1)
        return len(genes) == 2 and genes[0] == genes[1]

    same = [gp for gp in metrics["gene_pair"].cast(pl.String) if same_gene(gp)]
    if same:
        log(
            f"  WARNING: same gene on both sides (probably an intron, not an IGR), not excluded: {same}"
        )

    df = add_polarity(metrics).with_columns(
        (1 - pl.col("mean_pid_uniq")).alias("p_distance"),
        (pl.col("var_sites") / pl.col("core_len")).alias("var_rate"),
        (pl.col("indel_events") / pl.col("core_len")).alias("indel_rate"),
        ((pl.col("q3_len") - pl.col("q1_len")) / pl.col("median_len")).alias(
            "len_iqr_rel"
        ),
        pl.col("median_len").log10().alias("log_len"),
    )
    return df, sources


def transform(df: pl.DataFrame, m: str) -> np.ndarray:
    kind = METRICS[m][1]
    x = df[m].to_numpy().astype(float)
    if kind == "logit":
        n = df["core_len"].to_numpy().astype(float)
        k = x * n
        return np.log((k + 0.5) / (n - k + 0.5))
    if m == "indel_rate":
        n = df["core_len"].to_numpy().astype(float)
        return np.log((x * n + 0.5) / n)
    if kind == "log+c":
        return np.log(x + OFFSET[m])
    return np.log(x)


def usable(df: pl.DataFrame, m: str) -> pl.DataFrame:
    """Rows where metric m can be transformed."""
    d = df.filter(pl.col(m).is_not_null() & pl.col(m).is_finite())
    return (
        d.filter(pl.col(m) > 0) if METRICS[m][1] == "log" and m != "indel_rate" else d
    )


# %%
def ols_hc3(y: np.ndarray, X: np.ndarray, names: list[str]):
    """Least squares with HC3 (heteroskedasticity-robust) standard errors."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    V = XtX_inv @ (X.T * (e**2 / (1 - h) ** 2)) @ X @ XtX_inv
    se = np.sqrt(np.diag(V))
    pval = 2 * stats.t.sf(np.abs(beta / se), n - k)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    tab = pl.DataFrame({"term": names, "coef": beta, "se": se, "p": pval})
    return tab, float(r2), beta, V, e


def wald(beta: np.ndarray, V: np.ndarray, idx: list[int]) -> float:
    """Joint Wald test (chi-square) that the coefficients at idx are all zero."""
    b, S = beta[idx], V[np.ix_(idx, idx)]
    return float(stats.chi2.sf(b @ np.linalg.pinv(S) @ b, len(idx)))


def fit_one(df: pl.DataFrame, m: str, covs: list[str], interaction: bool):
    """transform(metric) ~ polarity (vs tandem) + covariates [+ polarity x log_len].
    log_len is centred, so with the interaction the polarity terms are the class effects at the
    mean length, and the interaction terms say how that effect changes per 10-fold longer IGR.
    """
    d = usable(df, m)
    y = transform(d, m)
    log_len_c = d["log_len"].to_numpy() - d["log_len"].mean()
    conv = (d["polarity"] == "convergent").to_numpy().astype(float)
    div = (d["polarity"] == "divergent").to_numpy().astype(float)
    cols, names = [np.ones(d.height), conv, div], [
        "intercept",
        "polarity: convergent",
        "polarity: divergent",
    ]
    for c in covs:
        cols.append(log_len_c if c == "log_len" else d[c].cast(pl.Float64).to_numpy())
        names.append(c)
    if interaction:
        cols += [conv * log_len_c, div * log_len_c]
        names += ["convergent x log_len", "divergent x log_len"]
    tab, r2, beta, V, resid = ols_hc3(y, np.column_stack(cols), names)
    # convergent vs divergent from the same model
    diff, se = beta[1] - beta[2], np.sqrt(V[1, 1] + V[2, 2] - 2 * V[1, 2])
    extra = [{"term": "convergent - divergent", "coef": diff, "se": se,
              "p": 2 * stats.t.sf(abs(diff / se), d.height - len(beta))}]  # fmt: skip
    if interaction:
        extra.append({"term": "interaction (joint Wald, 2 df)", "coef": None, "se": None,
                      "p": wald(beta, V, [len(beta) - 2, len(beta) - 1])})  # fmt: skip
    tab = pl.concat([tab, pl.DataFrame(extra, schema=tab.schema)])
    return tab, r2, d.height, d.with_columns(pl.Series("resid", resid))


def fit_models(df: pl.DataFrame, metrics: list[str], label: str):
    """Additive and interaction model for every metric. Returns (table, residuals of the
    additive models as {metric: DataFrame with polarity and resid})."""
    covs = [c for c in COVARIATES if df[c].cast(pl.Float64).n_unique() > 1]
    rows, resids = [], {}
    for m in metrics:
        for model, inter in (("additive", False), ("interaction", True)):
            tab, r2, n, d = fit_one(df, m, covs, inter)
            rows.append(tab.with_columns(
                pl.lit(label).alias("subset"), pl.lit(model).alias("model"), pl.lit(m).alias("metric"),
                pl.lit(METRICS[m][1]).alias("scale"), pl.lit(n).alias("n"), pl.lit(round(r2, 3)).alias("r2"),
            ))  # fmt: skip
            if not inter:
                resids[m] = d.select("polarity", "resid")
    out = pl.concat(rows).select(
        "subset", "model", "metric", "scale", "n", "r2", "term", "coef", "se", "p"
    )
    return out, resids


# %%
def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """> 0: values in x tend to be larger than in y (Mann-Whitney U rescaled to -1..1)."""
    return 2 * stats.mannwhitneyu(x, y).statistic / (len(x) * len(y)) - 1


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out.tolist()


def rank_tests(
    df: pl.DataFrame, metrics: list[str], classes: list[str]
) -> pl.DataFrame:
    """Same vs opposite (Mann-Whitney), three classes (Kruskal-Wallis), convergent vs divergent."""
    rows = []
    for m in metrics:
        d = df.filter(pl.col(m).is_not_null())
        get = lambda col, v: d.filter(pl.col(col) == v)[m].to_numpy()  # noqa: E731
        opp, same = get("polarity2", "opposite"), get("polarity2", "same")
        groups = [get("polarity", c) for c in classes]
        kw = stats.kruskal(*groups)
        row = {
            "metric": m,
            "n": d.height,
            "mw_opposite_vs_same_p": stats.mannwhitneyu(opp, same).pvalue,
            "rb_opposite_vs_same": rank_biserial(opp, same),
            "kw_H": kw.statistic,
            "kw_p": kw.pvalue,
            "kw_eps2": (kw.statistic - len(groups) + 1) / (d.height - len(groups)),
        }
        if {"convergent", "divergent"} <= set(classes):
            c, v = get("polarity", "convergent"), get("polarity", "divergent")
            row |= {
                "mw_conv_vs_div_p": stats.mannwhitneyu(c, v).pvalue,
                "rb_conv_vs_div": rank_biserial(c, v),
            }
        rows.append(row)
    out = pl.DataFrame(rows)
    return out.with_columns(
        pl.Series(
            "mw_opposite_vs_same_p_holm", holm(out["mw_opposite_vs_same_p"].to_list())
        ),
        pl.Series("kw_p_holm", holm(out["kw_p"].to_list())),
    )


def spread_tests(
    df: pl.DataFrame, resids: dict, metrics: list[str], classes: list[str]
) -> pl.DataFrame:
    """Do the classes differ in how variable they are? Brown-Forsythe (Levene on deviations from
    the median) and Fligner-Killeen, on the transformed metric and on the additive-model residuals
    (so differences in IR, length or sampling between classes do not count as spread).
    """
    rows = []
    for m in metrics:
        d = usable(df, m)
        values = {"transformed": (d["polarity"], transform(d, m)),
                  "residuals": (resids[m]["polarity"], resids[m]["resid"].to_numpy())}  # fmt: skip
        for on, (pol, x) in values.items():
            groups = [x[(pol == c).to_numpy()] for c in classes]
            row = {"metric": m, "on": on}
            for c, gx in zip(classes, groups):
                row[f"iqr_{c}"] = float(np.subtract(*np.percentile(gx, [75, 25])))
            row["brown_forsythe_p"] = stats.levene(*groups, center="median").pvalue
            row["fligner_p"] = stats.fligner(*groups).pvalue
            rows.append(row)
    return pl.DataFrame(rows)


def tail_tests(
    df: pl.DataFrame, metrics: list[str], classes: list[str]
) -> pl.DataFrame:
    """Which classes make up the fast tail (top 25% of a metric)? Chi-square on the classes x
    (tail, rest) table, and for each class a Fisher exact test of that class vs all others.
    odds_ratio < 1: the class is under-represented in the tail."""
    rows = []
    for m in metrics:
        d = df.filter(pl.col(m).is_not_null())
        cut = d[m].quantile(TAIL_Q)
        d = d.with_columns((pl.col(m) > cut).alias("in_tail"))
        table = np.array([[d.filter((pl.col("polarity") == c) & pl.col("in_tail")).height,
                           d.filter((pl.col("polarity") == c) & ~pl.col("in_tail")).height] for c in classes])  # fmt: skip
        chi = stats.chi2_contingency(table)
        for i, c in enumerate(classes):
            rest = table.sum(axis=0) - table[i]
            fisher = stats.fisher_exact([table[i], rest])
            rows.append({
                "metric": m, "tail_cutoff": cut, "class": c, "in_tail": int(table[i, 0]),
                "n": int(table[i].sum()), "frac_in_tail": table[i, 0] / table[i].sum(),
                "fisher_odds_ratio": fisher.statistic, "fisher_p": fisher.pvalue,
                "chi2_p_all_classes": chi.pvalue,
            })  # fmt: skip
    return pl.DataFrame(rows)


# %%
def set_yscale(ax, m, ymax):
    """Log axis for skewed metrics; symlog (linear near 0) for those that can be exactly 0."""
    if m in OFFSET:
        ax.set_yscale("symlog", linthresh=OFFSET[m])
        ax.set_ylim(0, ymax * 2)
    elif m in LOG_Y:
        ax.set_yscale("log")


def plot_by_class(df, metrics, classes, title, path):
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(4.4 * len(metrics), 4.6), squeeze=False
    )
    for ax, m in zip(axes[0], metrics):
        data = [
            df.filter(pl.col("polarity") == c)[m].drop_nulls().to_numpy()
            for c in classes
        ]
        ax.boxplot(data, widths=0.5, showfliers=False, medianprops=dict(color="#333", lw=2),
                   boxprops=dict(color="#999"), whiskerprops=dict(color="#999"), capprops=dict(color="#999"))  # fmt: skip
        for i, c in enumerate(classes, 1):
            for flag, (_, color, marker) in REGION_STYLE.items():
                y = (
                    df.filter(
                        (pl.col("polarity") == c) & (pl.col("reverse_listed") == flag)
                    )[m]
                    .drop_nulls()
                    .to_numpy()
                )
                ax.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=34, marker=marker, color=color,
                           alpha=0.75, edgecolor="white", linewidth=0.8, zorder=3)  # fmt: skip
        ax.set_xticks(
            range(1, len(classes) + 1),
            [f"{c}\n(n={len(x)})" for c, x in zip(classes, data)],
        )
        ax.set_title(METRICS[m][0], fontsize=10, color="#333")
        set_yscale(ax, m, df[m].max())
        ax.grid(axis="y", color="#eee")
    if df["reverse_listed"].any():
        handles = [plt.Line2D([], [], marker=mk, ls="", color=col, markersize=7, label=lab)
                   for lab, col, mk in REGION_STYLE.values()]  # fmt: skip
        fig.legend(handles=handles, loc="upper right", frameon=False)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_vs_length(df, metrics, classes, title, path):
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(4.4 * len(metrics), 4.4), squeeze=False
    )
    for ax, m in zip(axes[0], metrics):
        for c in classes:
            d = usable(df.filter(pl.col("polarity") == c), m)
            x, y = d["median_len"].to_numpy(), d[m].to_numpy()
            ax.scatter(
                x,
                y,
                s=30,
                color=CLASS_COLOR[c],
                alpha=0.8,
                edgecolor="white",
                linewidth=0.8,
                label=c,
                zorder=3,
            )
            if len(x) >= 3:  # straight-line fit per class, on the model's scale
                b = np.polyfit(np.log10(x), transform(d, m), 1)
                xs = np.linspace(np.log10(x.min()), np.log10(x.max()), 50)
                ys = np.polyval(b, xs)
                kind = METRICS[m][1]
                back = (1 / (1 + np.exp(-ys)) if kind == "logit" else np.exp(ys) - OFFSET.get(m, 0)
                        if kind == "log+c" else np.exp(ys))  # fmt: skip
                ax.plot(10**xs, back, color=CLASS_COLOR[c], lw=2)
        ax.set_xscale("log")
        set_yscale(ax, m, df[m].max())
        ax.set_xlabel("median IGR length (bp, log scale)")
        ax.set_title(METRICS[m][0], fontsize=10, color="#333")
        ax.grid(color="#eee")
    axes[0][0].legend(frameon=False)
    fig.suptitle(title, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fmt(df: pl.DataFrame) -> str:
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, float_precision=4,
                   tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):  # fmt: skip
        return str(df)


# %%
for g, subs in ALL.items():
    for subg, info in subs.items():
        end_run_log()  # log() stops writing to the previous subgroup's run.log
        p = info["paths"]
        aln_run = info["runs"][RUN_KEY]
        aln_dir = p["alignments"] / aln_run
        run_json = aln_dir / "run.json"
        out_dir = aln_dir / "polarity"
        log(f"{g}/{subg} | alignment run: {aln_run} ({RUN_KEY})")

        if not (aln_dir / "metrics_by_pair.tsv").exists():
            log("  no metrics_by_pair.tsv, run 04_aln_analysis first; skipping")
            continue
        # log() also -> polarity/run.log; 06 adds `polarity` to the alignment run's run.json
        start_run_log(out_dir, run_json, owns_status=False)
        df, sources = load_table(info)
        metrics = [
            m for m in METRICS if m in df.columns and df[m].drop_nulls().len() > 0
        ]
        rate_m = [m for m in metrics if m in RATE_METRICS]
        length_m = [m for m in metrics if m in LENGTH_METRICS]
        counts = df["polarity"].value_counts()
        n_by_class = dict(zip(counts["polarity"], counts["count"]))
        classes = [c for c in CLASSES if n_by_class.get(c, 0) >= MIN_CLASS_N]
        log(
            f"  {df.height} IGRs after merging reverse-listed pairs | {n_by_class} | metrics: {metrics}"
            f" | 05 rates: {'yes' if sources['rates'] else 'no (run 05_igr_rates)'}"
        )
        if len(classes) < 2:
            log(f"  fewer than 2 polarity classes with >= {MIN_CLASS_N} IGRs; skipping")
            continue
        df = df.filter(pl.col("polarity").is_in(classes))
        out_dir.mkdir(parents=True, exist_ok=True)

        # --- tidy table and polarity x region
        keep = ["gene_pair", "gene_a", "gene_b", "strands", "polarity", "polarity2", "reverse_listed",
                "reverse_of", "n_genomes", "genome_frac", "median_len", "core_len", *metrics]  # fmt: skip
        df.select(keep).write_csv(out_dir / "polarity_table.tsv", separator="\t")
        ct = df.pivot(
            on="reverse_listed",
            index="polarity",
            values="gene_pair",
            aggregate_function="len",
        ).fill_null(0)
        ct = ct.rename(
            {
                c: ("listed_both_ways" if c == "true" else "single_copy")
                for c in ct.columns
                if c in ("true", "false")
            }
        )
        ct.write_csv(out_dir / "polarity_by_region.tsv", separator="\t")
        region_note = "no reverse-listed (IR) pairs"
        if df["reverse_listed"].n_unique() > 1:
            chi = stats.chi2_contingency(ct.drop("polarity").to_numpy())
            region_note = f"chi-square polarity x region: X2 = {chi.statistic:.2f}, df = {chi.dof}, p = {chi.pvalue:.3g}"

        # --- plots: substitution/indel rates, and length conservation
        name = f"{g}/{subg}, {aln_run}"
        for group, ms in (("rates", rate_m), ("length", length_m)):
            if ms:
                plot_by_class(df, ms, classes, f"IGR {group} by gene-pair polarity ({name}, reverse-listed pairs merged)",
                              out_dir / f"fig_{group}_by_polarity.png")  # fmt: skip
                plot_vs_length(df, ms, classes, f"IGR {group} metrics vs IGR length, by polarity ({name}; lines: fit per class)",
                               out_dir / f"fig_{group}_vs_igr_length.png")  # fmt: skip

        # --- tests
        medians = df.group_by("polarity").agg(
            pl.len().alias("n"), *[pl.col(m).median() for m in metrics]
        )
        medians = medians.sort(
            pl.col("polarity").replace_strict({c: i for i, c in enumerate(CLASSES)})
        )
        tests = rank_tests(df, metrics, classes)
        models, resids = fit_models(df, metrics, "all")
        sub = df.filter(pl.col("genome_frac") >= SENSITIVITY_MIN_GENOME_FRAC)
        sub_counts = dict(
            zip(*sub["polarity"].value_counts().to_dict(as_series=False).values())
        )
        if all(sub_counts.get(c, 0) >= MIN_CLASS_N for c in classes):
            models = pl.concat(
                [
                    models,
                    fit_models(
                        sub, metrics, f"genome_frac >= {SENSITIVITY_MIN_GENOME_FRAC}"
                    )[0],
                ]
            )
        spread = spread_tests(df, resids, metrics, classes)
        tail = tail_tests(df, metrics, classes)
        for t, f in (
            (tests, "rank_tests"),
            (models, "models"),
            (spread, "spread_tests"),
            (tail, "tail_tests"),
        ):
            t.write_csv(out_dir / f"{f}.tsv", separator="\t")

        key_terms = [
            "polarity: convergent",
            "polarity: divergent",
            "convergent - divergent",
        ]
        polarity_terms = models.filter(
            (pl.col("model") == "additive") & pl.col("term").is_in(key_terms)
        )
        interaction_terms = models.filter(
            (pl.col("model") == "interaction")
            & pl.col("term").str.contains("x log_len|interaction")
        )
        covs = ", ".join(c for c in COVARIATES if df[c].cast(pl.Float64).n_unique() > 1)
        report = [
            f"# Polarity analysis: {name}",
            f"\n{datetime.now():%Y-%m-%d %H:%M}. Inputs: {sources['metrics']}" + (f", {sources['rates']}" if sources["rates"] else ""),
            f"\n{df.height} IGRs (reverse-listed pairs merged). Classes: tandem = ++/--, convergent = +-, divergent = -+.",
            f"\nExcluded (exclude_pairs): {', '.join(sources['excluded']) or 'none'}.",
            f"\n## Polarity x region\n\n```\n{fmt(ct)}\n```\n{region_note}",
            f"\n## Medians by class\n\n```\n{fmt(medians)}\n```",
            "\n## Rank tests\n\nrb = rank-biserial (> 0: first group higher); eps2 = Kruskal-Wallis effect size; "
            f"Holm across metrics.\n\n```\n{fmt(tests)}\n```",
            f"\n## Linear models: polarity terms (additive)\n\nReference class: tandem. Covariates: {covs}. "
            f"HC3 robust SEs. Full table in models.tsv.\n\n```\n{fmt(polarity_terms.drop('scale', 'model'))}\n```",
            "\n## Polarity x length interaction\n\nPer 10-fold longer IGR, how much the class effect (vs tandem) "
            "changes. Joint Wald: do the two interaction terms together matter?\n\n"
            f"```\n{fmt(interaction_terms.drop('scale', 'model'))}\n```",
            "\n## Spread: do classes differ in variability?\n\nIQR per class on the model scale; Brown-Forsythe "
            "and Fligner-Killeen p. 'residuals' = after removing the covariates' effects.\n\n"
            f"```\n{fmt(spread)}\n```",
            f"\n## Fast tail: top {round(100 * (1 - TAIL_Q))}% of each metric\n\nFisher: each class vs all "
            f"others (odds ratio < 1: under-represented in the tail).\n\n```\n{fmt(tail)}\n```",
        ]  # fmt: skip
        (out_dir / "results.md").write_text("\n".join(report) + "\n")

        update_run_json(
            run_json,
            polarity={
                "date": f"{datetime.now():%Y-%m-%d %H:%M:%S}",
                "inputs": {k: v for k, v in sources.items() if k != "excluded"},
                "excluded": sources["excluded"],
                "metrics": metrics,
                "covariates": COVARIATES,
                "classes": classes,
                "n_igrs": df.height,
                "n_by_class": n_by_class,
                "sensitivity_min_genome_frac": SENSITIVITY_MIN_GENOME_FRAC,
                "tail_quantile": TAIL_Q,
                "files": sorted(f.name for f in out_dir.iterdir()),
            },
        )
        log(f"  -> {out_dir.relative_to(p['dir'])}/ | {region_note}")
        print(
            fmt(
                tests.select(
                    "metric",
                    "kw_p",
                    "kw_p_holm",
                    *[c for c in tests.columns if "conv_vs_div" in c],
                )
            )
        )
        print(
            fmt(
                polarity_terms.filter(pl.col("subset") == "all").select(
                    "metric", "term", "coef", "p"
                )
            )
        )
