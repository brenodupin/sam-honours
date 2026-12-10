"""Shared helpers for the notebooks: subgroup info, logging, run.json checks.

    from project import get_info, get_all, tool, log, check_run_settings, update_run_json

    info = get_info("plants_plt", "solanaceae")      # one subgroup
    everything = get_all()                            # {group: {subgroup: info}} from config.yaml

    P = params(groups="all", overwrite=False, workers=32)  # defaults; flags override them
    ALL = get_all(P.groups)                                # when run as a script (--help)

    for g, subs in ALL.items():
        for subg, info in subs.items():
            end_run_log()                    # log() stops writing to the last subgroup's run.log
            ...                              # skip checks, check_run_settings(...)
            start_run_log(run_dir, run_json) # log() -> run_dir/run.log; launch recorded in run.json

Scripts and notebooks (one level below the repo root) put the root on the path first, from
the script's own location, so they run the same from the repo root or from their own folder:

    _here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    sys.path.insert(0, str(_here.parent))
"""

import json
import os
import platform
import signal
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())
SOURCE_PATH = (ROOT / CONFIG["source_path"]).resolve()


def tool(name: str) -> str:
    """Tool command from config.yaml, with '~' expanded."""
    return str(Path(CONFIG["tools"][name]).expanduser())


def get_info(group: str, subgroup: str) -> dict:
    """Everything about one subgroup: its paths, run names and <subgroup>.yaml settings.

    config: config.yaml `defaults:`, overridden by the subgroup's <subgroup>.yaml.
    runs: config.yaml `runs:`, overridden by the subgroup's own `runs:`.
    gene_synonyms: config.yaml `gene_synonyms:`, or the subgroup's own list, which replaces it
        whole (not merged). Old name -> current name, upper case, no organelle prefix.
    """
    gd = ROOT / group
    d = gd / subgroup
    yaml_file = d / f"{subgroup}.yaml"
    own = (yaml.safe_load(yaml_file.read_text()) or {}) if yaml_file.exists() else {}
    config = {
        **CONFIG.get("defaults", {}),
        **own,
    }  # subgroup values win over config.yaml defaults
    runs = {**CONFIG.get("runs", {}), **(own.get("runs") or {})}
    # gene_synonyms: the subgroup's list replaces config.yaml's whole (no merge); `{}` turns it off
    synonyms = own["gene_synonyms"] if "gene_synonyms" in own else CONFIG.get("gene_synonyms")
    return {
        "group": group,
        "subgroup": subgroup,
        "runs": runs,
        "config": config,  # config.yaml defaults + <subgroup>.yaml
        "gene_synonyms": {str(k).upper(): str(v).upper() for k, v in (synonyms or {}).items()},
        "paths": {
            # --- group level (shared by every subgroup of the group)
            "atlas_source": SOURCE_PATH / group,  # the atlas folder 01 copies from
            "group_dir": gd,
            "group_tsv": gd / f"{group}.tsv",
            "group_atlas": gd / f"{group}_summary_atlas.tsv",
            "group_gdict": gd / f"{group}.gdict",
            "group_tree": gd / "tree.nwk",
            "group_lineage": gd / f"{group}_lineage.tsv",
            # --- subgroup level
            "dir": d,
            "yaml": yaml_file,
            "tsv": d / f"{subgroup}.tsv",
            "atlas": d / f"{subgroup}_summary_atlas.tsv",
            "qc_excluded": d / "qc_excluded_ANs.tsv",
            # 01: verbatim copies from the atlas, re-creatable
            "source": d / "source",
            "genomes": d / "source" / "genomes",
            "gff3": d / "source" / "gff3",
            "igr_by_genome": d / "source" / "igr_by_genome",
            # 02
            "gene_pairs_dir": d / "gene_pairs",
            "igr_qc": d / "gene_pairs" / "igr_qc.tsv",  # every IGR, and why it was left out
            "gene_pairs": d / "gene_pairs" / "gene_pairs.tsv",
            "gene_pairs_filtered": d / "gene_pairs" / "gene_pairs_filtered.tsv",
            "gene_pairs_flipped": d / "gene_pairs" / "gene_pairs_flipped.tsv",
            "igr_by_pair": d / "gene_pairs" / "igr_by_pair",
            # guide_trees/
            "species_tree": d / "species_tree",
            "guide_trees": d / "guide_trees",
            # 03a/03b/04
            "alignments": d / "alignments",
        },
    }


def get_all(groups: str | list[str] | None = None) -> dict:
    """{group: {subgroup: get_info(...)}} for the subgroups named in `groups`:

        None or "all"                -> every subgroup listed under groups: in config.yaml
        ["plants_plt"]               -> every listed subgroup of that group
        ["plants_plt/poaceae", ...]  -> those subgroups (need not be listed in config.yaml)

    Names can be mixed, and a single string may hold several, separated by commas.
    """
    listed = CONFIG["groups"]
    if groups is None or groups == "all" or groups == ["all"]:
        groups = list(listed)
    if isinstance(groups, str):
        groups = [groups]
    names = [n.strip() for item in groups for n in str(item).split(",") if n.strip()]
    out: dict = {}
    for name in names:
        if "/" in name:
            g, s = name.split("/", 1)
            subs = [s]
        elif name in listed:
            g, subs = name, listed[name]
        else:
            raise KeyError(
                f"{name!r}: not a group in config.yaml ({sorted(listed)}); "
                "name a single subgroup as group/subgroup"
            )
        for s in subs:
            if not (ROOT / g / s).is_dir():  # a typo, or a subgroup not set up here yet
                log(f"note: {g}/{s} has no folder at {ROOT / g / s}")
            out.setdefault(g, {})[s] = get_info(g, s)
    return out


def params(**defaults):
    """Run-control settings for a notebook/script: the defaults given here, overridden by
    command-line flags when the .py is run as a script. In a notebook the defaults are used
    as written (edit them in the cell).

        P = params(groups="all", overwrite=False, workers=32)
        ALL = get_all(P.groups)

        python notebooks/05_igr_rates.py --groups plants_plt/poaceae --overwrite --workers 16
        python notebooks/05_igr_rates.py --help

    The flag type follows the default: True/False -> --name / --no-name; groups -> one or more
    names for get_all(); int, float, str -> a value. Only for settings that do not change the
    results (which subgroups, overwrite, workers); settings that do are constants recorded in
    run.json.
    """
    import argparse

    script = Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "script"
    parser = argparse.ArgumentParser(
        prog=script,
        description="Run-control settings (defaults as set in the script).",
        allow_abbrev=False,  # a typo like --worker is an error, not --workers
    )
    for name, default in defaults.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(
                flag,
                action=argparse.BooleanOptionalAction,
                default=default,
                help="(default: %(default)s)",
            )
        elif name == "groups":
            parser.add_argument(
                flag,
                nargs="+",
                default=default,
                metavar="NAME",
                help="'all', a group (plants_plt) or subgroups (plants_plt/poaceae)"
                " (default: %(default)s)",
            )
        else:
            parser.add_argument(
                flag, type=type(default), default=default, help="(default: %(default)s)"
            )
    # in a notebook, sys.argv holds the kernel's own arguments, not ours
    argv = [] if "ipykernel" in sys.modules else sys.argv[1:]
    args = parser.parse_args(argv)
    _RUN["settings"] = vars(args)
    _RUN["launch"] += 1  # the next start_run_log() writes a fresh header
    log("settings: " + ", ".join(f"{k}={v}" for k, v in vars(args).items()))
    return args


def excluded_pairs(info: dict, listed=None) -> set[str]:
    """Gene pairs to leave out, from `exclude_pairs` in <subgroup>.yaml.

    Every step after 02_gene_pairs (05, 06, 07, 03, 04) skips these. If `listed` (the gene
    pairs of the step) is given, names not in it are reported, to catch typos.
    """
    exclude = {str(gp) for gp in (info["config"].get("exclude_pairs") or [])}
    if listed is not None:
        unknown = exclude - {str(gp) for gp in listed}
        if unknown:
            log(
                f"  note: exclude_pairs has gene pairs not in this step: {sorted(unknown)}"
            )
    return exclude


# ------------------------------------------------------------------ gene-pair polarity
# A gene pair is named <gene_a>_<gene_b>_<strands>, e.g. RBCL_ACCD_++, with gene_a before gene_b
# in the genome. The strands give the orientation of the two flanking genes:
#   ++ / --  tandem      (-> ->)  one gene's 3' end and the next gene's 5' end
#   +-       convergent  (-> <-)  both 3' ends
#   -+       divergent   (<- ->)  both 5' ends
POLARITY = {"++": "tandem", "--": "tandem", "+-": "convergent", "-+": "divergent"}
POLARITY2 = {"tandem": "same", "convergent": "opposite", "divergent": "opposite"}


def split_gene_pair(gp: str) -> tuple[str, str, str]:
    """'TL1|2_TF_++' -> ('TL1|2', 'TF', '++'). Gene names may contain anything but '_'."""
    genes, strands = gp.rsplit("_", 1)
    gene_a, gene_b = genes.split("_", 1)
    if strands not in POLARITY:
        raise ValueError(f"{gp}: strands {strands!r} are not one of {sorted(POLARITY)}")
    return gene_a, gene_b, strands


def reverse_gene_pair(gp: str) -> str:
    """The same IGR named from the other strand: A_B_xy -> B_A_(not y)(not x).
    RBCL_ACCD_++ -> ACCD_RBCL_--, TN_TR_+- -> TR_TN_+-, YCF1_TN_-+ -> TN_YCF1_-+."""
    gene_a, gene_b, (x, y) = split_gene_pair(gp)
    flip = {"+": "-", "-": "+"}
    return f"{gene_b}_{gene_a}_{flip[y]}{flip[x]}"


def add_polarity(df, col: str = "gene_pair"):
    """Add gene_a, gene_b, strands, polarity, polarity2, reverse_listed and reverse_of to a
    polars DataFrame with one row per gene pair, and keep one row per IGR.

    A gene pair whose reverse (reverse_gene_pair) is also listed is one IGR seen twice: the two
    copies of an inverted repeat (IR), or the same IGR read from the other strand. Both names have
    the same polarity class, so the first one listed is kept, flagged reverse_listed, and
    reverse_of names the dropped one. Genomes without an IR (most mitochondria) simply have no
    such pairs.
    """
    import polars as pl

    # gene pairs with an unknown strand ('?') have no polarity class
    unknown = [str(gp) for gp in df[col] if str(gp).rsplit("_", 1)[-1] not in POLARITY]
    if unknown:
        log(
            f"  note: {len(unknown)} gene pairs with an unknown strand left out: {unknown}"
        )
        df = df.filter(~pl.col(col).cast(pl.String).is_in(unknown))
    names = [str(gp) for gp in df[col]]
    listed = set(names)
    parts = [split_gene_pair(gp) for gp in names]
    reverse = [reverse_gene_pair(gp) for gp in names]
    keep, reverse_of, seen = [], [], set()
    for gp, rev in zip(names, reverse):
        dup = rev in listed and rev != gp
        keep.append(not (dup and rev in seen))
        reverse_of.append(rev if dup else None)
        seen.add(gp)
    polarity = [POLARITY[s] for _, _, s in parts]
    return df.with_columns(
        pl.Series("gene_a", [a for a, _, _ in parts]),
        pl.Series("gene_b", [b for _, b, _ in parts]),
        pl.Series("strands", [s for _, _, s in parts]),
        pl.Series("polarity", polarity),
        pl.Series("polarity2", [POLARITY2[c] for c in polarity]),
        pl.Series("reverse_listed", [r is not None for r in reverse_of]),
        pl.Series("reverse_of", reverse_of, dtype=pl.String),
    ).filter(pl.Series(keep))


def rename_gene(name: str, synonyms: dict[str, str]) -> str:
    """Current name of one gene: rename_gene('LHBA', syn) -> 'PSBZ'. Also takes gdict labels
    with an organelle prefix (up to the first '-'), which is kept: 'PLT-LHBA' -> 'PLT-PSBZ'. Case-insensitive lookup;
    names not in `synonyms` come back unchanged."""
    prefix, sep, gene = name.partition("-") if "-" in name else ("", "", name)
    new = synonyms.get(gene.upper())
    return f"{prefix}{sep}{new}" if new else name


def apply_gene_synonyms(df, synonyms: dict[str, str], col: str = "gene_pair"):
    """Rename old gene names inside gene-pair names (old name -> current name, e.g.
    PSBG: NDHK); pass info["gene_synonyms"]. NDHJ_PSBG_-- becomes NDHJ_NDHK_--, so an IGR
    annotated under two names in different genomes is counted as one gene pair. The same list
    labels the CDS in guide_trees/01_cds_tree, so IGRs and genes use the same names.
    Returns (df with renamed gene pairs, number of rows renamed)."""
    import polars as pl

    if not synonyms:
        return df, 0

    def rename(gp: str) -> str:
        # no strand check here: the atlas also has unknown strands ('?', e.g. trans-spliced rps12)
        genes, strands = gp.rsplit("_", 1)
        gene_a, gene_b = genes.split("_", 1)
        return f"{synonyms.get(gene_a, gene_a)}_{synonyms.get(gene_b, gene_b)}_{strands}"

    old = df[col].cast(pl.String)
    new = pl.Series(col, [rename(gp) for gp in old])
    return df.with_columns(new), int((new != old).sum())


# ------------------------------------------------------------------ logs and run records
# log() prints, and while a run is active (start_run_log) also appends to <run folder>/run.log.
# Each launch writes a header there (date, step, host, settings, git commit) and records the
# same in run.json under launches.<step>. If a script dies with an error, the traceback goes to
# run.log and run.json gets status "failed" (or "interrupted" for Ctrl-C / kill).
_RUN = {
    "log": None,  # Path of the active run.log, or None
    "run_json": None,  # run.json of the active run, or None
    "owns_status": False,  # the active step owns run.json's status (False: 04, 06)
    "step": None,
    "settings": {},  # from params()
    "launch": 0,  # bumped by params(): a new launch writes a new header
    "headers": set(),  # (run.log, launch) pairs that already have their header
}
_LOG_LOCK = threading.Lock()
_GIT: dict | None = None


def log(msg: str) -> None:
    """Print a timestamped message (and append it to the active run.log)."""
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line)
    if _RUN["log"] is not None:
        with _LOG_LOCK, open(_RUN["log"], "a") as fh:
            fh.write(line + "\n")


def _step_name() -> tuple[str, str]:
    """(step name, 'script' or 'notebook'), e.g. ('05_igr_rates', 'script')."""
    if "ipykernel" in sys.modules:
        main = sys.modules.get("__main__")
        # VS Code and JupyterLab expose the notebook's path in different ways
        nb = getattr(main, "__vsc_ipynb_file__", None) or os.environ.get(
            "JPY_SESSION_NAME"
        )
        return (Path(nb).stem if nb else "notebook"), "notebook"
    return (Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else "python"), "script"


def git_info() -> dict:
    """Commit of the repo and whether tracked files had uncommitted changes (cached)."""
    global _GIT
    if _GIT is None:

        def git(*args: str) -> str:
            res = subprocess.run(
                ["git", "-C", str(ROOT), *args],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if res.returncode != 0:
                raise RuntimeError(res.stderr.strip())
            return res.stdout.rstrip()  # rstrip: status lines start with a space

        try:
            changed = [
                line[3:]
                for line in git(
                    "status", "--porcelain", "--untracked-files=no"
                ).splitlines()
            ]
            _GIT = {
                "commit": git("rev-parse", "--short", "HEAD"),
                "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(changed),
                "changed_files": changed,
            }
        except (OSError, RuntimeError, subprocess.SubprocessError):
            _GIT = {"commit": "unknown"}
    return _GIT


def start_run_log(
    run_dir: Path, run_json: Path | None = None, owns_status: bool = True
):
    """Send log() to <run_dir>/run.log from now on, and record this launch.

    Call it once a step has decided to run a subgroup (after its skip checks and
    check_run_settings), and call end_run_log() at the top of the loop over subgroups.
    run_json: the run.json to record the launch in (launches.<step>: date, host, settings, git).
    owns_status: the step owns that run.json's status, so a crash sets status "failed". False
    for steps that only add a section to another step's run.json (04, 06).
    """
    end_run_log()
    run_dir.mkdir(parents=True, exist_ok=True)
    step, mode = _step_name()
    _RUN.update(log=run_dir / "run.log", step=step)
    git = git_info()
    now = f"{datetime.now():%Y-%m-%d %H:%M:%S}"

    key = (_RUN["log"], _RUN["launch"])
    if key not in _RUN["headers"]:
        _RUN["headers"].add(key)
        if git.get("commit", "unknown") == "unknown":
            git_line = "unknown (not a git repository, or git not found)"
        else:
            git_line = f"{git['commit']} ({git['branch']})"
            if git["dirty"]:
                files = git["changed_files"]
                more = f" and {len(files) - 5} more" if len(files) > 5 else ""
                git_line += f", uncommitted changes: {', '.join(files[:5])}{more}"
        settings = ", ".join(f"{k}={v}" for k, v in _RUN["settings"].items())
        command = " ".join(sys.argv) if mode == "script" else "(notebook)"
        try:
            where = str(run_dir.resolve().relative_to(ROOT))
        except ValueError:
            where = str(run_dir)
        header = [
            "=" * 90,
            f"{now} | {step} ({mode}) | {where} | host {platform.node()}",
            f"settings: {settings or '(none)'}",
            f"git: {git_line}",
            f"command: {command}",
            "=" * 90,
        ]
        with _LOG_LOCK, open(_RUN["log"], "a") as fh:
            fh.write("\n".join(header) + "\n")

    if run_json is not None:
        info = json.loads(run_json.read_text()) if run_json.exists() else {}
        if owns_status:
            info.pop("error", None)  # from an earlier failed launch
        info.setdefault("launches", {})[step] = {
            "date": now,
            "mode": mode,
            "host": platform.node(),
            "settings": _RUN["settings"],
            "git": git,
        }
        run_json.write_text(json.dumps(info, indent=2))
    _RUN.update(run_json=run_json, owns_status=owns_status and run_json is not None)


def end_run_log() -> None:
    """Stop writing to the active run.log (log() only prints again)."""
    _RUN.update(log=None, run_json=None, owns_status=False)


def _record_failure(exc_type, exc, tb) -> None:
    """sys.excepthook: traceback into run.log, failed/interrupted into run.json."""
    try:
        interrupted = issubclass(exc_type, KeyboardInterrupt)
        error = f"{exc_type.__name__}: {exc}"
        now = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        if _RUN["log"] is not None:
            text = "".join(traceback.format_exception(exc_type, exc, tb))
            with _LOG_LOCK, open(_RUN["log"], "a") as fh:
                fh.write(
                    f"[{now}] {'INTERRUPTED' if interrupted else 'FAILED'}\n{text}"
                )
        run_json = _RUN["run_json"]
        if run_json is not None and run_json.exists():
            info = json.loads(run_json.read_text())
            launch = info.setdefault("launches", {}).setdefault(_RUN["step"], {})
            launch.update(error=error, failed_at=now)
            if _RUN["owns_status"]:
                info.update(
                    status="interrupted" if interrupted else "failed", error=error
                )
            run_json.write_text(json.dumps(info, indent=2))
    finally:
        sys.__excepthook__(exc_type, exc, tb)


# scripts only: in a notebook, Jupyter shows errors itself and this hook is not called
sys.excepthook = _record_failure


def _sigterm(signum, frame):
    raise KeyboardInterrupt(f"stopped by signal {signum} (kill)")


# `kill <pid>` (SIGTERM) on a nohup run is recorded like Ctrl-C, as "interrupted"
if (
    "ipykernel" not in sys.modules
    and threading.current_thread() is threading.main_thread()
):
    signal.signal(signal.SIGTERM, _sigterm)


def update_run_json(run_json: Path, **fields) -> dict:
    """Merge `fields` into run.json (created if missing) and return the full content."""
    info = json.loads(run_json.read_text()) if run_json.exists() else {}
    info.update(fields)
    run_json.parent.mkdir(parents=True, exist_ok=True)
    run_json.write_text(json.dumps(info, indent=2))
    return info


def iqtree_finished(prefix: Path | str) -> bool:
    """True if the IQ-TREE run with this --prefix finished: its .treefile is a complete tree
    and its .iqtree report has the final log-likelihood. IQ-TREE writes both at the very end,
    so a run killed in between leaves one without the other, and the gene pair is refitted.
    """
    treefile, report = Path(f"{prefix}.treefile"), Path(f"{prefix}.iqtree")
    try:
        return (
            treefile.read_text().strip().endswith(";")
            and "Log-likelihood of the tree:" in report.read_text()
        )
    except OSError:  # either file missing or unreadable
        return False


def check_run_settings(run_json: Path, settings: dict, overwrite: bool) -> None:
    """Stop if a run folder already exists with different settings (unless overwrite)."""
    if not run_json.exists():
        return
    old = json.loads(run_json.read_text())
    # keys the run never recorded are new settings for it (e.g. a later step), not changes
    changed = {k: (old[k], v) for k, v in settings.items() if k in old and old[k] != v}
    if changed and not overwrite:
        details = "; ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in changed.items())
        raise RuntimeError(
            f"{run_json.parent} already exists with different settings ({details}). "
            "Use a new run name, or set OVERWRITE = True."
        )
