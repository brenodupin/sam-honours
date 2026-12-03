"""Where every subgroup is in the pipeline, read from the run.json files (nothing is changed).

    python status.py                              # every subgroup in config.yaml
    python status.py --groups plants_plt/poaceae  # some (same names as the steps' --groups)
    python status.py --long                       # one line per step: run name, dates, errors
    python status.py --all                        # also run folders other than the configured ones

Each cell is the run each subgroup is configured to use (config.yaml `runs:`, overridden by
<subgroup>.yaml), as `<status> <MM-DD>`:

    ok    complete             err   complete_with_errors   part  first half done (01/02 cds, 02)
    FAIL  failed               int   interrupted            run   running (or died without a trace)
    -     not run              ?     run.json without a status this script knows
    *     no run.json: inferred from the output files (made before run records existed)
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import ROOT, get_all  # noqa: E402

CODES = {
    "complete": "ok",
    "complete_with_errors": "err",
    "failed": "FAIL",
    "interrupted": "int",
    "running": "run",
    "gff3_done": "part",  # guide_trees/01 done, 02 not yet
    "tables_done": "part",  # 02_gene_pairs: tables written, FASTAs not yet
}
DATE_KEYS = ["date_finished", "date", "date_fasta", "date_gff3", "date_started"]


# ----------------------------------------------------------------------------- steps
# Each step: (key, column label, table, function info -> where its record is).
# The function returns a dict with: run (run name), json (run.json path), and optionally
# section (04/06 write a section into the alignment run's run.json), step (the script name
# under launches), legacy (an output file whose existence means "done" if there is no run.json).


def _rel(info, *parts) -> Path:
    return info["paths"]["dir"].joinpath(*parts)


def _scale_run(info) -> dict:
    """guide_trees/07: the scale estimate the configured guide trees were built with
    (scale_source in their run.json), else a scale folder under the configured guide trees.
    """
    runs = info["runs"]
    guide_json = info["paths"]["guide_trees"] / runs["guide_trees"] / "run.json"
    if guide_json.exists():
        source = json.loads(guide_json.read_text()).get("scale_source") or ""
        if source:
            rel = source.split(" (")[
                0
            ]  # "guide_trees/v2_first_pass/scale/clustalo_v2 (weighted median)"
            return {
                "run": rel.removeprefix("guide_trees/"),
                "json": _rel(info, rel, "run.json"),
            }
    rel = Path(runs["guide_trees"]) / "scale" / runs["clustalo"]
    return {"run": str(rel), "json": info["paths"]["guide_trees"] / rel / "run.json"}


STEPS = [
    # --- guide_trees/
    ("cds", "cds", "guide", lambda i: {
        "run": i["runs"]["cds"],
        "json": i["paths"]["species_tree"] / "cds" / i["runs"]["cds"] / "run.json"}),
    ("mafft", "mafft", "guide", lambda i: {
        "run": i["runs"]["mafft"],
        "json": i["paths"]["species_tree"] / "mafft" / i["runs"]["mafft"] / "run.json"}),
    ("iqtree", "iqtree", "guide", lambda i: {
        "run": i["runs"]["iqtree"],
        "json": i["paths"]["species_tree"] / "iqtree" / i["runs"]["iqtree"] / "run.json"}),
    ("clustalo", "clustalo", "guide", lambda i: {
        "run": i["runs"]["clustalo"],
        "json": i["paths"]["alignments"] / i["runs"]["clustalo"] / "run.json"}),
    ("scale", "scale", "guide", _scale_run),
    ("guide", "guide", "guide", lambda i: {
        "run": i["runs"]["guide_trees"],
        "json": i["paths"]["guide_trees"] / i["runs"]["guide_trees"] / "run.json"}),
    # --- notebooks/
    ("01", "01 data", "main", lambda i: {
        "run": "source", "json": i["paths"]["source"] / "run.json", "legacy": i["paths"]["tsv"]}),
    ("02", "02 pairs", "main", lambda i: {
        "run": "gene_pairs", "json": i["paths"]["gene_pairs_dir"] / "run.json",
        "legacy": i["paths"]["gene_pairs_filtered"]}),
    ("03", "03 prank", "main", lambda i: {
        "run": i["runs"]["prank"],
        "json": i["paths"]["alignments"] / i["runs"]["prank"] / "run.json"}),
    ("04", "04 metrics", "main", lambda i: {
        "run": i["runs"]["prank"], "section": "metrics", "step": "04_aln_analysis",
        "json": i["paths"]["alignments"] / i["runs"]["prank"] / "run.json"}),
    ("05", "05 rates", "main", lambda i: {
        "run": f"{i['runs']['prank']}/rates/{i['runs'].get('igr_rates')}",
        "json": i["paths"]["alignments"] / i["runs"]["prank"] / "rates"
        / str(i["runs"].get("igr_rates")) / "run.json"}),
    ("06", "06 polarity", "main", lambda i: {
        "run": i["runs"]["prank"], "section": "polarity", "step": "06_polarity_analysis",
        "json": i["paths"]["alignments"] / i["runs"]["prank"] / "run.json"}),
]  # fmt: skip
TABLES = {"guide": "guide_trees/", "main": "notebooks/"}

# other run folders on disk, for --all: step key -> glob of run.json files under the subgroup
OTHER_RUNS = {
    "cds": "species_tree/cds/*/run.json",
    "mafft": "species_tree/mafft/*/run.json",
    "iqtree": "species_tree/iqtree/*/run.json",
    "guide": "guide_trees/*/run.json",
    "scale": "guide_trees/*/scale/*/run.json",
    "alignments": "alignments/*/run.json",  # clustalo and prank runs (03, with 04/06 sections)
    "05": "alignments/*/rates/*/run.json",
}


# ----------------------------------------------------------------------------- reading
def _date(d: dict) -> str | None:
    for k in DATE_KEYS:
        if d.get(k):
            return str(d[k])
    return None


def read_record(where: dict) -> dict:
    """{code, date, error, run, path, note} for one step of one subgroup."""
    out = {"run": where["run"], "path": where["json"], "code": "-", "date": None,
           "error": None, "note": None}  # fmt: skip
    path = where["json"]
    if not path.exists():
        legacy = where.get("legacy")
        if legacy is not None and legacy.exists():
            mtime = datetime.fromtimestamp(legacy.stat().st_mtime)
            out.update(code="ok*", date=f"{mtime:%Y-%m-%d %H:%M:%S}", path=legacy)
        return out
    try:
        d = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        out.update(code="?", note=f"unreadable run.json: {e}")
        return out

    section = where.get("section")
    if section:  # 04 / 06: a section in the alignment run's run.json
        sec = d.get(section)
        launch = (d.get("launches") or {}).get(where["step"]) or {}
        if launch.get("failed_at") and (
            not sec or launch["failed_at"] >= str(sec.get("date", ""))
        ):
            out.update(code="FAIL", date=launch["failed_at"], error=launch.get("error"))
            if "KeyboardInterrupt" in str(launch.get("error")):
                out["code"] = "int"
        elif sec:
            out.update(code="ok", date=sec.get("date"))
        elif launch:
            out.update(code="run", date=launch.get("date"))
        return out

    status = d.get("status")
    if (
        status is None
    ):  # guide_trees/05 and 07 write no status: the run.json is the result
        out["code"] = "ok"
    else:
        out["code"] = CODES.get(status, "?")
        if out["code"] == "?":
            out["note"] = f"status {status!r}"
    out["date"] = _date(d)
    if out["code"] in ("FAIL", "int"):
        out["error"] = d.get("error")
        failed = [
            v.get("failed_at")
            for v in (d.get("launches") or {}).values()
            if v.get("failed_at")
        ]
        out["date"] = max(failed) if failed else out["date"]
    if out["code"] == "err":
        errors = d.get("errors")
        n = len(errors) if isinstance(errors, (list, dict)) else None
        out["note"] = f"{n} gene pairs with errors" if n else "completed with errors"
    if out["code"] == "run":
        log = path.parent / "run.log"
        if log.exists():
            last = datetime.fromtimestamp(log.stat().st_mtime)
            out["note"] = (
                f"run.log last written {last:%Y-%m-%d %H:%M}; if that is long ago, the run died"
            )
        else:
            out["note"] = "no run.log; if it is not running, it died without a trace"
    return out


def cell(rec: dict) -> str:
    if rec["code"] == "-":
        return "-"
    d = rec["date"]
    return f"{rec['code']} {d[5:10]}" if d and len(d) >= 10 else rec["code"]


# ----------------------------------------------------------------------------- printing
def table(rows: list[list[str]], header: list[str]) -> str:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    fmt = lambda r: "  ".join(
        c.ljust(w) for c, w in zip(r, widths)
    ).rstrip()  # noqa: E731
    return "\n".join([fmt(header), fmt(["-" * w for w in widths]), *map(fmt, rows)])


def group_runs(group: str) -> list[tuple[str, dict]]:
    """07_cross_family_length: one run per <group>/cross_family/<run>/."""
    out = []
    for path in sorted((ROOT / group / "cross_family").glob("*/run.json")):
        rec = read_record({"run": path.parent.name, "json": path})
        d = json.loads(path.read_text())
        rec["families"] = d.get("families")
        out.append((path.parent.name, rec))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline status of every subgroup, from the run.json files.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default="all",
        metavar="NAME",
        help="'all', a group (plants_plt) or subgroups (plants_plt/poaceae)",
    )
    parser.add_argument(
        "--long", action="store_true", help="one line per step, with run names"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="also list run folders other than the configured ones",
    )
    args = parser.parse_args()  # fmt: skip

    ALL = get_all(args.groups)
    notes = []
    for g, subs in ALL.items():
        recs = {
            s: {k: read_record(f(info)) for k, _, _, f in STEPS}
            for s, info in subs.items()
        }

        print(f"\n=== {g}  ({len(subs)} subgroups)")
        if args.long:
            for s, steps in recs.items():
                print(f"\n{s}")
                rows = [[label, rec["run"], cell(rec), rec["error"] or rec["note"] or ""]
                        for (key, label, _, _), rec in zip(STEPS, steps.values())]  # fmt: skip
                print(table(rows, ["step", "run", "status", "note"]))
        else:
            for tkey, title in TABLES.items():
                cols = [(k, label) for k, label, t, _ in STEPS if t == tkey]
                rows = [[s] + [cell(recs[s][k]) for k, _ in cols] for s in subs]
                print(f"\n{title}")
                print(table(rows, ["subgroup"] + [label for _, label in cols]))
            for s, steps in recs.items():
                for (key, label, _, _), rec in zip(STEPS, steps.values()):
                    msg = rec["error"] or rec["note"]
                    if msg and rec["code"] != "ok*":
                        notes.append(f"{g}/{s} {label} ({rec['run']}): {msg}")

        cross = group_runs(g)
        print(f"\n07 cross-family ({g}/cross_family/):")
        if not cross:
            print("  -")
        for run, rec in cross:
            fams = ", ".join(rec.get("families") or [])
            print(f"  {run}: {cell(rec)}" + (f" | families: {fams}" if fams else ""))
            if rec["error"]:
                notes.append(f"{g} 07 cross-family ({run}): {rec['error']}")

        if args.all:
            print(f"\nall run folders ({g}):")
            for s, info in subs.items():
                lines = []
                for key, pattern in OTHER_RUNS.items():
                    for path in sorted(info["paths"]["dir"].glob(pattern)):
                        rel = path.parent.relative_to(info["paths"]["dir"])
                        rec = read_record({"run": str(rel), "json": path})
                        lines.append([str(rel), cell(rec)])
                print(f"\n{s}")
                print(table(lines, ["run folder", "status"]) if lines else "  -")

    print(
        "\nok complete | err complete_with_errors | part half done | FAIL failed"
        " | int interrupted | run running | - not run | * no run.json: date of the output file"
    )
    if notes:
        print("\nnotes:")
        for n in notes:
            print(f"  {n}")


if __name__ == "__main__":
    main()
