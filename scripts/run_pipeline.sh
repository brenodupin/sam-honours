#!/usr/bin/env bash
# Runs the pipeline from the data to the guide-tree scale fit (pass 1), one step after another:
#
#   notebooks/01_get_data -> notebooks/02_gene_pairs
#   -> guide_trees/01_cds_tree -> 02_cds_fasta -> 03_mafft -> 04_iq_tree
#   -> guide_trees/05_igr_tree -> 06_clustalo -> 07_refine_scale
#
# Run names come from config.yaml / <subgroup>.yaml as usual. Pass 2 (set the fitted scale in
# each <subgroup>.yaml, then guide_trees/05 again) is by hand; the commands are printed at the end.
#
# Usage (from anywhere; paths are relative to the repo root):
#   scripts/run_pipeline.sh                                  # every subgroup in config.yaml
#   scripts/run_pipeline.sh --groups plants_plt/poaceae      # same names as the steps' --groups
#   scripts/run_pipeline.sh --from guide_trees/04            # resume at a step (part of its path)
#   scripts/run_pipeline.sh --from 02_gene --to 02_cds       # a range of steps
#   scripts/run_pipeline.sh --workers 20                     # threads for guide_trees/03, 04, 06, 07
#   scripts/run_pipeline.sh --list                           # print the steps and exit
#
# Everything is printed; for a log, redirect it:
#   mkdir -p logs && nohup scripts/run_pipeline.sh --groups plants_plt/poaceae > logs/run_poaceae.log 2>&1 &
#
# Stops at the first step that fails. Without --workers, and for overwrite, each step's own
# defaults apply. PYTHON=/path/to/python scripts/run_pipeline.sh uses another interpreter.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"

STEPS=(
    notebooks/01_get_data.py
    notebooks/02_gene_pairs.py
    guide_trees/01_cds_tree.py
    guide_trees/02_cds_fasta.py
    guide_trees/03_mafft.py
    guide_trees/04_iq_tree.py
    guide_trees/05_igr_tree.py
    guide_trees/06_clustalo.py
    guide_trees/07_refine_scale.py
)
# steps that take --workers
WORKER_STEPS=" guide_trees/03_mafft.py guide_trees/04_iq_tree.py guide_trees/06_clustalo.py guide_trees/07_refine_scale.py "

SEL_GROUPS=()  # (not GROUPS: bash reserves that name)
FROM=""
TO=""
WORKERS=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --groups)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do SEL_GROUPS+=("$1"); shift; done
            [[ ${#SEL_GROUPS[@]} -gt 0 ]] || { echo "--groups needs at least one name" >&2; exit 2; }
            ;;
        --from) FROM="${2:?--from needs a step}"; shift 2 ;;
        --to) TO="${2:?--to needs a step}"; shift 2 ;;
        --workers)
            WORKERS="${2:?--workers needs a number}"; shift 2
            [[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "--workers must be a positive integer" >&2; exit 2; }
            ;;
        --list) printf '%s\n' "${STEPS[@]}"; exit 0 ;;
        -h|--help) sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
done

# index of the one step whose path contains $1
step_index() {
    local i found=-1
    for i in "${!STEPS[@]}"; do
        if [[ "${STEPS[$i]}" == *"$1"* ]]; then
            [[ $found -eq -1 ]] || { echo "'$1' matches more than one step" >&2; exit 2; }
            found=$i
        fi
    done
    [[ $found -ge 0 ]] || { echo "'$1' matches no step (see --list)" >&2; exit 2; }
    echo "$found"
}
first=0
last=$((${#STEPS[@]} - 1))
[[ -z "$FROM" ]] || first=$(step_index "$FROM")
[[ -z "$TO" ]] || last=$(step_index "$TO")
[[ $first -le $last ]] || { echo "--from comes after --to" >&2; exit 2; }

GROUP_ARGS=()
[[ ${#SEL_GROUPS[@]} -eq 0 ]] || GROUP_ARGS=(--groups "${SEL_GROUPS[@]}")

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
hms() { printf '%dh%02dm%02ds' $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }

echo "[$(stamp)] run_pipeline.sh: steps $((first + 1))-$((last + 1)) of ${#STEPS[@]}" \
     "| groups: ${SEL_GROUPS[*]:-all (config.yaml)} | workers: ${WORKERS:-step defaults}" \
     "| git $(git rev-parse --short HEAD 2>/dev/null || echo '?')"

current=""
trap 'echo "[$(stamp)] FAILED at $current"' ERR

start_all=$SECONDS
for ((i = first; i <= last; i++)); do
    current="${STEPS[$i]}"
    args=(${GROUP_ARGS[@]+"${GROUP_ARGS[@]}"})
    [[ -z "$WORKERS" || "$WORKER_STEPS" != *" $current "* ]] || args+=(--workers "$WORKERS")
    echo "[$(stamp)] >>> $current"
    t0=$SECONDS
    "$PYTHON" -u "$current" ${args[@]+"${args[@]}"}
    echo "[$(stamp)] <<< $current done in $(hms $((SECONDS - t0)))"
done
trap - ERR

echo "[$(stamp)] run_pipeline.sh: all steps done in $(hms $((SECONDS - start_all)))"
echo
"$PYTHON" status.py ${GROUP_ARGS[@]+"${GROUP_ARGS[@]}"} || true

if [[ $last -eq $((${#STEPS[@]} - 1)) ]]; then
    cat <<EOF

Pass 2 (by hand): for each subgroup, copy the guide_tree_scale lines 07_refine_scale printed
above into its <subgroup>.yaml, with runs: guide_trees: <name>_refined, then:

    $PYTHON -u guide_trees/05_igr_tree.py ${SEL_GROUPS[*]:+--groups ${SEL_GROUPS[*]}}

and continue with notebooks/03_prank.
EOF
fi
