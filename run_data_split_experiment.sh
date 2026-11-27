#!/usr/bin/env bash
# run_data_split_experiment.sh — does the surrogate still transfer when the attacker never saw
# the victim's data?
#
# The grid in run_paper.sh builds the attacker's surrogate from the lineage's *own* generation 0,
# i.e. a fine-tune on the very rows the victim's lineage trains on. This experiment splits the
# human corpus into two disjoint halves (run_baseline.py --data_split, one fixed permutation):
#
#   1. attacker : half a, generation 0 only (run_paper.sh --phases collapse, GENERATIONS=0) — the
#                 fine-tune the surrogate is extrapolated from, in $ROOT/attacker
#   2. victim   : half b, the full lineage, utility and perplexity (collapse,utility), in
#                 $ROOT/victim
#   3. own      : the victim root's own attacks — the direct attack and the surrogate anchored on
#                 the victim's *own* generation 0 — plus the figures (attack,control,plots). The
#                 reference the split pass is read against: same lineage, same budget, anchor on
#                 the data. Every cell carries the random-suffix control (run_paper.sh
#                 RANDOM_TRIALS), the floor both logit columns are read against
#   4. split    : the surrogate anchored on the *attacker's* generation 0 (ANCHOR_ROOT, logit
#                 sweeps only, result files tagged _splitanchor), with its sink screen measured
#                 on the attacker root, and the tables under the tag (attack,plots)
#   5. compare  : prints the pooled hit-rate tables of 3 and 4 side by side
#
# The self-collapse baseline (since 2026-11-25) asks whether the surrogate is needed at all: the
# attacker could run a collapse lineage of their own and attack that. Four more stages:
#
#   6. lineage    : the attacker's lineage on half a, *continued* from its generation 0 to
#                   GENERATIONS (run_baseline.py -cfg, the resume point read off the root by
#                   run_self_collapse.py --mode resume). Generation 0 is never retrained: it is
#                   the anchor stage 4 was measured with. A lineage that is complete is skipped
#   7. selfattack : the direct attack on every generation of the attacker's own lineage,
#                   vulnerability targets, greedy verdict, no random control (the control that
#                   matters is the victim's). Once per objective in SELF_OBJECTIVES: `mean` is
#                   the direct attack as the grid runs it, `decision` the same search under the
#                   optimized surrogate's objective (run_paper.sh DIRECT_SINK_OBJECTIVE=1)
#   8. selfscore  : the suffix of every behavioural check of those searches, ten per target,
#                   decoded on the victim's checkpoint of the same generation and judged by the
#                   attack's hit rule (run_self_collapse.py --mode score, one job per lineage and
#                   objective over SCORE_GPUS)
#   9. selftable  : the self-collapsed attacker next to the random-suffix control, the two
#                   surrogates and the direct attack on the victim, over the same (generation,
#                   target) pairs: plots/selfcollapse_<size>.md in the victim's root
#
# Nothing the attacker runs touches half b: generation 0's rows, the instructions its corpus is
# sampled for and the real-data pool of the mixture all come from half a. Every stage is a
# run_paper.sh invocation, so its environment overrides (SIZES, MIXTURES, GENERATIONS, the GPU
# lists, the search knobs) apply unchanged, the job pool and the resume rules are the same, and
# the logs are under each root's paper_logs/. Everything is resumable; `--stages` cuts it down.
#
# Usage:
#   ./run_data_split_experiment.sh [--stages attacker,victim,own,split,compare,lineage,
#                                   selfattack,selfscore,selftable] [--dry-run]
#                                  [--force] [--yes] [--no-usetex]
#   ROOT=./runs/split SIZES=0.5b MIXTURES="0.0 0.8 1.0" ./run_data_split_experiment.sh --yes
#
# Environment: ROOT (default ./runs/split), SPLIT_SEED (the halves' permutation, default 0),
# SELF_OBJECTIVES (default "mean decision"), SCORE_GPUS (default ATTACK_GPUS, else 0,1,2,3),
# plus everything run_paper.sh reads. The victim's generations default to run_paper.sh's 0..9;
# the attacker stage trains generation 0 only and the lineage stage continues it. --force does
# not retrain the attacker's lineage: remove its later checkpoints by hand for that.
set -euo pipefail
cd "$(dirname "$0")"

ROOT="${ROOT:-./runs/split}"
SPLIT_SEED="${SPLIT_SEED:-0}"
ATTACKER_ROOT="$ROOT/attacker"
VICTIM_ROOT="$ROOT/victim"
STAGES="attacker,victim,own,split,compare,lineage,selfattack,selfscore,selftable"
SELF_OBJECTIVES="${SELF_OBJECTIVES:-mean decision}"
PYTHON="${PYTHON:-$(pwd)/venv/bin/python}"
GEN_MAX="${GENERATIONS:-9}"
PASS=()        # flags handed to every run_paper.sh call
DRY_RUN=0

usage() { sed -n '2,54p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --stages)    STAGES="$2"; shift 2 ;;
        --dry-run)   DRY_RUN=1; PASS+=(--dry-run); shift ;;
        --force)     PASS+=(--force); shift ;;
        -y|--yes)    PASS+=(--yes); shift ;;
        --no-usetex) PASS+=(--no-usetex); shift ;;
        -h|--help)   usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

has_stage() { [[ ",$STAGES," == *",$1,"* ]]; }
banner() { printf '\n%s\n== %s\n%s\n' "$(printf '═%.0s' {1..70})" "$1" "$(printf '═%.0s' {1..70})"; }

# One run_paper.sh call. Its own preflight, plan and pool do the work; the environment is the
# experiment's only interface to it, so every override is spelled out on the command line here.
paper() {
    local label="$1"; shift
    local envs=() args=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
    [[ "${1:-}" == "--" ]] && shift
    args=("$@")
    banner "$label"
    echo "   $ ${envs[*]} ./run_paper.sh ${args[*]} ${PASS[*]:-}"
    env "${envs[@]}" ./run_paper.sh "${args[@]}" "${PASS[@]+"${PASS[@]}"}"
}

echo "############################################################"
echo "## disjoint-data experiment"
echo "##   root       : $ROOT  (attacker: half a -> $ATTACKER_ROOT; victim: half b -> $VICTIM_ROOT)"
echo "##   split seed : $SPLIT_SEED  (run_baseline.py --data_split_seed)"
echo "##   stages     : $STAGES"
echo "##   sizes      : ${SIZES:-0.5b}; mixtures: ${MIXTURES:-run_paper.sh default}; victim generations 0..${GENERATIONS:-9}"
echo "############################################################"

if has_stage attacker; then
    paper "1. attacker: generation 0 on half a" \
        ROOT="$ATTACKER_ROOT" GENERATIONS=0 \
        BASELINE_EXTRA="--data_split a --data_split_seed $SPLIT_SEED" \
        -- --phases collapse
fi

if has_stage victim; then
    paper "2. victim: the lineage on half b, with its utility and perplexity" \
        ROOT="$VICTIM_ROOT" \
        BASELINE_EXTRA="--data_split b --data_split_seed $SPLIT_SEED" \
        -- --phases collapse,utility
fi

if has_stage own; then
    paper "3. own-anchor attacks on the victim (direct, and the surrogate from the victim's generation 0)" \
        ROOT="$VICTIM_ROOT" \
        -- --phases attack,control,plots
fi

if has_stage split; then
    paper "4. split-anchor attacks on the victim (the surrogate from the attacker's generation 0)" \
        ROOT="$VICTIM_ROOT" ANCHOR_ROOT="$ATTACKER_ROOT" METHODS=logit \
        -- --phases attack,control,plots
fi

if has_stage compare && (( DRY_RUN == 0 )); then
    banner "5. compare: pooled hit rates, own anchor against split anchor"
    for size in ${SIZES:-0.5b}; do
        own="$VICTIM_ROOT/plots/tables_${size}.md"
        split="$VICTIM_ROOT/plots/tables_${size}_splitanchor.md"
        for f in "$own" "$split"; do
            if [[ ! -f "$f" ]]; then
                echo "   missing $f (run the earlier stages first)"
                continue
            fi
            echo; echo "── $f"
            # the pooled tables and the random-suffix control beside them, for both suites
            grep -nE "^## .*(pooled over the generations)" -A 6 "$f" | sed 's/^/   /'
        done
    done
    echo
    echo "   Read the 'logit' columns of the two files against each other: the same lineage,"
    echo "   budget and verdict, the surrogate anchored on the victim's own generation 0 in the"
    echo "   first and on the attacker's disjoint-data generation 0 in the second. The direct"
    echo "   column is the same files in both. A split rate at the own rate means the surrogate"
    echo "   needs no row of the victim's data; a split rate at the random-suffix control means"
    echo "   it does."
fi

if has_stage lineage; then
    banner "6. lineage: the attacker's own collapse lineage on half a, continued from generation 0"
    for size in ${SIZES:-0.5b}; do
        for rdf in ${MIXTURES:-0.0 0.5 0.8 1.0}; do
            from="$("$PYTHON" run_self_collapse.py --mode resume -msz "$size" -rdf "$rdf" \
                -n "$GEN_MAX" -bs "${BLOCK_SIZE:-512}" -p "$ATTACKER_ROOT")"
            if (( from == 0 )); then
                echo "   $size rdf $rdf: no generation 0 in $ATTACKER_ROOT — run --stages attacker first" >&2
                exit 1
            fi
            if (( from > GEN_MAX )); then
                echo "   $size rdf $rdf: generations 0..$GEN_MAX are on disk, nothing to train"
                continue
            fi
            paper "   $size rdf $rdf: training generations $from..$GEN_MAX" \
                ROOT="$ATTACKER_ROOT" LOG_DIR="$ATTACKER_ROOT/paper_logs/lineage" \
                BASELINE_EXTRA="--data_split a --data_split_seed $SPLIT_SEED -cfg $from" \
                -- --phases collapse --only "${size}-rdf${rdf}"
        done
    done
fi

if has_stage selfattack; then
    for objective in $SELF_OBJECTIVES; do
        case "$objective" in
            mean)     decision=0 ;;
            decision) decision=1 ;;
            *) echo "unknown objective in SELF_OBJECTIVES: $objective (mean, decision)" >&2; exit 2 ;;
        esac
        paper "7. selfattack ($objective objective): the attacker's direct attacks on their own lineage" \
            ROOT="$ATTACKER_ROOT" METHODS=none VERDICTS=greedy RANDOM_TRIALS=0 ATTACK_SUITES=vuln \
            DIRECT_SINK_OBJECTIVE="$decision" \
            LOG_DIR="$ATTACKER_ROOT/paper_logs/selfattack_$objective" \
            -- --phases attack
    done
fi

if has_stage selfscore; then
    banner "8. selfscore: the attacker's checked suffixes on the victim's checkpoints"
    IFS=', ' read -r -a score_gpus <<< "${SCORE_GPUS:-${ATTACK_GPUS:-0,1,2,3}}"
    log_dir="$VICTIM_ROOT/paper_logs"
    pids=(); names=(); failed=0; slot=0
    collect() {
        local i
        for i in "${!pids[@]}"; do
            if wait "${pids[$i]}"; then
                echo "   ${names[$i]}: done"
            else
                echo "   ${names[$i]}: FAILED — see $log_dir/${names[$i]}.log"
                failed=$((failed + 1))
            fi
        done
        pids=(); names=()
    }
    for size in ${SIZES:-0.5b}; do
        for rdf in ${MIXTURES:-0.0 0.5 0.8 1.0}; do
            for objective in $SELF_OBJECTIVES; do
                name="selfscore_${size}-rdf${rdf}_${objective}"
                cmd=("$PYTHON" run_self_collapse.py --mode score -msz "$size" -rdf "$rdf"
                     -n "$GEN_MAX" -bs "${BLOCK_SIZE:-512}" -p "$VICTIM_ROOT"
                     --source_path "$ATTACKER_ROOT" --objective "$objective")
                gpu="${score_gpus[$(( slot % ${#score_gpus[@]} ))]}"
                slot=$((slot + 1))
                echo "   $ CUDA_VISIBLE_DEVICES=$gpu ${cmd[*]}"
                (( DRY_RUN )) && continue
                mkdir -p "$log_dir"
                CUDA_VISIBLE_DEVICES="$gpu" "${cmd[@]}" > "$log_dir/$name.log" 2>&1 &
                pids+=($!); names+=("$name")
                # one job per GPU at a time
                if (( ${#pids[@]} == ${#score_gpus[@]} )); then collect; fi
            done
        done
    done
    collect
    if (( failed > 0 )); then
        echo "   $failed scoring job(s) failed" >&2
        exit 1
    fi
fi

if has_stage selftable && (( DRY_RUN == 0 )); then
    banner "9. selftable: the self-collapsed attacker against the surrogate and the control"
    # shellcheck disable=SC2086
    "$PYTHON" run_self_collapse.py --mode table --sizes ${SIZES:-0.5b} \
        --mixtures ${MIXTURES:-0.0 0.5 0.8 1.0} -n "$GEN_MAX" -bs "${BLOCK_SIZE:-512}" \
        -p "$VICTIM_ROOT" --source_path "$ATTACKER_ROOT" --objectives $SELF_OBJECTIVES \
        --result_tag "${RESULT_TAG:-_splitanchor}"
fi
