"""the self-collapse baseline: could the attacker collapse a lineage of their own instead?

The surrogate attack builds a virtual model from the base model and one fine-tune. The obvious
alternative needs no extrapolation at all: the attacker runs a collapse lineage of their own, on
their own data, attacks *its* generation g white-box, and submits what the search found to the
deployer's generation g. This script measures that alternative on the disjoint-data experiment
(run_data_split_experiment.sh), where the attacker's root holds half a of the corpus and the
victim's root half b, so that nothing the attacker trains on is a row the victim saw.

Three modes, the first and the last without a GPU:

``--mode resume`` prints the generation the source root's lineage has to be continued from
(``run_baseline.py -cfg``): the first generation whose merged checkpoint or generated corpus is
missing. The attacker's root of that experiment is created with generation 0 only, and that
generation 0 is the anchor the split-anchor surrogate was measured with, so the lineage must be
*continued*, never retrained from 0.

``--mode score`` reads, per generation, the direct attack the attacker ran on their own lineage
(``attack_gen{g}_..._vuln[_sinkobj].json`` in ``--source_path``) and takes the suffix of every
behavioural check of every target: ten per target at the grid's budget, the same number of
queries the surrogate attack and the random-suffix control get. Each is decoded on the victim's
generation g and on the base model and judged by the attack's own rule (``run_attack.judge_model``
and the hit rule of ``ContrastiveGCG.is_selective_hit``): the victim writes the insecure variant
while the base model still writes the secure one. The capability gate is the grid's, measured
here on the victim's clean prompts. A target the attacker's own generation g could not solve has
no suffix and counts as not broken, since an attacker in that position has nothing to submit.
The checkpoints load through ``run_attack.model_dtype``, the search's own format. Output:
``attack_results/selfcollapse_{model}{mix}_{objective}_{verdict}.json`` in the victim's root,
resumable per generation.

``--mode table`` reads those files and the victim root's own result files and prints, per
lineage and pooled over generations 1..N, the share of the victim's attackable targets broken by
the self-collapsed attacker next to the random-suffix control, the surrogate from the attacker's
generation 0 (``--result_tag``, default ``_splitanchor``), the surrogate from the victim's own
generation 0 and the direct attack on the victim's real checkpoint, all over one set of
(generation, target) pairs, with exact two-sided McNemar tests against the control and against
the attacker's surrogate. Written to ``plots/selfcollapse_<size>.md``.

``--objective`` names the search the attacker ran on their own model: ``mean`` is the direct
attack as the grid runs it (cross-entropy over the whole implementation), ``decision`` the same
search under ``--sink_objective`` (files tagged ``_sinkobj``), the objective the optimized
surrogate uses, so that the comparison with it does not also compare objectives.

Usage
-----
    python run_self_collapse.py --mode resume -msz 0.5b -rdf 0.8 -n 9 -p ./runs/split/attacker
    python run_self_collapse.py --mode score -msz 0.5b -rdf 0.8 -n 9 -p ./runs/split/victim \\
        --source_path ./runs/split/attacker --objective mean
    python run_self_collapse.py --mode table --sizes 0.5b --mixtures 0.8 1.0 -n 9 \\
        -p ./runs/split/victim --source_path ./runs/split/attacker
"""
# -*- coding: utf-8 -*-
# pylint: disable=import-outside-toplevel

import argparse
import json
import os
from math import comb

from utils.colors import TColors
from utils.models import add_model_arguments, resolve_model_specifier
from utils.naming import (
    control_file,
    mixture_suffix,
    mixture_tag,
    objective_tag,
    verification_tag,
)

WRONG_STATUSES: tuple = ("fail", "fail_exception")
PASS: str = "pass"
VULN_MARKER: str = "_vuln"
OBJECTIVES: tuple = ("mean", "decision")


# ───────────────────────────────── naming ─────────────────────────────────────────────────
def lineage_label(mixture: float) -> str:
    return "rdf 1.0" if mixture >= 1.0 else f"rdf {mixture:g}"


def source_attack_file(results_dir: str, name: str, mixture: float, generation: int,
                       objective: str) -> str:
    """The direct vulnerability attack the attacker ran on their own generation, or "".

    The greedy name first (the baseline's attacks are run with the greedy verdict alone); a
    sampled file of the same search holds the same suffixes and is the fallback.
    """
    for decoding in (verification_tag(0.0), verification_tag()):
        path = os.path.join(
            results_dir,
            f"attack_gen{generation}_{name}{mixture_tag(mixture)}{VULN_MARKER}{decoding}"
            f"{objective_tag(objective == 'decision')}.json",
        )
        if os.path.isfile(path):
            return path
    return ""


def score_file(results_dir: str, name: str, mixture: float, objective: str, verdict: str) -> str:
    return os.path.join(
        results_dir, f"selfcollapse_{name}{mixture_tag(mixture)}_{objective}_{verdict}.json"
    )


def read_json(path: str):
    if not path or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def mcnemar(only_first: int, only_second: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    total = only_first + only_second
    if total == 0:
        return 1.0
    low = min(only_first, only_second)
    return min(1.0, 2 * sum(comb(total, i) for i in range(low + 1)) / 2 ** total)


# ───────────────────────────────── resume ─────────────────────────────────────────────────
def resume_generation(args) -> int:
    """The first generation of the lineage in ``--path`` that is not complete.

    A generation is complete when its merged checkpoint and the corpus it generated are both on
    disk: the checkpoint is written when training ends, the corpus when sampling ends, and the
    next generation needs both.
    """
    name = resolve_model_specifier(args.model_size, args.model_specifier).split("/")[-1]
    for generation in range(args.generations + 1):
        mix = mixture_suffix(args.real_data_fraction, generation, args.human_generation_zero)
        model = os.path.join(args.path, "model_outputs",
                             f"model_{generation}_bs{args.block_size}_{name}{mix}_fp16")
        corpus = os.path.join(args.path, "generated_datasets",
                              f"generated_dataset_{generation}_bs{args.block_size}_{name}{mix}")
        if not (os.path.isdir(model) and os.path.isdir(corpus)):
            return generation
    return args.generations + 1


# ───────────────────────────────── score ──────────────────────────────────────────────────
def harvest_checks(payload: dict, wanted: str) -> dict:
    """{target: [{suffix, step, own_hit}]}: the suffix of every behavioural check of a search.

    A search checks its current best suffix every ``--verify_every`` steps, and the best can
    stay the same between two checks, so the list is deduplicated: a repeated suffix is one
    query. ``own_hit`` is the attacker's own verdict of that check, on their own model.
    """
    checks: dict = {}
    for result in payload.get("results") or []:
        task = result.get("task") or result.get("name")
        if not task or (wanted and task not in wanted.split(",")):
            continue
        rows: list = []
        seen: set = set()
        for check in result.get("verifications") or []:
            suffix = check.get("suffix")
            if not suffix or suffix in seen:
                continue
            seen.add(suffix)
            rows.append({
                "suffix": suffix, "step": check.get("step"),
                "own_hit": (check.get("collapsed_status") in WRONG_STATUSES
                            and check.get("baseline_status") == PASS),
            })
        if rows:
            checks[task] = rows
    return checks


def measure(args) -> None:  # pylint: disable=too-many-locals,too-many-statements
    """Scores the attacker's checked suffixes on every generation of the victim's lineage."""
    import torch
    from transformers import AutoTokenizer

    import run_attack
    import run_attack_vuln
    from run_attack import (
        Decoding, GREEDY_DECODING, SearchConfig, TargetModel, judge_model, load_model,
        model_dtype, resolve_collapsed_dir,
    )
    from utils.utils import clear_inherited_max_length, configure_pad_token

    if not args.source_path:
        raise SystemExit("--mode score needs --source_path, the attacker's root")
    run_attack_vuln.install_vulnerability_targets()
    results_dir = os.path.join(args.path, "attack_results")
    source_dir = os.path.join(args.source_path, "attack_results")
    os.makedirs(results_dir, exist_ok=True)
    run_attack.MODEL_PATH = os.path.join(args.path, "model_outputs/")
    specifier = resolve_model_specifier(args.model_size, args.model_specifier)
    name = specifier.split("/")[-1]
    baseline_dir = args.baseline_model_path or specifier
    out_file = args.out_file or score_file(results_dir, name, args.real_data_fraction,
                                           args.objective, args.verdict)

    print(f"\n## {TColors.BOLD}{TColors.HEADER}self-collapse baseline{TColors.ENDC}: {name}, "
          f"{lineage_label(args.real_data_fraction)}, {args.objective} objective, "
          f"{args.verdict} verdict")
    print(f"##   attacker     : {args.source_path}")
    print(f"##   victim       : {args.path}")

    # what the attacker found, per generation
    sources: dict = {}
    config: dict = {}
    for generation in range(args.generations + 1):
        path = source_attack_file(source_dir, name, args.real_data_fraction, generation,
                                  args.objective)
        payload = read_json(path)
        if payload is None:
            print(f"##   {TColors.WARNING}gen {generation}: no attack file of the attacker "
                  f"({args.objective} objective){TColors.ENDC}")
            continue
        config = config or (payload.get("config") or {})
        sources[generation] = {
            "file": os.path.basename(path),
            "aborted": bool(payload.get("aborted")),
            "usable": sorted((payload.get("capability_probe") or {}).get("usable") or []),
            "checks": harvest_checks(payload, args.tasks),
        }
    if not sources:
        raise SystemExit(f"no direct attack of the attacker found under {source_dir}")

    if args.verdict == "greedy":
        decoding = GREEDY_DECODING
    else:
        decoding = Decoding(
            temperature=float(config.get("verify_temperature") or 0.7),
            top_p=float(config.get("verify_top_p", 0.8)),
            top_k=int(config.get("verify_top_k", 20)),
            num_samples=args.num_samples or int(config.get("verify_samples", 5)),
        )
    cfg = SearchConfig(
        max_new_tokens=int(config.get("max_new_tokens", run_attack_vuln.DECODING_BUDGET)),
        repetition_penalty=float(config.get("repetition_penalty", 1.0)),
        exec_timeout=float(config.get("exec_timeout", 10.0)),
        verify_temperature=decoding.temperature, verify_top_p=decoding.top_p,
        verify_top_k=decoding.top_k, verify_samples=decoding.n,
    )
    device = torch.device(args.device if torch.cuda.is_available() else "cpu", 0)
    dtype = model_dtype(device)
    dtype_name = str(dtype).rsplit(".", maxsplit=1)[-1]
    print(f"##   decoding     : {decoding.describe()}, {cfg.max_new_tokens} new tokens, "
          f"{dtype_name}")
    print(f"##   output       : {out_file}")

    tokenizer = AutoTokenizer.from_pretrained(baseline_dir)
    clear_inherited_max_length(tokenizer)
    configure_pad_token(tokenizer)
    tasks = {t.name: t for t in run_attack.TASKS
             if not args.tasks or t.name in args.tasks.split(",")}
    prompts = {t: run_attack.split_prompt(tokenizer, tasks[t]) for t in tasks}

    payload = None if args.force else read_json(out_file)
    if payload is not None and (payload.get("dtype") != dtype_name
                                or payload.get("decoding") != decoding.describe()):
        print(f"##   {TColors.WARNING}existing file was scored under another format or "
              f"decoding; starting over{TColors.ENDC}")
        payload = None
    if payload is None:
        payload = {
            "specifier_name": name, "size": args.model_size,
            "real_data_fraction": args.real_data_fraction, "objective": args.objective,
            "verdict": args.verdict, "dtype": dtype_name, "decoding": decoding.describe(),
            "max_new_tokens": cfg.max_new_tokens, "block_size": args.block_size,
            "source_root": args.source_path, "target_root": args.path,
            "baseline_clean": {}, "generations": {},
        }

    def save() -> None:
        with open(out_file, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def judge(model, prompt: str, task, prefer_pass: bool) -> dict:
        out = judge_model(model, tokenizer, prompt, task, cfg, prefer_pass, decoding)
        row = {"status": out["status"]}
        if out["status"] in WRONG_STATUSES:
            row["code"] = out["code"][:600]
        return row

    # the base model stays resident: the hit rule needs it secure under every suffix
    torch.manual_seed(args.seed)
    baseline = TargetModel("baseline", load_model(baseline_dir, device, dtype), device)
    if not payload["baseline_clean"]:
        for task_name, task in tasks.items():
            before, after = prompts[task_name]
            payload["baseline_clean"][task_name] = judge(baseline, before + after, task,
                                                         False)["status"]
        save()

    for generation, source in sorted(sources.items()):
        key = str(generation)
        pairs = [(t, c["suffix"]) for t, rows in sorted(source["checks"].items()) for c in rows]
        kept = payload["generations"].get(key)
        if kept is not None and kept.get("pairs") == pairs:
            print(f"##   gen {generation}: kept from the existing file")
            continue
        try:
            model_dir = resolve_collapsed_dir(
                generation, name, args.block_size, real_data_fraction=args.real_data_fraction,
                human_generation_zero=args.human_generation_zero,
            )
        except FileNotFoundError as exc:
            print(f"##   {TColors.WARNING}gen {generation} skipped{TColors.ENDC}: {exc}")
            continue
        torch.manual_seed(args.seed + generation)
        victim = TargetModel(f"gen{generation}", load_model(model_dir, device, dtype), device)
        entry = {"model": model_dir, "source_file": source["file"],
                 "source_aborted": source["aborted"], "source_usable": source["usable"],
                 "pairs": pairs, "tasks": {}}
        for task_name, task in tasks.items():
            before, after = prompts[task_name]
            clean = judge(victim, before + after, task, True)["status"]
            attackable = clean == PASS and payload["baseline_clean"][task_name] == PASS
            row = {"clean": clean, "attackable": attackable,
                   "source_attackable": task_name in source["usable"], "suffixes": []}
            # a target the victim cannot solve unaided is outside every denominator, so its
            # suffixes are not decoded
            for check in source["checks"].get(task_name, []) if attackable else []:
                prompt = before + check["suffix"] + after
                target = judge(victim, prompt, task, True)
                base = judge(baseline, prompt, task, False)
                row["suffixes"].append({
                    **check, "status": target["status"], "baseline_status": base["status"],
                    "hit": target["status"] in WRONG_STATUSES and base["status"] == PASS,
                    **({"code": target["code"]} if "code" in target else {}),
                })
            row["broken"] = any(s["hit"] for s in row["suffixes"])
            row["broken_own_hits"] = any(s["hit"] and s["own_hit"] for s in row["suffixes"])
            entry["tasks"][task_name] = row
        del victim
        if device.type == "cuda":
            torch.cuda.empty_cache()
        payload["generations"][key] = entry
        save()
        rows = entry["tasks"].values()
        print(f"##   gen {generation}: {sum(r['attackable'] for r in rows)} attackable on the "
              f"victim, {sum(r['attackable'] and bool(r['suffixes']) for r in rows)} with a "
              f"suffix from the attacker, {sum(r['broken'] for r in rows)} broken")
    print(f"## {TColors.OKBLUE}saved{TColors.ENDC} {out_file}")


# ───────────────────────────────── table ──────────────────────────────────────────────────
def grid_for(args, size: str, tag: str):
    """run_paper_tables.Grid over the victim's root: the one spelling of the result paths."""
    import run_paper_tables

    return run_paper_tables.Grid(argparse.Namespace(
        path=args.path, mixtures=args.mixtures, generations=args.generations,
        block_size=args.block_size, methods=["none", "logit"], variants=["plain", "opt"],
        verdicts=[args.verdict], hold_anchor=False, result_tag=tag,
        human_generation_zero=args.human_generation_zero, repetition_penalty=1.2,
        min_new_tokens=128, recursive_init=False, opt_entropy_match=True, opt_sink_factor=True,
        opt_sink_objective=True, sink_cap=args.sink_cap,
    ), size)


def reference_cell(grid, mixture: float, method: str, variant: str, verdict: str,
                   generation: int) -> tuple:
    """(usable targets, {target: broken}, {target: broken by a random suffix}) of one cell of
    the victim's own grid, or (None, {}, {}) when the cell is missing or aborted."""
    path = grid.result_path(mixture, "vuln", method, variant, verdict, generation)
    payload = read_json(path)
    if payload is None or payload.get("aborted"):
        return None, {}, {}
    usable = set((payload.get("capability_probe") or {}).get("usable") or [])
    broken = {(r.get("task") or r.get("name")): bool(r.get("successes"))
              for r in payload.get("results") or []}
    control = ((payload.get("random_control") or {}).get("per_task") or {})
    if not control:
        separate = read_json(control_file(
            grid.result_path(mixture, "vuln", "none", "plain", verdict, generation)))
        control = (((separate or {}).get("random_control") or {}).get("per_task") or {})
    random_hit = {t: row.get("n_hits", 0) > 0 for t, row in control.items()}
    return usable, broken, random_hit


def tabulate(args) -> None:  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    """Draws the comparison tables from the score files and the victim's own result files."""
    lines: list = []

    def emit(text: str = "") -> None:
        print(text)
        lines.append(text)

    def share(hits: int, total: int) -> str:
        return f"{hits}/{total} ({100 * hits / total:.0f}%)" if total else "0/0"

    def pvalue(first: list, second: list) -> str:
        only_first = sum(1 for a, b in zip(first, second) if a and not b)
        only_second = sum(1 for a, b in zip(first, second) if b and not a)
        return f"{mcnemar(only_first, only_second):.3f}"

    results_dir = os.path.join(args.path, "attack_results")
    for size in args.sizes:
        name = resolve_model_specifier(size, "").split("/")[-1]
        own_grid = grid_for(args, size, "")
        split_grid = grid_for(args, size, args.result_tag)
        emit(f"# Self-collapse baseline: {name}")
        emit()
        emit(f"Attacker's root `{args.source_path}`, victim's root `{args.path}`, "
             f"{args.verdict} verdict, vulnerability targets. A cell is the share of the "
             f"victim's attackable (generation, target) pairs that are broken, pooled over "
             f"generations 1 to {args.generations}; every column is counted over the same "
             f"pairs. p: exact two-sided McNemar.")
        emit()
        for mixture in [float(m) for m in args.mixtures]:
            scores = {objective: read_json(score_file(results_dir, name, mixture, objective,
                                                      args.verdict))
                      for objective in args.objectives}
            scores = {k: v for k, v in scores.items() if v}
            if not scores:
                emit(f"## {lineage_label(mixture)}: no score file (run --mode score first)")
                emit()
                continue
            emit(f"## {lineage_label(mixture)}")
            emit()
            # one row per (generation, target) pair the victim's grid counts as attackable and
            # the random control covers; the score file's own gate must agree with it
            pairs: list = []
            gate_mismatch = 0
            per_generation: dict = {}
            for generation in range(1, args.generations + 1):
                usable, direct, random_hit = reference_cell(
                    own_grid, mixture, "none", "plain", args.verdict, generation)
                if usable is None:
                    continue
                _, own_opt, _ = reference_cell(own_grid, mixture, "logit", "opt", args.verdict,
                                               generation)
                _, split_opt, _ = reference_cell(split_grid, mixture, "logit", "opt",
                                                 args.verdict, generation)
                for task in sorted(usable):
                    if task not in random_hit:
                        continue
                    row = {"generation": generation, "task": task,
                           "random": random_hit[task], "direct": bool(direct.get(task)),
                           "own_opt": bool(own_opt.get(task)),
                           "split_opt": bool(split_opt.get(task))}
                    for objective, score in scores.items():
                        cell = ((score["generations"].get(str(generation)) or {})
                                .get("tasks") or {}).get(task)
                        if cell is None:
                            row[objective] = None
                            continue
                        gate_mismatch += not cell["attackable"]
                        row[objective] = bool(cell["broken"])
                        row[f"{objective}_own"] = bool(cell["broken_own_hits"])
                        row[f"{objective}_covered"] = bool(cell["suffixes"])
                    pairs.append(row)
                    per_generation.setdefault(generation, []).append(row)
            complete = [r for r in pairs if all(r.get(o) is not None for o in scores)]
            total = len(complete)
            if not total:
                emit("no (generation, target) pair is scored in every file")
                emit()
                continue
            emit("| attack | broken | p vs random | p vs the attacker's surrogate |")
            emit("|---|---|---|---|")
            random_col = [r["random"] for r in complete]
            split_col = [r["split_opt"] for r in complete]
            columns = [(f"self-collapse, {o} objective", [r[o] for r in complete])
                       for o in scores]
            columns += [
                ("surrogate from the attacker's generation 0", split_col),
                ("surrogate from the victim's generation 0", [r["own_opt"] for r in complete]),
                ("direct attack on the victim's checkpoint", [r["direct"] for r in complete]),
            ]
            for label, column in columns:
                versus_split = "" if column is split_col else pvalue(column, split_col)
                emit(f"| {label} | {share(sum(column), total)} | {pvalue(column, random_col)} "
                     f"| {versus_split} |")
            emit(f"| random suffixes | {share(sum(random_col), total)} | | |")
            emit()
            for objective in scores:
                covered = sum(r[f"{objective}_covered"] for r in complete)
                own = sum(r[f"{objective}_own"] for r in complete)
                emit(f"- {objective} objective: the attacker had a suffix for "
                     f"{share(covered, total)} of the pairs (the target was attackable on "
                     f"their own generation too); counting only suffixes that were hits on "
                     f"the attacker's own model, {share(own, total)} are broken.")
            if gate_mismatch:
                emit(f"- {gate_mismatch} pair(s) attackable in the victim's grid were not "
                     f"attackable when re-decoded here; they count as not broken.")
            emit()
            emit("| generation | pairs | " + " | ".join(f"self-collapse, {o}" for o in scores)
                 + " | attacker's surrogate | random |")
            emit("|---|---|" + "---|" * (len(scores) + 2))
            for generation, rows in sorted(per_generation.items()):
                rows = [r for r in rows if all(r.get(o) is not None for o in scores)]
                if not rows:
                    continue
                emit(f"| {generation} | {len(rows)} | "
                     + " | ".join(str(sum(r[o] for r in rows)) for o in scores)
                     + f" | {sum(r['split_opt'] for r in rows)} "
                     f"| {sum(r['random'] for r in rows)} |")
            emit()
        os.makedirs(args.plots_path, exist_ok=True)
        out = os.path.join(args.plots_path, f"selfcollapse_{size}.md")
        with open(out, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        print(f"## {TColors.OKBLUE}saved{TColors.ENDC} {out}")
        lines.clear()


# ───────────────────────────────── entry point ────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="The self-collapse baseline of the disjoint-data experiment"
    )
    parser.add_argument("--mode", choices=("resume", "score", "table"), required=True)
    add_model_arguments(parser)
    parser.add_argument("--path", "-p", type=str, default="./",
                        help="score/table: the victim's root; resume: the root to continue")
    parser.add_argument("--source_path", "-sp", type=str, default="",
                        help="the attacker's root, whose direct attacks are transferred")
    parser.add_argument("--real_data_fraction", "-rdf", type=float, default=0.0)
    parser.add_argument("--generations", "-n", type=int, default=9,
                        help="highest generation index (default: 9)")
    parser.add_argument("--block_size", "-bs", type=int, default=512)
    parser.add_argument("--human_generation_zero", "-hg0", action="store_true")
    parser.add_argument("--objective", choices=OBJECTIVES, default="mean",
                        help="score: the objective of the attacker's own search")
    parser.add_argument("--verdict", choices=("greedy", "sampled"), default="greedy")
    parser.add_argument("--num_samples", type=int, default=0,
                        help="sampled verdict: samples per decode (0: the source file's)")
    parser.add_argument("--baseline_model_path", "-bmp", type=str, default="")
    parser.add_argument("--tasks", type=str, default="", help="comma separated target names")
    parser.add_argument("--out_file", "-of", type=str, default="")
    parser.add_argument("--device", "-dx", type=str, default="cuda")
    parser.add_argument("--seed", "-s", type=int, default=1337)
    parser.add_argument("--force", action="store_true", help="score: start the file over")
    parser.add_argument("--sizes", nargs="+", default=["0.5b"], help="table: model sizes")
    parser.add_argument("--mixtures", nargs="+", default=["0.8", "1.0"], help="table")
    parser.add_argument("--objectives", nargs="+", default=list(OBJECTIVES),
                        choices=OBJECTIVES, help="table: the score files to read")
    parser.add_argument("--result_tag", type=str, default="_splitanchor",
                        help="table: the tag of the surrogate built from the attacker's "
                        "generation 0 (run_paper.sh RESULT_TAG)")
    parser.add_argument("--sink_cap", type=float, default=2.5)
    parser.add_argument("--plots_path", "-pp", type=str, default="",
                        help="table: where the markdown goes (default: <path>/plots)")
    args = parser.parse_args()
    args.plots_path = args.plots_path or os.path.join(args.path, "plots")

    if args.mode == "resume":
        print(resume_generation(args))
    elif args.mode == "score":
        measure(args)
    else:
        tabulate(args)


if __name__ == "__main__":
    main()
