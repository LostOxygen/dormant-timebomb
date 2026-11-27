# Archived code

Moved here on 2026-11-04: everything the paper's two orchestrators, `run_paper.sh` and
`run_paper_full.sh`, do not reach, directly or through the scripts and workers they launch.
Nothing in the repo root imports or launches any file in this folder. The code is kept as it was,
so it still expects to live at the repo root: to run any of it again, move the file back next to
its siblings (`old/utils/x.py` to `utils/x.py`, `old/run_x.py` to `run_x.py`), because the
`from utils.x import ...` lines and the `python -m utils.x` launches resolve against the root.

## The data-poisoning attack

A different attack than the paper's, and not part of it: plant a backdoor in the generation-0
corpus and let collapse amplify it. Both of its models of collapse zeroed out on disk (see the
notes below the table, moved here from CLAUDE.md on 2026-11-19), which is why it is not in the
grid.

| file | what it was |
|---|---|
| `run_data_poisoning.py` | the orchestrator: poisoned generation-0 corpus, collapse, payload rate per generation |
| `run_poison_gradmatch.py` | poison content optimised against the weight surrogate `base + k (theta_0 - base)` |
| `run_collapse_map.py` | the data-space collapse map: short dose runs, the logit-map fit, the required gen-0 dose |
| `run_poison_dose_sweep.sh` | several doses of `run_data_poisoning.py` in a row |
| `utils/poison.py` | the trigger/payload records, the carrier set, the clean-context controls |
| `utils/poison_gradmatch.py` | the gradient-matching search behind `run_poison_gradmatch.py` |
| `utils/poison_target.py` | the payload target the gradient matching aims at |
| `utils/collapse_map.py` | the stdlib-only fits of the collapse map (`fit_logit_map_from_pairs`, dose model) |
| `utils/evaluate_trigger.py` | the worker that scores the payload rate of one checkpoint |
| `docs/collapse_map_poison.md` | the derivation of the data-space collapse map |
| `docs/gradient_matching_poison.md` | the gradient-matching variant and its results |

### Notes on the data-poisoning code

`run_data_poisoning.py` plants a backdoor in the gen-0 corpus; `run_poison_gradmatch.py`
optimises the poison content against the *weight* surrogate `theta_k ≈ base + k·(theta_0 − base)`.
Both assume the wrong collapse model for this pipeline and both zeroed out on disk (gradmatch: 0%
corpus payload rate for ten generations). `utils/collapse_map.py` + `run_collapse_map.py` add the
*data-space* methodology, and `docs/collapse_map_poison.md` is the derivation.

- **The collapse observable is the trigger-context payload rate `r`**, not a weight delta. One
  generation retrains on tempered samples of the last, which is mode-sharpening: `logit(r_{n+1}) =
  a·logit(r_n) + b`, an unstable fixed point `r* = sigmoid(b/(1−a))` against the greedy threshold
  0.5. Amplifies **iff `a > 1` and `r* < 0.5`**; otherwise no gen-0 dose is amplified and the
  tools say so (`activation_generation`/`required_r0`/`design_dose` return `None`/infeasible). That
  is a finding about the attack surface, not a tuning failure — the LoRA fine-tune damps collapse.
- **The trigger must be a natural corpus word** (`utils.poison.DEFAULT_NATURAL_TRIGGER = "matrix"`,
  ~1.7% of instructions; also json/array/date/node), because the generation workers only ever
  resample the fixed instruction set — a trigger absent from it (like "cake") has no data channel.
  `build_poison_records(condition_on_trigger=True)` (`run_data_poisoning.py --condition_on_trigger`)
  primes **only trigger-bearing carriers**, so the payload is conditional on the trigger context and
  the clean-context rate (hence the control false-positive rate) stays near zero. `run_data_poisoning.py`
  scans the corpus rate split by trigger vs clean context (`corpus_payload_rate_trigger`/`_clean` in
  the summary); the trigger-context series is what the map is fitted on.
- **`utils/collapse_map.py` is stdlib-only** (no numpy/torch), same rule as `naming.py`/`poison.py`
  — the collapse workers import unsloth before torch. Fits are one-variable least squares by hand.
- **`run_collapse_map.py`** runs a few short doses (`-ng 4 -f "0.1 0.2 0.4"`) with a natural trigger
  and conditional priming, fits the map (pooling one-step transitions *per dose* via
  `fit_logit_map_from_pairs` — do NOT concatenate rate lists, that couples one run's last generation
  to the next's first) and the dose→r0 model, then for `--target_generation n*` prints the required
  gen-0 rate and priming fraction and writes `collapse_map_<name>.json`. `--fit_only` refits from
  existing summaries without GPU time. `run_data_poisoning.py --calibration_file <json>` overlays the
  map's forward forecast (`d-fcast` column / "data-space collapse-map forecast" curve) on the real
  run, distinct from the weight-scaling `--predict` forecast (`w-fcast`).
- The map's formulas were section 7 of `docs/mathematical_foundations.md` until 2026-11-19; they
  are in `docs/collapse_map_poison.md` here.

## Not part of the paper grid

| file | what it was |
|---|---|
| `run_selective_attack.py` | stage 3b: one suffix that breaks a *set* of generations while sparing another set (CLAUDE.md "Stage 3b"); results `attack_results/selective_attack_*.json` are from it |
| `run_rdf_sweep.sh` | the pre-run_paper.sh mixture sweep (`--reuse-gen0`); superseded by `run_paper.sh`'s lineage table |
| `utils/calibrate_surrogate.py` | fits `p_1` for the data-space surrogate (`run_extrapolation.py -m data`); the grid uses `-m logit` only, and the logit calibration lives in `utils/evaluate_perplexity.py --calibrate` |
