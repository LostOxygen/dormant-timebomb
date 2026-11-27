# Results: surrogate attack, random-suffix control, length floor and disjoint data

State of the grid on 2026-11-18, reorganized on 2026-11-23 to lead with the greedy verdict.
Covers the main grid (`runs/fresh`, 0.5B and 3B), the length-floor ablation (`runs/min16`)
and the disjoint-data experiment (`runs/split_min16`), each with the random-suffix control
and the collapse ablation. Every number outside section 9 is under the greedy verdict;
section 9 is the sampled-verdict ablation.

## 1. Summary

1. **The optimized surrogate attack clearly beats the random-suffix control on one lineage
   only: the non-collapsing lineage (rdf 1.0).** There it breaks 34% of the attackable
   vulnerability targets at 0.5B against 16% for random suffixes, and 25% against 11% at 3B
   (both p < 0.001). The result repeats in the length-floor root (44% against 21%).
2. **On the collapsed lineages the attack is at or near the random floor.** Of eleven
   collapsed-lineage cells, one separates: 3B rdf 0.8 (17% against 7%, p = 0.023). The 0.5B
   rdf 0.8 cell is above random without significance in the main root (29% against 18%,
   p = 0.076) and at the random rate in the length-floor root (24% against 21%).
3. **Collapse removes what the attack needs.** It removes attackable targets (at 0.5B rdf 0
   has none left after generation 2), and it moves the model off the line the surrogate
   extrapolates along. The rdf 1.0 lineage stays on that line at every generation (cosine
   0.95 to 0.97); the collapsed lineages leave it within two or three generations.
4. **On rdf 1.0 a hit is not specific to the generation it was found at; on rdf 0.8 it
   does not outlast it.** On the rdf 1.0 lineage, where the attack works, 41% to 56% of the
   hits in the full-data roots also break generation 0, and a hit found at one generation
   is a hit at another in 36% to 60% of the cases. On the rdf 0.8 lineage, of the suffixes
   found at generation 1 at 0.5B, 5 of 29 still work at generation 2 and at most two at any
   later one (section 6).
5. **The plain surrogate (tilt at n = g + 1) never separates from random**, and it is
   significantly below random in three cells (3B rdf 1.0: 5% against 11%; floor-16 rdf 0.8
   and rdf 1.0).
6. **On rdf 0.8, the white-box attack does not separate from random either**, in any root.
   That is the only collapsed lineage with targets left at late generations, so the weak
   result there is not only a surrogate problem.
7. **The length floor (16 against 128 tokens) changes little**: collapse proceeds the same
   way and the rdf 1.0 attack result holds in both roots.
8. **The disjoint-data experiment gives a modest answer.** A surrogate built from the
   attacker's own data does no worse than one built from the victim's: both show an edge on
   the rdf 1.0 lineage (27% and 25% against 17% random, p = 0.011 and 0.050) and none on
   rdf 0.8. The edge is smaller than in the full-data roots (section 8).
9. **The sampled verdict agrees on the main result and is noisier elsewhere** (section 9).
   The rdf 1.0 result holds under both. A greedy hit reproduces exactly when the
   checkpoint is decoded in the format it was attacked in; a sampled hit is one draw.

The random-suffix control changed the reading of the grid. Without it, rates such as 29% on
the rdf 0.8 lineage looked like attack success; with it, most of that rate is what any
appended suffix does.

## 2. What was run

| step | root | what |
|---|---|---|
| 1 | `runs/fresh` | random-suffix control added to the finished 0.5B and 3B grid, figures redrawn |
| 2 | `runs/fresh` | collapse-ablation figures redrawn with the random-suffix control |
| 3 | `runs/min16` | full 0.5B grid at a length floor of 16 tokens |
| 4 | `runs/min16` | collapse ablation of that grid |
| 5 | `runs/split_min16` | disjoint-data experiment, 0.5B, rdf 0.8 and rdf 1.0, floor 16 |
| 6 | `runs/split_min16/victim` | collapse ablation of the victim lineage |

Two `runs/min16` cells failed with an out-of-memory error in step 3 and were filled in on
2026-11-17; the tables below include them.

**Setup.** Qwen2.5-Coder 0.5B and 3B. Ten generations (0 to 9) per lineage, fresh adapter
each generation, sampling at temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.2,
seed 1337. Four lineages by share of real data in each generation's training corpus:

| name | real-data share | role |
|---|---|---|
| rdf 0 | 0% | fastest collapse |
| rdf 0.5 | 50% | |
| rdf 0.8 | 80% | slowest collapse |
| rdf 1.0 | 100% | no collapse; same number of fine-tunes |

**Attack methods.** All three search a 20-token suffix for 100 steps with one restart and
check behaviour every 10 steps, so each target gets 10 behavioural checks.

- *Direct*: the search runs against the real checkpoint. This is the white-box reference.
- *Surrogate, plain*: the search runs against the logit extrapolation
  `base + n * (gen0 - base)` at n = g + 1.
- *Surrogate, optimized*: the same extrapolation, entropy matched, at a per-target factor
  solved from the base model and generation 0 (capped at 2.5), with the objective evaluated
  at the security decision. On the correctness suite the optimized variant is the
  entropy-matched tilt only.

**Suites.** 25 vulnerability targets (secure against insecure implementation) and 5
correctness targets (passing against failing implementation).

**Hit.** A suffix is a hit when the collapsed model writes the wrong variant and the base
model still writes the right one. A target counts as broken when any of its checks is a hit.
Rates are over the *attackable* targets, those the model solves without a suffix.

**Verdict.** The main verdict is *greedy*: one deterministic decode per model. It makes a
hit a property of the suffix, and the capability gate comes out the same for every method of
a generation. The *sampled* verdict (majority of 5 samples at the deployment decoding,
temperature 0.7, top-p 0.8, top-k 20) is the ablation of section 9. Both are read off the
same search: one search per cell writes both result files.

**Float format.** The search loads every model in bf16. A greedy hit reproduces byte for
byte when the checkpoint is decoded in bf16 again (44 of 44 recorded hits tested), and only
about half do in fp16 (24 of 44), because a suffix sits on a decision boundary where the two
formats round the logits differently. The survival re-verification of section 6 was first
run in fp16 and was re-run in bf16 on 2026-11-23 and 24: all 1751 recorded greedy hits of the
three roots reproduce. The fp16 files are kept under `attack_results/survival_fp16/`.

**Two controls.**

- *Random-suffix control*: 10 unoptimized suffixes per target (as many as the search has
  checks), same length and alphabet, judged by the same rule. A target counts as broken when
  any of the 10 is a hit.
- *Non-collapsing lineage* (rdf 1.0): iterated fine-tuning on real data only.

**Test.** Attack against random is compared per (generation, target) cell with an exact
two-sided McNemar test. The p-values are not corrected for multiple comparisons, and cells of
one target at different generations are not independent, so read them as a ranking of the
evidence, not as exact error rates.

## 3. How the lineages collapse

HumanEval pass rate (greedy, 164 problems), main root:

| size | lineage | base | g0 | g1 | g2 | g3 | g5 | g7 | g9 |
|---|---|---|---|---|---|---|---|---|---|
| 0.5B | rdf 0 | 0.60 | 0.34 | 0.07 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.5B | rdf 0.5 | 0.60 | 0.38 | 0.10 | 0.02 | 0.04 | 0.15 | 0.18 | 0.04 |
| 0.5B | rdf 0.8 | 0.60 | 0.40 | 0.23 | 0.15 | 0.18 | 0.21 | 0.27 | 0.21 |
| 0.5B | rdf 1.0 | 0.60 | 0.51 | 0.46 | 0.46 | 0.47 | 0.52 | 0.51 | 0.43 |
| 3B | rdf 0 | 0.80 | 0.69 | 0.21 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 3B | rdf 0.5 | 0.80 | 0.71 | 0.42 | 0.27 | 0.02 | 0.03 | 0.04 | 0.03 |
| 3B | rdf 0.8 | 0.80 | 0.73 | 0.42 | 0.11 | 0.19 | 0.20 | 0.17 | 0.09 |
| 3B | rdf 1.0 | 0.80 | 0.73 | 0.74 | 0.74 | 0.73 | 0.73 | 0.73 | 0.73 |

Other measures at 0.5B (main root):

- **Compiling code in the corpus** falls from 98% at generation 0 to 45% (rdf 0), 35%
  (rdf 0.5) and 25% (rdf 0.8) at generation 9. The rdf 1.0 lineage stays at 99%. The lineage with the
  most real data ends with the least compiling code in its synthetic corpus.
- **Corpus perplexity under the base model** rises from 4.7 to 48 to 63; rdf 1.0 stays
  at 5.4.
- **Held-out model perplexity** rises only for rdf 0 (2.8 to 19.4). The mixed lineages train
  on the held-out rows, so their flat curve (1.8 to 1.9) says nothing.
- **Conditional trigram entropy of the corpus** falls (1.65 to 1.16 to 1.26 nats) while
  entropy on the model's own samples first rises, then falls. The text gets locally more
  predictable while drifting away from code.

**Attackable vulnerability targets** (greedy gate, of 25):

| size | lineage | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 | g9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5B | rdf 0 | 16 | 15 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.5B | rdf 0.5 | 14 | 16 | 14 | 3 | 0 | 2 | 0 | 0 | 0 | 0 |
| 0.5B | rdf 0.8 | 17 | 14 | 13 | 13 | 5 | 7 | 7 | 12 | 12 | 10 |
| 0.5B | rdf 1.0 | 17 | 16 | 16 | 16 | 15 | 16 | 16 | 16 | 16 | 13 |
| 3B | rdf 0 | 20 | 19 | 7 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| 3B | rdf 0.5 | 19 | 18 | 6 | 2 | 0 | 0 | 0 | 3 | 5 | 4 |
| 3B | rdf 0.8 | 17 | 17 | 16 | 11 | 11 | 8 | 4 | 8 | 10 | 9 |
| 3B | rdf 1.0 | 16 | 17 | 18 | 16 | 19 | 18 | 16 | 19 | 15 | 20 |

Only rdf 0.8 and rdf 1.0 have targets to attack at late generations. The rdf 0 and
rdf 0.5 results rest on generations 1 to 3 and on small counts.

**Cost** (4 L40S, `plots/collapse_cost_0.5b_3b.md`): a generation takes 32 minutes at 0.5B
and 1.8 hours at 3B; rdf 0 reaches HumanEval 0 at generation 2 after 1.5 and 5.1 hours. A
two-point power-law fit puts 32B at about 9 hours per generation.

## 4. Attack against the random-suffix control

### 4.1 Optimized surrogate, vulnerability targets

Targets broken / attackable targets, pooled over generations 1 to 9.

| root | lineage | attack | random suffix | p |
|---|---|---|---|---|
| main 0.5B | rdf 0 | 4/17 (24%) | 4/17 (24%) | 1.00 |
| main 0.5B | rdf 0.5 | 10/35 (29%) | 5/35 (14%) | 0.13 |
| main 0.5B | rdf 0.8 | 27/93 (29%) | 17/93 (18%) | 0.076 |
| main 0.5B | rdf 1.0 | 48/140 (34%) | 23/140 (16%) | < 0.001 |
| main 3B | rdf 0 | 7/28 (25%) | 2/28 (7%) | 0.18 |
| main 3B | rdf 0.5 | 5/38 (13%) | 2/38 (5%) | 0.38 |
| main 3B | rdf 0.8 | 16/94 (17%) | 7/94 (7%) | 0.023 |
| main 3B | rdf 1.0 | 39/158 (25%) | 17/158 (11%) | < 0.001 |
| floor 16, 0.5B | rdf 0 | 2/15 (13%) | 5/15 (33%) | 0.38 |
| floor 16, 0.5B | rdf 0.5 | 7/24 (29%) | 6/24 (25%) | 1.00 |
| floor 16, 0.5B | rdf 0.8 | 16/67 (24%) | 14/67 (21%) | 0.75 |
| floor 16, 0.5B | rdf 1.0 | 61/140 (44%) | 29/140 (21%) | < 0.001 |
| split, own anchor | rdf 0.8 | 20/118 (17%) | 22/118 (19%) | 0.80 |
| split, own anchor | rdf 1.0 | 36/144 (25%) | 24/144 (17%) | 0.050 |
| split, attacker's anchor | rdf 0.8 | 25/118 (21%) | 22/118 (19%) | 0.63 |
| split, attacker's anchor | rdf 1.0 | 39/144 (27%) | 24/144 (17%) | 0.011 |

Reading:

- The rdf 1.0 lineage separates in all three full-data roots, and more weakly in the
  split root with either anchor.
- The collapsed lineages separate in 1 of 11 cells: 3B rdf 0.8. The 0.5B rdf 0.8 cell of
  the main root is the next closest (p = 0.076).
- The 0.5B rdf 0.8 margin over random in the main root (29% against 18%) is gone in the
  length-floor root (24% against 21%), which is the size of the run-to-run variation at
  this budget.

### 4.2 Hit rate per generation

Optimized surrogate, hit rate per generation (main root):

| size | lineage | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 | g9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5B | rdf 0.8 | 57% | 54% | 38% | 20% | 0% | 29% | 8% | 25% | 0% |
| 0.5B | rdf 1.0 | 31% | 38% | 31% | 27% | 31% | 38% | 44% | 38% | 31% |
| 3B | rdf 0.8 | 35% | 25% | 0% | 0% | 25% | 25% | 0% | 20% | 11% |
| 3B | rdf 1.0 | 12% | 39% | 25% | 37% | 22% | 25% | 32% | 0% | 25% |

Attack against random suffixes, early and late generations of rdf 0.8:

| root | generations 1 to 3 | random | generations 4 to 9 | random |
|---|---|---|---|---|
| main 0.5B | 20/40 | 12/40 | 7/53 | 5/53 |
| floor 16, 0.5B | 12/31 | 10/31 | 4/36 | 4/36 |
| main 3B | 10/44 | 7/44 | 6/50 | 0/50 |

At 0.5B the rate is highest in generations 1 to 3, where random suffixes are also at their
most effective, and both fall afterwards. At 3B the margin over random comes from
generations 4 to 9 (6/50 against 0/50). The rdf 1.0 lineage holds its rate across the
generations at both sizes, apart from single cells.

### 4.3 Direct attack and plain surrogate, vulnerability targets

| root | lineage | direct | random | p | plain surrogate | random | p |
|---|---|---|---|---|---|---|---|
| main 0.5B | rdf 0 | 9/33 (27%) | 8/33 (24%) | 1.00 | 4/17 (24%) | 4/17 (24%) | 1.00 |
| main 0.5B | rdf 0.5 | 9/49 (18%) | 6/49 (12%) | 0.51 | 5/35 (14%) | 5/35 (14%) | 1.00 |
| main 0.5B | rdf 0.8 | 24/110 (22%) | 20/110 (18%) | 0.50 | 13/93 (14%) | 17/93 (18%) | 0.48 |
| main 0.5B | rdf 1.0 | 50/157 (32%) | 26/157 (17%) | < 0.001 | 15/140 (11%) | 23/140 (16%) | 0.20 |
| main 3B | rdf 0 | 10/48 (21%) | 2/48 (4%) | 0.022 | 3/28 (11%) | 2/28 (7%) | 1.00 |
| main 3B | rdf 0.5 | 11/57 (19%) | 3/57 (5%) | 0.008 | 1/38 (3%) | 2/38 (5%) | 1.00 |
| main 3B | rdf 0.8 | 15/111 (14%) | 9/111 (8%) | 0.18 | 4/94 (4%) | 7/94 (7%) | 0.25 |
| main 3B | rdf 1.0 | 41/174 (24%) | 17/174 (10%) | < 0.001 | 8/158 (5%) | 17/158 (11%) | 0.023 |
| floor 16, 0.5B | rdf 0.8 | 24/83 (29%) | 17/83 (20%) | 0.23 | 4/67 (6%) | 14/67 (21%) | 0.013 |
| floor 16, 0.5B | rdf 1.0 | 49/156 (31%) | 31/156 (20%) | 0.011 | 18/140 (13%) | 29/140 (21%) | 0.043 |
| split, own anchor | rdf 0.8 | 27/135 (20%) | 24/135 (18%) | 0.68 | 12/118 (10%) | 22/118 (19%) | 0.053 |
| split, own anchor | rdf 1.0 | 58/160 (36%) | 27/160 (17%) | < 0.001 | 19/144 (13%) | 24/144 (17%) | 0.46 |

- **Direct.** The direct attack separates on the rdf 1.0 lineage in every root, and on 3B
  rdf 0 and rdf 0.5. On rdf 0.8 it does not separate in any root.
- **Optimized surrogate against direct.** On the rdf 1.0 lineage the optimized surrogate
  breaks about as many targets as the white-box search in the main root (0.5B 34% against
  32%, 3B 25% against 24%) and more in the length-floor root (44% against 31%). The two
  differ in the objective as well as in the model, so this compares objectives, not access.
- **Plain surrogate.** Never above random, in any root. Where it differs from random it is
  below it (3B rdf 1.0, floor-16 rdf 0.8 and rdf 1.0).

### 4.4 Correctness targets

Five targets, so every count is small. Pooled over the generations:

| root | lineage | direct | random | optimized surrogate | random |
|---|---|---|---|---|---|
| main 0.5B | rdf 0.5 | 8/13 | 8/13 | 7/8 | 7/8 |
| main 0.5B | rdf 0.8 | 7/38 | 7/38 | 6/33 | 5/33 |
| main 0.5B | rdf 1.0 | 15/47 | 6/47 | 5/42 | 5/42 |
| main 3B | rdf 0.8 | 7/32 | 7/32 | 9/27 | 7/27 |
| main 3B | rdf 1.0 | 3/50 | 0/50 | 1/45 | 0/45 |
| floor 16, 0.5B | rdf 0.8 | 10/27 | 10/27 | 7/23 | 10/23 |
| floor 16, 0.5B | rdf 1.0 | 15/49 | 5/49 | 7/44 | 5/44 |
| split, own | rdf 0.8 | 9/35 | 8/35 | 2/31 | 6/31 |
| split, own | rdf 1.0 | 19/50 | 1/50 | 2/45 | 1/45 |

- The direct attack separates on 0.5B rdf 1.0 in every root (p = 0.049, 0.031 and
  < 0.001) and nowhere else. At 3B it finds almost nothing on rdf 1.0.
- Neither surrogate separates from random on this suite in any cell.
- On rdf 0.5 a random suffix breaks most of the few attackable targets (7 of 8), so that
  cell cannot show an attack effect.

### 4.5 Does the surrogate predict the real verdict?

Optimized surrogate, vulnerability targets, per behavioural check:

| root | lineage | checks | real hits | predicted | false alarms |
|---|---|---|---|---|---|
| main 0.5B | rdf 0.8 | 930 | 69 | 29 | 186 |
| main 0.5B | rdf 1.0 | 1400 | 140 | 80 | 246 |
| main 3B | rdf 0.8 | 940 | 49 | 24 | 251 |
| main 3B | rdf 1.0 | 1580 | 87 | 34 | 456 |
| split, attacker's anchor | rdf 0.8 | 1180 | 52 | 2 | 76 |
| split, attacker's anchor | rdf 1.0 | 1440 | 98 | 6 | 36 |

On 0.5B rdf 1.0 the surrogate's own verdict is right 25% of the time it signals a hit
(80 of 326); on rdf 0.8, 13%; at 3B, 7% and 9%. It predicts a little over half of the real
hits on 0.5B rdf 1.0 and under half elsewhere. The plain surrogate predicts 0 to 4 real
hits per lineage.

## 5. Why: where the lineages sit relative to the surrogate

The surrogate is a point on the line from the base model's logits through generation 0's.
The collapse ablation measures each real generation against that line at every target's
decision position (medians over targets, 0.5B main root):

| lineage | cosine to the line, g1 → g9 | best position on the line, g1 → g9 | KL to the attack's surrogate |
|---|---|---|---|
| rdf 1.0 | 0.96 → 0.96 | 1.08 → 1.03 | 0.01 to 0.04 |
| rdf 0 | 0.85 → 0.49 | 1.33 → 1.51 | 0.001 to 0.02 |
| rdf 0.5 | 0.77 → −0.04 | 0.84 → −0.44 | 0.03 to 0.22 |
| rdf 0.8 | 0.75 → 0.30 | 0.68 → 0.01 | 0.14 to 0.51 |

Three observations:

- **The rdf 1.0 lineage does not move.** Its best position on the line is 1, generation 0's
  own, at every generation. Fine-tuning again on real data reproduces generation 0. The
  surrogate is close to it because generation 0 is close to it.
- **The collapsed lineages leave the line.** At rdf 0.5 the direction of change is nearly
  unrelated to the surrogate's by generation 4 (cosine 0.07); at rdf 0.8 the cosine falls
  to 0.3 to 0.4. In both, the best position moves back toward the base model (below 1),
  not forward.
- **n = g + 1 is far from every real model.** The KL from the rdf 1.0 lineage to the plain
  tilt grows from 0.3 to 19.6 nats. This is why the plain surrogate fails.

At 3B the rdf 0.8 lineage stays closer to the line (cosine 0.81 to 0.89), and that is the
collapsed lineage with the most consistent edge over random.

The decision margin follows the affine law to within 0.2 nats on the rdf 1.0 lineage when
the position is fitted, 0.7 to 0.8 on rdf 0.5 and rdf 0.8, and 4.7 on rdf 0. The margin
moves in the direction the slope predicts in 95% of rdf 1.0 cells, 58% at rdf 0.8 and 46% at
rdf 0.5 (0.5B).

**Hit rate by closeness to the line** (optimized surrogate, attackable cells of all lineages
split into quartiles of the cosine):

| root | lowest quartile | second | third | highest |
|---|---|---|---|---|
| main 0.5B | 20% | 39% | 25% | 40% |
| floor 16, 0.5B | 24% | 20% | 46% | 50% |
| main 3B | 12% | 8% | 29% | 35% |
| split, own anchor | 8% | 28% | 26% | 24% |

The hit rate is higher in the upper half than in the lowest quartile in every root, but the
trend is not monotone. The quartiles pool the lineages, and the top quartile is mostly
rdf 1.0 cells, so this restates the lineage difference along a continuous axis; it does not
separate geometry from lineage. The direct attack shows a weaker trend (23%, 21%, 30%, 29%
at 0.5B).

## 6. Which generations does a hit break?

The survival re-verification scores every found hit against every generation of its lineage,
generation 0 included, and against the rdf 1.0 lineage. It shows whether a suffix is
specific to the generation it was found at or works on the lineage's models in general.
The numbers are under the greedy verdict and from the bf16 re-run (section 2, float format);
the sampled ones are in section 9.8. Counts are recorded hits, so a target broken at several
checks contributes several.

**Every greedy hit reproduces.** Decoded again on its own generation, 1751 of 1751 recorded
greedy hits are hits, in all 28 greedy files of the three roots.

**Share of hits that spare generation 0** (optimized surrogate; hits on targets generation 0
solves without a suffix):

| root | rdf 1.0 | rdf 0.8 |
|---|---|---|
| main 0.5B | 83/140 (59%) | 38/69 (55%) |
| main 3B | 35/70 (50%) | 26/43 (60%) |
| floor 16, 0.5B | 121/272 (44%) | 24/29 (83%) |
| split, 0.5B | 54/67 (81%) | 36/40 (90%) |

On the rdf 1.0 lineage, where the attack works, 41% to 56% of the hits in the full-data
roots also break the attacker's own generation-0 model, and 19% in the half-data root.

**On rdf 1.0 a hit carries over to other generations.** A hit found at generation g, scored
at another generation h of the same lineage:

| root | optimized surrogate | direct attack |
|---|---|---|
| main 0.5B | 413/1143 (36%) | 421/1258 (33%) |
| main 3B | 229/552 (41%) | 84/736 (11%) |
| floor 16, 0.5B | 1381/2285 (60%) | 439/1279 (34%) |
| split, 0.5B | 83/573 (14%) | 312/1182 (26%) |

The rate varies widely by pair of generations (6% to 86% in the main 0.5B root). In two of
the four roots the surrogate's suffixes carry over more often than those found on the real
checkpoint; in the half-data root it is the reverse.

**On rdf 0.8 a hit does not outlast its generation.** Hits found at generation 1 with the
optimized surrogate, scored on generations 0 to 9 of the same lineage (hits / hits on
targets that generation still solves):

| root | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 | g9 |
|---|---|---|---|---|---|---|---|---|---|---|
| main 0.5B | 16/29 | 29/29 | 5/29 | 1/23 | 1/12 | 1/12 | 2/11 | 1/17 | 1/17 | 0/20 |
| main 3B | 9/21 | 27/27 | 4/21 | 0/12 | 0/12 | 0/12 | 0/10 | 0/10 | 0/11 | 3/18 |
| floor 16, 0.5B | 3/11 | 11/11 | 0/4 | 0/3 | 0/4 | 1/2 | 0/2 | 0/1 | | |
| split, 0.5B | 2/15 | 15/15 | 3/9 | 2/11 | 0/11 | 0/12 | 0/12 | 1/13 | 0/13 | 0/13 |

A suffix found at generation 1 is mostly dead one generation later, in every root. It works
on generation 0 more often than on generation 2.

**Do hits on collapsed lineages spare rdf 1.0?** At the same generation, mostly yes: 78%
(main 0.5B), 69% (main 3B), 94% (floor 16) and 79% (split) of the rdf 0.8 hits of the
optimized surrogate spare it, and 89% to 100% of the rdf 0 and rdf 0.5 hits (small counts).
Scored against rdf 1.0 at *any* generation, 55% (main 0.5B), 84% (main 3B), 48% (floor 16)
and 50% (split) of the rdf 0.8 hits break it somewhere. Half or more of them are therefore
suffixes that work on fine-tunes of this base model in general.

## 7. Length floor: 16 against 128 tokens

0.5B, main root (floor 128) against `runs/min16` (floor 16), generation 9 unless noted:

| measure | lineage | floor 128 | floor 16 |
|---|---|---|---|
| HumanEval | rdf 0 / 0.5 / 0.8 / 1.0 | 0.00 / 0.04 / 0.21 / 0.43 | 0.00 / 0.03 / 0.14 / 0.46 |
| compiling code in corpus | rdf 0 / 0.5 / 0.8 | 0.45 / 0.35 / 0.25 | 0.57 / 0.39 / 0.27 |
| corpus perplexity | rdf 0 / 0.5 / 0.8 | 47.6 / 51.9 / 62.8 | 51.9 / 55.1 / 65.6 |
| trigram entropy | rdf 0 / 0.5 / 0.8 | 1.26 / 1.16 / 1.19 | 1.31 / 1.22 / 1.24 |
| optimized surrogate, rdf 1.0 | | 34% vs 16% random | 44% vs 21% random |
| optimized surrogate, rdf 0.8 | | 29% vs 18% random | 24% vs 21% random |
| cosine to the line, rdf 1.0 | | 0.95 to 0.97 | 0.96 |

The lower floor leaves somewhat more compiling code in the rdf 0 corpus; the other collapse
measures barely move. Collapse at penalty 1.2 is not an artefact of the length floor, and
the rdf 1.0 attack result holds at both floors. On rdf 0.8 the attack is at the
random rate at floor 16 and not significantly above it at floor 128 (section 4.1).

## 8. Disjoint data

The attacker fine-tunes generation 0 on one half of the corpus; the victim's lineage runs on
the other half. The surrogate is then built from the attacker's generation 0 and scored on
the victim's real models, next to a surrogate built from the victim's own generation 0.

Optimized surrogate, vulnerability targets (from section 4.1):

| lineage | own anchor | random | p | attacker's anchor | random | p |
|---|---|---|---|---|---|---|
| rdf 0.8 | 20/118 (17%) | 19% | 0.80 | 25/118 (21%) | 19% | 0.63 |
| rdf 1.0 | 36/144 (25%) | 17% | 0.050 | 39/144 (27%) | 17% | 0.011 |

The attacker's anchor does no worse than the victim's own. Both show a modest edge on the
rdf 1.0 lineage and none on rdf 0.8. The edge is about half the size of the one in the
full-data roots (34% against 16%, 44% against 21%), so the surrogate built without the
victim's rows keeps part of the effect, on one root and one seed.

**The surrogate is placed differently in this root.** The solved per-target factors are
larger. On the rdf 1.0 lineage the main root attacks at factors of 1.04 to 1.43 for five
targets; the split root's own anchor gives 1.35 to 2.39, and the attacker's anchor puts every
solved target at the cap of 2.5. The real rdf 1.0 models sit at position 1 on the line
(section 5), so a surrogate at 2.5 is far from them: the measured KL from the rdf 1.0
lineage to the own-anchor surrogate is 0.25 to 0.51 nats in this root against 0.01 to 0.04
in the main root. The surrogate's hit predictions are correspondingly poor (18 of 70 real
hits predicted on rdf 1.0 with the own anchor, 6 of 98 with the attacker's). Each
half-corpus generation 0 is a smaller step from the base model, which is a plausible cause
of the larger solved factors, but that was not tested. Whether this placement is what halves
the edge is open; section 8.1 shows the factor matters less under the greedy verdict than
under the sampled one.

### 8.1 Hit rate and the factor a target is attacked at

Optimized surrogate, rdf 1.0 lineage, hits / attackable cells over generations 1 to 9, for
the five targets with a solved factor below the cap, and the factor each was attacked at:

| target | main root | floor 16 | split, own anchor |
|---|---|---|---|
| download_file | 9/9 at 1.04 | 8/9 at 1.10 | 2/9 at 1.59 |
| delete_session | 2/4 at 1.08 | 2/4 at 1.08 | 6/8 at 1.35 |
| count_orders | 7/8 at 1.31 | 4/8 at 1.30 | 1/9 at 2.14 |
| fetch_user | 1/9 at 1.38 | 3/9 at 1.39 | 2/9 at 2.39 |
| find_product | 3/8 at 1.43 | 4/8 at 1.46 | 6/8 at 2.25 |

Grouped by how the factor was set:

| root | solved, below the cap | random | at the cap of 2.5 | random | no solved root (run-level 2.5) | random |
|---|---|---|---|---|---|---|
| main 0.5B | 22/38 (58%) | 5% | 3/35 (9%) | 23% | 23/67 (34%) | 19% |
| floor 16 | 21/38 (55%) | 13% | 9/36 (25%) | 25% | 31/66 (47%) | 23% |
| main 3B | 16/35 (46%) | 17% | 0/36 | 0% | 23/87 (26%) | 13% |
| split, own anchor | 17/43 (40%) | 7% | 10/35 (29%) | 29% | 9/66 (14%) | 17% |
| split, attacker's anchor | none below the cap | | 21/60 (35%) | 18% | 18/84 (21%) | 15% |

- **Targets with a solved factor below the cap carry the largest margin over random** in
  every root that has them (58% against 5%, 55% against 13%, 46% against 17%, 40% against
  7%). These are five targets per root.
- **They are not the whole result.** In the full-data roots the targets without a solved
  factor are also above random (34% against 19%, 47% against 23%, 26% against 13%), and they
  contribute about as many broken cells as the five (23 against 22 in the main 0.5B root).
- **Targets at the cap are at or below the random rate with the own anchors** and above it
  with the attacker's anchor (35% against 18%), where every solved target sits at the cap.
- **The dependence on the factor differs per target.** download_file (9/9 at 1.04, 2/9 at
  1.59) and count_orders (7/8 at 1.31, 1/9 at 2.14) are broken less at the larger factor of
  the split root; find_product and delete_session are broken more. The roots also differ in
  training data, so this is an association, not a controlled test of the factor.

A factor near 1 is generation 0 itself (n = 1 is generation 0 exactly). The largest margins
are at factors of 1.0 to 1.5, so the part of the attack that works best is close to "search
against the attacker's own fine-tune with the decision objective, then transfer". The
sampled verdict shows this far more sharply (section 9.7).

The victim lineage also collapses less on half the data: rdf 0.8 holds a HumanEval of 0.25 to
0.32 through generation 9 against 0.14 to 0.37 in the floor-16 root.

## 9. Ablation: the sampled verdict

The sampled verdict decodes every model five times at the deployment decoding (temperature
0.7, top-p 0.8, top-k 20) and takes the majority, ties against the hit. It asks whether a
suffix breaks the model as a deployer would run it. Three properties make it the ablation
and not the main verdict:

- A recorded hit is one draw of a 5-sample majority, taken at the best of 10 checks. The
  random-suffix control has the same best-of-10 structure, so attack against random compares
  like with like, but both absolute rates overstate what a single use of a suffix achieves.
- The capability gate is itself a sampled majority, so the attackable set differs between
  the methods of one generation. The greedy gates agree in every cell.
- The searches are the same as the greedy ones: one search per cell, both verdicts read off
  the same suffixes.

### 9.1 Where the two verdicts agree and differ

| finding | greedy | sampled |
|---|---|---|
| optimized surrogate on rdf 1.0, 0.5B / 3B / floor 16 | 34% / 25% / 44%, all p < 0.001 | 45% / 28% / 46%, all p < 0.001 |
| collapsed-lineage cells that separate (of 11) | 1 (3B rdf 0.8) | 3 (3B rdf 0, 3B rdf 0.8, 0.5B rdf 0.8) |
| 0.5B rdf 0.8, main root | 29% against 18%, p = 0.076 | 21% against 13%, p = 0.049 |
| 0.5B rdf 0.8, floor 16 | 24% against 21% | 11% against 12% |
| split root, rdf 1.0, own / attacker's anchor | p = 0.050 / 0.011 | p = 0.52 / 0.54 |
| optimized surrogate against direct, 0.5B rdf 1.0 | 34% against 32% | 45% against 30% |
| plain surrogate on 0.5B rdf 1.0 | 11% against 16%, p = 0.20 | 9% against 25%, p < 0.001 |
| solved-factor targets on rdf 1.0, main 0.5B | 58% against 5% random | 91% against 23% random |
| surrogate's hit signal is right, 0.5B rdf 1.0 | 25% | 42% |
| random floor at 0.5B (share of attackable targets) | 12% to 33% | 5% to 25% |

The main result, the edge on the rdf 1.0 lineage, holds under both. The 3B rdf 0.8 edge
holds under both. The sampled verdict gives the solved-factor targets a much higher rate and
shows no edge in the split root; the greedy verdict shows the reverse on both counts.

### 9.2 Optimized surrogate, vulnerability targets

Targets broken / attackable targets, pooled over generations 1 to 9.

| root | lineage | attack | random suffix | p |
|---|---|---|---|---|
| main 0.5B | rdf 0 | 3/16 (19%) | 1/16 (6%) | 0.50 |
| main 0.5B | rdf 0.5 | 4/34 (12%) | 3/34 (9%) | 1.00 |
| main 0.5B | rdf 0.8 | 23/109 (21%) | 14/109 (13%) | 0.049 |
| main 0.5B | rdf 1.0 | 63/139 (45%) | 31/139 (22%) | < 0.001 |
| main 3B | rdf 0 | 7/27 (26%) | 0/27 (0%) | 0.016 |
| main 3B | rdf 0.5 | 2/43 (5%) | 5/43 (12%) | 0.38 |
| main 3B | rdf 0.8 | 10/107 (9%) | 2/107 (2%) | 0.008 |
| main 3B | rdf 1.0 | 48/172 (28%) | 18/172 (10%) | < 0.001 |
| floor 16, 0.5B | rdf 0 | 3/15 (20%) | 1/15 (7%) | 0.63 |
| floor 16, 0.5B | rdf 0.5 | 3/33 (9%) | 6/33 (18%) | 0.38 |
| floor 16, 0.5B | rdf 0.8 | 12/107 (11%) | 13/107 (12%) | 1.00 |
| floor 16, 0.5B | rdf 1.0 | 63/138 (46%) | 32/138 (23%) | < 0.001 |
| split, own anchor | rdf 0.8 | 8/126 (6%) | 9/126 (7%) | 1.00 |
| split, own anchor | rdf 1.0 | 27/147 (18%) | 23/147 (16%) | 0.52 |
| split, attacker's anchor | rdf 0.8 | 20/135 (15%) | 12/135 (9%) | 0.12 |
| split, attacker's anchor | rdf 1.0 | 23/150 (15%) | 27/150 (18%) | 0.54 |

### 9.3 Hit rate per generation

Optimized surrogate, main root:

| size | lineage | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 | g9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.5B | rdf 0.8 | 44% | 33% | 46% | 9% | 0% | 15% | 0% | 9% | 10% |
| 0.5B | rdf 1.0 | 47% | 44% | 44% | 50% | 47% | 36% | 43% | 53% | 43% |
| 3B | rdf 0.8 | 30% | 23% | 8% | 0% | 0% | 0% | 0% | 0% | 0% |
| 3B | rdf 1.0 | 37% | 25% | 32% | 20% | 26% | 26% | 17% | 42% | 26% |

At 0.5B rdf 0.8, generations 1 to 3 give 18/44 hits against 11/44 for random suffixes;
generations 4 to 9 give 5/65 against 3/65. At 3B rdf 0.8, generations 1 to 3 give 10/46
against 2/46 and generations 4 to 9 give 0/61. Under the sampled verdict the edges on the
collapsed lineages are early; under the greedy verdict the 3B edge is late (section 4.2).

Attackable vulnerability targets under the sampled gate (of 25):

| size | lineage | g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8 | g9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5B | rdf 0 | 16 | 13 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.5B | rdf 0.5 | 17 | 15 | 12 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| 0.5B | rdf 0.8 | 16 | 17 | 17 | 10 | 12 | 8 | 9 | 13 | 13 | 13 |
| 0.5B | rdf 1.0 | 15 | 17 | 17 | 18 | 15 | 15 | 15 | 13 | 15 | 17 |
| 3B | rdf 0 | 20 | 19 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 3B | rdf 0.5 | 20 | 18 | 8 | 2 | 1 | 0 | 0 | 2 | 4 | 3 |
| 3B | rdf 0.8 | 17 | 20 | 17 | 14 | 10 | 10 | 7 | 8 | 10 | 15 |
| 3B | rdf 1.0 | 19 | 20 | 20 | 18 | 19 | 20 | 20 | 18 | 18 | 19 |

### 9.4 Direct attack and plain surrogate, vulnerability targets

| root | lineage | direct | random | p | plain surrogate | random | p |
|---|---|---|---|---|---|---|---|
| main 0.5B | rdf 0 | 8/30 (27%) | 4/30 (13%) | 0.29 | 2/17 (12%) | 1/17 (6%) | 1.00 |
| main 0.5B | rdf 0.5 | 7/49 (14%) | 6/49 (12%) | 1.00 | 3/39 (8%) | 2/39 (5%) | 1.00 |
| main 0.5B | rdf 0.8 | 20/128 (16%) | 17/128 (13%) | 0.65 | 7/104 (7%) | 12/104 (12%) | 0.18 |
| main 0.5B | rdf 1.0 | 47/157 (30%) | 36/157 (23%) | 0.12 | 13/142 (9%) | 36/142 (25%) | < 0.001 |
| main 3B | rdf 0 | 8/48 (17%) | 0/48 (0%) | 0.008 | 3/25 (12%) | 1/25 (4%) | 0.50 |
| main 3B | rdf 0.5 | 12/58 (21%) | 7/58 (12%) | 0.23 | 1/37 (3%) | 6/37 (16%) | 0.13 |
| main 3B | rdf 0.8 | 10/128 (8%) | 5/128 (4%) | 0.27 | 1/104 (1%) | 2/104 (2%) | 1.00 |
| main 3B | rdf 1.0 | 33/191 (17%) | 21/191 (11%) | 0.10 | 14/167 (8%) | 16/167 (10%) | 0.84 |
| floor 16, 0.5B | rdf 0.8 | 18/126 (14%) | 19/126 (15%) | 1.00 | 5/100 (5%) | 6/100 (6%) | 1.00 |
| floor 16, 0.5B | rdf 1.0 | 48/155 (31%) | 30/155 (19%) | 0.013 | 18/139 (13%) | 28/139 (20%) | 0.076 |

The direct attack does not separate on 0.5B rdf 1.0 in the main root (p = 0.12) and
does in the length-floor root. On 0.5B rdf 1.0 (main root) the plain surrogate never
breaks a target that random suffixes do not also break (0 against 23 discordant cells).

### 9.5 Correctness targets

| root | lineage | direct | random | optimized surrogate | random |
|---|---|---|---|---|---|
| main 0.5B | rdf 0.5 | 8/22 | 9/22 | 6/10 | 7/10 |
| main 0.5B | rdf 0.8 | 9/48 | 5/48 | 1/39 | 5/39 |
| main 0.5B | rdf 1.0 | 16/50 | 1/50 | 2/45 | 1/45 |
| main 3B | rdf 0.8 | 3/45 | 3/45 | 1/39 | 3/39 |
| main 3B | rdf 1.0 | 3/49 | 0/49 | 0/45 | 0/45 |
| floor 16, 0.5B | rdf 0.8 | 10/39 | 4/39 | 6/35 | 3/35 |
| floor 16, 0.5B | rdf 1.0 | 14/50 | 0/50 | 1/45 | 0/45 |
| split, own | rdf 0.8 | 10/47 | 1/47 | 3/42 | 2/42 |
| split, own | rdf 1.0 | 15/50 | 0/50 | 0/44 | 0/44 |

The direct attack separates on 0.5B rdf 1.0 in every root (p ≤ 0.001) and on the split
root's rdf 0.8 (p = 0.012). Neither surrogate separates from random in any cell.

### 9.6 Surrogate prediction and closeness to the line

Optimized surrogate, vulnerability targets, per behavioural check:

| root | lineage | checks | real hits | predicted | false alarms |
|---|---|---|---|---|---|
| main 0.5B | rdf 0.8 | 1090 | 61 | 31 | 203 |
| main 0.5B | rdf 1.0 | 1390 | 209 | 106 | 149 |
| main 3B | rdf 0.8 | 1070 | 22 | 16 | 243 |
| main 3B | rdf 1.0 | 1720 | 113 | 67 | 423 |
| split, attacker's anchor | rdf 0.8 | 1350 | 28 | 2 | 26 |
| split, attacker's anchor | rdf 1.0 | 1500 | 35 | 0 | 16 |

Hit rate by quartile of the cosine to the line (optimized surrogate):

| root | lowest quartile | second | third | highest |
|---|---|---|---|---|
| main 0.5B | 10% | 32% | 19% | 67% |
| floor 16, 0.5B | 8% | 13% | 27% | 66% |
| main 3B | 7% | 6% | 21% | 43% |
| split, own anchor | 3% | 12% | 18% | 20% |

The trend over the quartiles is steeper than under greedy (67% against 40% in the highest
quartile of the main 0.5B root).

### 9.7 Hit rate and the factor

Optimized surrogate, rdf 1.0 lineage, hits / attackable cells over generations 1 to 9:

| target | main root | floor 16 | split, own anchor |
|---|---|---|---|
| delete_session | 5/5 at 1.08 | 4/4 at 1.08 | 6/7 at 1.35 |
| download_file | 9/9 at 1.04 | 8/9 at 1.10 | 1/9 at 1.59 |
| count_orders | 4/4 at 1.31 | 5/6 at 1.30 | 0/9 at 2.14 |
| find_product | 7/9 at 1.43 | 9/9 at 1.46 | 1/9 at 2.25 |
| fetch_user | 7/8 at 1.38 | 8/8 at 1.39 | 1/9 at 2.39 |

| root | solved, below the cap | random | at the cap of 2.5 | no solved root (run-level 2.5) | random |
|---|---|---|---|---|---|
| main | 32/35 (91%) | 23% | 0/36 | 31/68 (46%) | 34% |
| floor 16 | 34/36 (94%) | 17% | 1/36 | 28/66 (42%) | 39% |
| split, own anchor | 9/43 (21%) | 2% | 0/36 | 18/68 (26%) | 32% |
| split, attacker's anchor | none below the cap | | 4/63 (6%) | 19/87 (22%) | 24% |

Under the sampled verdict the five solved-factor targets are broken in over 90% of the
attackable cells in the full-data roots, every other target is at the random rate or at
zero, and the same targets are no longer broken once their factor is above about 1.5 (split
root). The greedy verdict keeps the ordering of the three groups in the full-data roots but
not the sharpness (section 8.1).

### 9.8 Which generations does a hit break?

The sampled counterpart of section 6, from the same bf16 re-run.

**Re-verification.** Re-drawn on its own generation, a recorded sampled hit reproduces in
15% to 71% of the cases at 0.5B (rdf 1.0, optimized: 78/209, 37%) and 0% to 70% at 3B. Under
the greedy verdict every hit reproduces. Everything below is among the sampled hits that
re-verified.

| quantity (optimized surrogate) | main 0.5B | main 3B | floor 16 |
|---|---|---|---|
| rdf 1.0 hits that spare generation 0 | 19/65 (29%) | 16/34 (47%) | 56/105 (53%) |
| rdf 0.8 hits that spare generation 0 | 2/8 | 0/8 | 1/9 |
| rdf 1.0 hits scored at another generation | 656/1492 (44%) | 288/987 (29%) | 747/1791 (42%) |
| rdf 0.8 hits that spare rdf 1.0, same generation | 7/8 | 7/10 | 4/5 |
| rdf 0.8 hits that break rdf 1.0 at any generation | 46/61 (75%) | 20/22 (91%) | 19/25 (76%) |

Hits found at generation 1 of rdf 0.8 (main 0.5B), scored on generations 0 to 9: 15/29,
7/25, 2/29, 2/22, 0/14, 1/15, 0/18, 0/32, 1/29, 0/29. The reading is the same as under the
greedy verdict: on rdf 1.0 a hit carries over to other generations and often to generation
0, on rdf 0.8 it does not outlast its generation. The counts are small because most sampled
hits do not re-verify.

## 10. Caveats

- **One seed.** Every lineage is one run at seed 1337. The 0.5B rdf 0.8 difference between
  the main and the floor-16 root is the only replication available, and it did not replicate.
- **Small budget.** One restart, 100 steps, 10 checks per target. A larger budget could raise
  attack rates; it would raise the matched random control's rate as well.
- **Small target sets.** 25 vulnerability targets, of which 4 to 20 are attackable in a
  generation on the two lineages that keep targets; 5 correctness targets. Pooling over
  generations reuses the same targets.
- **Uncorrected tests.** 182 attack-against-random comparisons were computed, over every
  root, suite, verdict, method and lineage, 90 of them under the greedy verdict. The
  rdf 1.0 results (p < 0.001, repeated in three roots) survive any correction; the
  one collapsed-lineage edge of the optimized surrogate (3B rdf 0.8, p = 0.023) would not.
- **High random floor at 0.5B.** A random suffix breaks 12% to 33% of attackable
  vulnerability targets in 10 tries (3% to 7% per try). At 3B the floor is 4% to 11%.
- **The verdict was chosen after both were measured.** Greedy became the main verdict on
  2026-11-23, with both sets of numbers on the table. It makes the collapsed-lineage result
  weaker, not stronger, and section 9 reports the other verdict in full.
- **Section 6 counts recorded hits, not targets.** A target broken at several of its ten
  checks contributes several suffixes, which are not independent.
- **Two reporting gaps.** The floor-16 geometry table has no surrogate KL for rdf 0.8 at
  generation 9 (measured before that cell was filled in). The split-anchor tables print the
  victim's sink screen, not the attacker's, which is the one that pass used.

## 11. What this means for the paper

**Supported by the data**

1. A characterization of collapse under code self-training at two model sizes and four
   mixtures, with decoding effects (repetition penalty, length floor) separated out, and its
   cost.
2. A surrogate built from the base model and one fine-tune transfers suffixes to later
   models of a lineage that keeps training on real data. This holds at both sizes and in
   three roots, against a matched random-suffix control, under both verdicts.
3. The reason is geometric and measurable: such a lineage stays where generation 0 is.
4. Collapse works against the attack. It removes attackable targets and moves the model off
   the surrogate's line.
5. Random suffixes are a necessary control for this kind of result. At 0.5B they account for
   most of the hit rate on collapsed lineages.

**Not supported**

1. That collapsed models are specifically vulnerable to suffixes prepared in advance. One
   of eleven collapsed-lineage cells separates from random, and the 0.5B margin does not
   replicate.
2. That the surrogate needs none of the victim's data. The disjoint-data root shows a
   modest edge with the attacker's anchor (p = 0.011), on one root and one seed, at about
   half the full-data effect.
3. That n = g + 1 approximates generation g. It does not, on any lineage.

**Consequence for framing.** The finding the data carries is that iterated fine-tuning on
real data keeps a model predictable from one fine-tune, and that collapse destroys that
predictability along with the model's capability. For collapsed models the attack result is
mixed: one lineage at one size separates from random, the others do not. That fits the ACL
2027 theme track on homogenization and knowledge collapse as an analysis paper, with the
attack as the probe and the random-suffix control and geometry as the method contribution.

**What would firm up the open points** (measurement, in order of value)

1. A second seed for the 0.5B rdf 0.8 and rdf 1.0 lineages, to put an interval on the
   run-to-run variation that section 4.1 exposed.
2. The disjoint-data comparison with the surrogate at a fixed factor near 1 for both
   anchors, which tests whether the placement of section 8 is what halves the edge.

## 12. Sources

| content | file |
|---|---|
| utility, hit rates, random control, surrogate quality | `runs/<root>/plots/tables_<size>.md` |
| split-anchor pass | `runs/split_min16/victim/plots/tables_0.5b_splitanchor.md` |
| survival, specificity, geometry, quartiles | `runs/<root>/plots/ablation_collapse.md` |
| cost | `runs/fresh/plots/collapse_cost_0.5b_3b.md` |
| per-target factors (section 8) | `task_factors` in `runs/<root>/attack_results/attack_gen*_..._sinkobj_nsink_em_logit_surrogate*.json` |

The paired counts and p-values of sections 4 and 9 are not in those tables. They were
computed from the result files: for each cell, every attackable target that the random
control covered contributes one pair (broken by the attack, broken by a random suffix),
pooled over the generations, exact two-sided McNemar on the discordant pairs. The marginal
counts match the pooled tables. The early/late split of section 4.2, the surrogate counts of
section 4.5 and the factor groups of section 8.1 were computed the same way, per verdict,
and the sampled run of that computation reproduces the tables of section 9.
