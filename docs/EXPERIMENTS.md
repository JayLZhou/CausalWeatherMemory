# Reproducible WeatherSyn experiment protocol

## Research questions

1. Does conjunctive causal retrieval improve claim correctness over semantic or
   pairwise graph retrieval under an identical context budget?
2. Does the Auditor lower unsupported claims without producing excessive misses?
3. Does structured historical memory help long-horizon and rare claims without
   copying historical prose?
4. Do region/season/regime/horizon gates prevent false transfer between superficially
   similar weather situations?
5. Does causal memory remain useful when pressure-level, global or noisy context is
   added to the 12 single-level WeatherSyn fields?
6. Does retrieving episodes after the current causal plan is formed outperform
   context-only retrieval while preserving claim admissibility?
7. Does coverage-aware signed episodic memory reduce same-aspect false alarms without
   treating omitted open-ended report content as negative evidence?

## Frozen split and leakage gates

- Persistent schema calibration and episode memory: 2017–2021 only.
- Test inference and all final metrics: 2022 only.
- Do not index test reports, test claims or test evidence.
- Never provide complete historical reports to the generator in the main setting.
- Log retrieved episode IDs, rule IDs and evidence paths for every predicted claim.
- Hash historical reports only for identity/copy auditing.
- Detect neighboring-city samples from the same synoptic event and report an
  event-disjoint sensitivity analysis.
- Align observation caches by `(sample ID, city, initialization time)` rather than
  numeric ID alone, because per-city annotation files may reuse IDs.
- Validate each observation against node-specific variable requirements before it
  enters either calibration or inference memory.

Both `WeatherSynAdapter` and `CausalMemory` enforce the year split. The bridge also
checks sample city/time against observation metadata and asserts that gold report
text is absent from the injected user prompt.

The official-release audit adds a dataset-level gate. On the public annotations it
must reproduce these facts before inference:

- SFT: 6,344 rows and 6,344 unique city-time events, 2017–2021;
- RFT: 20,412 rows but only 5,103 unique events, each repeated four times, all in SFT;
- DPO: 1,241 unique 2021 events, all in SFT;
- test: 1,292 unique 2022 events and zero overlap with all train events;
- 31 stations, 18 labels, eight groups and zero adapter failures in every split;
- 91,632 unique PNG references (351,468 row-level references).

Consequently, only SFT may populate persistent episodic memory. RFT and DPO are
optimization datasets, not additional independent historical evidence.

## Task settings

### Controlled-aspect

Use the same target aspects supplied by the WeatherSyn baseline. This isolates claim
realization and factual grounding.

### Free-report

Remove oracle aspect information. The dynamic graph must select which aspects to
mention. Report aspect-selection precision, recall and F1 in addition to claim F1.

## Main comparison

Use the same Qwen-VL checkpoint, decoding configuration, image inputs, retrieved
token budget and training split for every method:

1. WeatherSyn SFT/RFT/DPO baseline.
2. Dense historical-report RAG.
3. LightRAG or HippoRAG2.
4. CausalRAG2/HugRAG.
5. MemGraphRAG.
6. CausalWeatherMemory (ours).

Graph baselines must not receive extra meteorological variables or historical years.
Report parameter count, inference calls and retrieved tokens separately.

## Implemented ablations

Run the names in `configs/ablations.json`:

- `full`
- `w/o_conjunctive_gates`: any one premise may fire a projected rule.
- `w/o_condition_gates`: ignore region/season/regime/horizon applicability.
- `w/o_auditor`: accept positive paths without counterevidence checks.
- `w/o_counterevidence`: retain other audit logic but remove inhibitory paths.
- `w/o_episodic_memory`: use rule/evidence memory only.
- `w/o_dynamic_working_memory`: permit one expansion step only.
- `w/o_temporal_decay`: retain lag admissibility but remove the longer-horizon
  confidence penalty.
- `w/o_interventional_memory_guidance`: load the same calibrated memory but remove
  `necessity_rate` from finite-budget expansion priorities.
- `w/o_hierarchical_episode_retrieval`: rank the identical eligible episode pool by
  one flat weighted context/state score instead of cohort-first backfilling.
- `w/o_claim_motif_retrieval`: keep the same persistent memory, causal plan and
  eligible episode pool, but remove the horizon-aware current-claim motif from
  episode ranking.
- `w/o_causal_mechanism_retrieval`: retain the outcome-label motif and identical
  candidate pool, but remove the horizon-aware current/episode rule-path motif from
  ranking.
- `w/o_causal_claim_grounding`: admit all parsed historical report labels into claim
  motifs and episodic priors instead of requiring a claim-local temporal causal
  trace from the aligned train observation cache.
- `w/o_signed_episodic_memory`: keep the identical grounded episode pool and
  retrieval scores, but restore a positive-only prior and disable historical
  counterexample demotion.

For each ablation:

```bash
python3 -B -m cwm.weathersyn_bridge QUESTIONS.json OBSERVATIONS.jsonl \
  assets/weather_causal_rules.v1.json AUGMENTED.json PACKS.json \
  --ablation-config configs/ablations.json --ablation ABLATION_NAME
```

## Required metrics

Report:

- WeatherSyn BLEU-1, ROUGE-L, METEOR and weighted claim precision/F1;
- claim micro precision/recall/F1 and macro-F1;
- rare-claim macro-F1;
- free-report aspect-selection precision/recall/F1;
- Day 1, 2, 3 and 4 claim F1;
- unsupported claim rate;
- evidence-claim precision/recall;
- provenance accuracy;
- causal path validity from expert/rule audit;
- temporal contradiction rate;
- false-alarm and miss rate;
- report copy rate against retrieved episodes;
- mean retrieval tokens, VLM calls and latency.

`cwm.eval_cli` computes the claim, aspect, horizon, grounding, provenance and
contradiction metrics. Use the original WeatherSyn evaluation scripts for lexical
metrics so published numbers remain comparable.

`cwm.official_lexical_cli` mirrors the released per-day, then per-sample procedure,
including its rounding and omission of gold `No forecast available` days. It lazily
requires `sacrebleu`, `rouge-score` and `nltk`. `cwm.official_export_cli` writes the
31 `output_test_{station}.jsonl` files expected by the released semantic evaluator.
That evaluator remains a distinct metric because it uses a served Qwen2.5-72B judge;
never label CWM's deterministic phrase-map score as the official semantic score.

## Full benchmark orchestration

The benchmark manifest is a dependency graph, not an informal shell checklist:

1. official split/image audit;
2. sharded SFT observation cache and collision-safe merge;
3. train-only interventional calibration and global memory audit;
4. sharded test observation cache and merge;
5. 14 × N report-generation shards reusing the same observations;
6. per-ablation atomic merge, CWM metrics, official lexical metrics and per-city
   semantic-judge export;
7. aggregate metrics artifact.

Every long-running cache or inference command uses `--resume`. Existing JSONL is
parsed strictly; corrupt lines and duplicate composite keys abort instead of being
silently skipped. Shards use deterministic input-index modulo assignment and are
merged against the original annotation order.

## Stress tests

### Noise injection

Add same-season episodes from incompatible regions/regimes. Measure performance as
noise increases from 0% to 25%, 50%, 100% and 200% of the clean context budget.

### Context scaling

Compare single-level, +pressure-level, +global and +HRES inputs. The hypothesis is
that ordinary RAG/model context saturates or regresses while causal gates admit only
mechanistically relevant additions.

### Counterfactual masking

For each accepted claim, mask every cited seed once. Claim confidence should drop
substantially when a required seed is removed. Mask an unused variable as a negative
control; the claim should remain stable.

`cwm.counterfactual_cli` reports required-seed mean normalized drop, required-seed
necessity rate, unused-seed mean absolute change and every `(claim, masked seed)`
effect. Run it for `full` and `w/o_conjunctive_gates`; the full system should show
larger required-seed sensitivity and smaller unused-control changes.

### Conflict injection

Insert an inhibitory rule or observation with matched confidence. The Auditor should
move the affected claim from `accepted` to `uncertain`, not silently delete the
conflict or continue generating it as fact.

### Event-disjoint retrieval

Exclude episodes within a geographic/time window around the query event. This checks
whether gains come from reusable causal motifs rather than near-duplicate reports.
Run `--episode-exclusion-days {0,1,3,7}` with `same_city`, and repeat the primary
setting with `--episode-exclusion-scope global`. The latter is deliberately
conservative and excludes all cities inside the temporal window when coordinates or
synoptic-event cluster IDs are unavailable. Record both fields from the evidence
pack; do not describe `same_city` exclusion as a true geographic event split.

## Artifact to log per sample

```text
sample_id, city, initialization_time, mode, ablation,
observation_node_ids, observation_confidences, evidence_refs,
candidate_claims(day/aspect/label), support_score, counter_score, audit_status,
pre_memory_status, episodic_support_weight, episodic_counter_weight,
episodic_abstain_weight, signed_episodic_effect,
causal_rule_ids, rule_provenance, retrieved_episode_ids,
prompt_tokens, generated_report, gold_report_hash
```

Append the final `generated_claim_audit`: predicted, supported, unsupported and
missing-planned Day–Aspect–Claim sets plus the number of report attempts. Separate
format retries from content-audit retries in latency reporting.

For predictions produced outside the integrated two-pass runner, apply the identical
check with `python3 -B -m cwm.generation_audit_cli RESULTS PACKS KEYWORDS OUTPUT`.
Treat its non-zero exit status as a failed generation job, not as an evaluation-only
warning.

This artifact is sufficient to reproduce claim-level decisions and manually audit
why a report sentence was admitted or rejected.

Run `python3 -B -m cwm.memory_audit_cli CALIBRATED_RULES OUTPUT` once per released
memory. Archive this global report alongside per-sample packs so node/rule counts,
DAG depth, conflicts and interventional-responsibility coverage are independently
checkable without opening gold reports.

Use the composite sample key in actual artifacts even if a table displays the shorter
numeric ID.

Also store `expansion_trace(step, rule, premises, target, horizon, polarity, score,
premise_kinds, target_kind, priority, memory_necessity_rate,
memory_guidance_factor)` and the separated
`causal_score`, signed `episodic_prior`, its support/counter/abstention weights, and
final claim score.
This proves whether gains came from current-evidence reasoning or historical memory.
Serialize the requested `expansion_budget` in the same pack; trace length alone is
not evidence of the configured budget because expansion can converge early.

Compare against a flat associative graph baseline built from the same nodes and
training data. Do not implement this baseline by admitting backward edges into the
main memory: observation targets, outgoing claim dependencies, discourse nodes in
causal rules and directed cycles are hard-invalid in CausalWeatherMemory. The flat
baseline must use a separate loader so its failure modes cannot contaminate the
proposed graph.

For every retrieved episode, log `retrieval_tier`, `context_score`,
`state_similarity`, `regime_similarity`, `claim_motif_similarity`,
`causal_mechanism_similarity`, all three normalized score weights, city, region and
timestamp, plus `total_claim_count`, `grounded_claim_count` and
`eligible_claim_count`. Report how often retrieval terminates within each hierarchy
tier. Compare against a flat weighted top-k episode ranker using the same candidate
pool and event-exclusion window; otherwise MemGraphRAG-style hierarchy gains are not
isolated.

The retrieval query must be built in two stages. First, current image evidence fires
the causal graph and the Auditor fixes the accepted `(horizon, aspect, label)` set and
its `(horizon, rule_id)` paths. Second, those sets are used as outcome and mechanism
motifs for episode retrieval and prior aggregation. Do not retrieve from historical
labels before provisional current claim admissibility is decided. Signed memory may
subsequently demote but never promote that plan. Compare `full` with both
`w/o_claim_motif_retrieval` and `w/o_causal_mechanism_retrieval` to isolate outcome-
conditioned and mechanism-conditioned ranking from hierarchy and memory-presence
effects.

## Coverage-aware signed episodic memory

WSInstruct stores QA-shaped `image + conversations` records, but its answer is a
four-day open-ended report. Therefore report omission is not a reliable negative.
For train episodes, persist official `daily_forecast[].keyword_groups` as exact
`(day, aspect)` coverage. For a current candidate (c=(d,a,l)), a retrieved episode
is classified as:

- support: it has an eligible claim matching `(d,a,l)` and a claim-local causal
  mechanism overlapping the current rule path;
- counter: `(d,a)` is explicitly covered, an eligible grounded alternative label is
  present, and that alternative mechanism overlaps the current path;
- abstain: every other case, including missing Day–Aspect coverage.

Aggregate similarity-weighted support (S) and counter (C) with the conservative
signed effect

\[
m(c)=\frac{S-C}{\lambda+S+C},\qquad \lambda=2.
\]

The initial causal plan is still constructed without episode memory. The memory
Auditor may only demote an accepted claim when counter weight/effect exceed frozen
thresholds; it cannot promote uncertain/rejected claims. Compare against
`w/o_signed_episodic_memory`, and report support/counter/abstention mass separately.
The mandatory unit counterexample holds historical Snow constant: without official
Event coverage it must abstain; with `day1:Event` coverage it may counter Day-1
Precipitation if the mechanisms overlap.

## Train-only memory consolidation

Run the first-stage observation model on 2017–2021 without gold reports in its
prompt. `cwm.calibrate_cli` then replays the dynamic graph and records, for each rule
contribution, whether its signed claim outcome agrees with the structured gold
claim. A Beta prior centered on the physics-informed base confidence prevents rare
rules from being overwritten by a handful of examples:

\[
\hat p_r = \frac{p_r\kappa+s_r}{\kappa+n_r}.
\]

The same replay also consolidates claim-level temporal mechanism traces. A historical
claim is grounded only if its path is activated from that episode's validated
observations, passes the Auditor without episodic support, and terminates in a
taxonomy claim found in the train-year expert report. Store each rule and seed with
its own activation horizon, not merely the final claim horizon and never report
prose. At the memory boundary, verify rule/seed identity, terminal-claim agreement,
path connectivity, rule conditions and lag compatibility. An episode without an
aligned observation cache must have no grounded claim traces, and its labels cannot
affect the full method's retrieval motif or episodic prior.

Rules below the minimum exposure threshold retain their prior. The report includes
raw exposures, successes/failures, empirical precision, Wilson lower bounds and a
dataset fingerprint. Per-region/season/regime/horizon deviations are suggestions for
expert-reviewed conditional variants; they are not auto-promoted.

Do not equate occurrence on a selected path with causal credit. For every exposed
rule (r), rerun graph construction under the internal intervention
`do(remove r)` and compute

\[
\Delta_r(c)=s(c\mid G)-s(c\mid G\setminus\{r\}).
\]

Only examples with \(\Delta_r(c)>\epsilon\) count toward the Beta update. Log both
path and interventional exposures, their ratio (necessity rate), and mean score
effect. Report an `observational path calibration` ablation that uses all selected
path memberships, while holding the training samples and priors fixed. This is a
model-internal responsibility test, not a physical atmospheric treatment effect.

Select the global lag kernel only on train years. For each candidate \(\delta\), score
all Day 1–4 claim probabilities with balanced Brier error (equal weight to positive
and negative sets), record the complete grid, and serialize the winner into the
calibrated memory. Report `w/o_temporal_decay` and the uncalibrated 0.85 prior as
separate ablations.

Run an additional ablation with uncalibrated starter confidences. This isolates gains
from graph structure versus memory consolidation.

Run a second calibration ablation without intervention filtering. The comparison
isolates whether persistent memory benefits from causal responsibility rather than
co-occurrence along redundant paths.

Under finite expansion budgets, compare interventional-memory guidance with
`w/o_interventional_memory_guidance` using the identical calibrated confidences.
The guidance factor may reorder ready gates, but it must not change a gate's support
score; with a sufficiently large budget, both settings should converge to identical
claim scores. Run `--expansion-budget {8,16,32,64,128}` and report budget–quality
curves rather than only the default budget.

## Two-pass inference accounting

The full system uses one observation call and one report call per sample, plus report
retries only when deterministic date/header validation fails. Report:

- calls per sample and retry rate;
- diagnosis and report tokens separately;
- peak GPU memory and wall-clock latency;
- observation JSON rejection rate;
- percentage of samples with no accepted Day 4 claim.
- post-generation unsupported-claim retry rate;
- missing-planned-claim rate after the final accepted generation.

Compare against a one-pass baseline with the same checkpoint and total output-token
budget. Also run a cached-observation comparison so graph/audit improvements are not
confounded with extra VLM calls.
