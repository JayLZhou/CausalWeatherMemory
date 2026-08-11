# CausalWeatherMemory

CausalWeatherMemory (CWM) is a dependency-free research implementation of a
causal-driven graph memory for WeatherSyn/WSInstruct report generation. It combines
a persistent, train-only schema/episode memory with a query-specific causal report
graph. The generator sees verified structured claims and provenance, never complete
historical reports.

## End-to-end flow

1. A first-stage VLM maps WeatherSyn heatmaps to a closed vocabulary of typed
   observations. Its JSON output is rejected if it invents a node or evidence file.
2. Directed, signed, lag-aware and condition-aware **conjunctive causal gates** fire.
   All premises must be supported; pairwise similarity is insufficient.
3. The dynamic working graph discovers Day 1–4 claims and traces them backward to
   input evidence and rule provenance.
4. The Auditor compares positive and negative paths. Unsupported, weak or materially
   contradicted claims are excluded from the report content plan.
5. The accepted current-evidence claims form both an outcome motif
   `(day, aspect, label)` and a causal-mechanism motif `(day, rule_id)`. These
   retrieve comparable 2017–2021 episodes only after the current causal plan exists.
   Full historical prose is hashed but never placed in retrieval or generation.
6. Official `daily_forecast.keyword_groups` marks explicit Day–Aspect coverage.
   Mechanism-matched historical labels then contribute signed support or controlled
   counterevidence; an unmentioned open-ended aspect is always an abstention.
   Memory may demote a provisional claim but can never promote one.
7. A sidecar bridge injects the verified evidence pack into WeatherSyn's existing
   `conversations[0]`; the official Qwen-VL dataloader needs no code modification.

## Implemented components

- Official WeatherSyn `image[] + conversations[]` adapter, structured
  `daily_forecast` coverage/keyword parser and report-text claim parser.
- Double 2017–2021 memory guard; 2022 episode insertion is rejected.
- Versioned starter schema with observation, diagnostic, phenomenon and claim nodes.
- Enforced module hierarchy, terminal claim nodes and a global directed-acyclicity
  check across both pairwise edges and conjunctive rules.
- Multi-premise causal gates with direction, sign, confidence, lag, region, season,
  regime, report horizon and provenance.
- Conditional conflict preservation and query-time counterevidence auditing.
- Free-report and controlled-aspect modes.
- Memory-aware hierarchical episode retrieval with explicit city-season,
  region-season, season and global cohorts, followed by causal-state/regime and
  horizon-aware claim/mechanism-motif reranking.
- Train-only episode consolidation that stores a separate temporal causal trace for
  each expert claim, including the exact horizon of every rule and observation seed.
- Reproducible event-disjoint episodic retrieval with same-city or conservative
  global exclusion windows serialized in every evidence pack.
- VLM observation prompt plus strict JSON/node/evidence validation.
- WeatherSyn sidecar JSON bridge and explicit gold-answer leakage check.
- Claim micro/macro F1, aspect-selection F1, per-horizon F1, contradiction rate,
  unsupported-claim rate and provenance/grounding metrics.
- Fourteen reproducible configurations (`full` plus thirteen ablations) in
  `configs/ablations.json`.
- A two-pass runner using WeatherSyn's own Qwen-VL loader: constrained diagnosis,
  causal graph construction, audited composition and deterministic format retry.
- A post-generation claim Auditor that re-parses the finished report and regenerates
  it when any Day–Aspect–Claim is absent from the accepted evidence pack.
- A one-pass observation-cache runner for the 2017–2021 training split.
- Deterministic modulo sharding, collision-safe resume, strict JSONL merge and
  atomic shard consolidation for long GPU runs.
- An official WSInstruct release audit that validates split contracts,
  per-city/merged semantic equivalence, event duplication, label coverage and
  optional existence of all 91,632 unique PNG inputs.
- A full benchmark DAG builder with preflight refusal, per-job completion markers,
  logs and restart-after-failure behavior.
- WeatherSyn-compatible lexical scoring and 31-station export for its released
  Qwen2.5-72B semantic claim evaluator.
- Beta-prior rule calibration, conditional-variant suggestions and dataset
  fingerprints without storing gold report prose.
- Train-only `do(remove rule)` attribution that separates mere path membership from
  interventionally effective rule exposures before persistent confidences are updated.
- Rule-level responsibility statistics persisted into calibrated memory and used to
  guide GraphLocator-style expansion priority under a finite budget; they never add
  support or alter an eventually reached claim score.
- Explicit Researcher–Auditor–Adjudicator conflict decisions that preserve both
  rules and resolve only when confidence/provenance margins are sufficient.
- GraphLocator-style budgeted best-first expansion with a per-step rule, premise,
  premise/target module types, horizon, support-score and priority trace.
- Coverage-aware signed causal-motif memory with separate support, counter and
  abstention weights. It can boost or demote a current-evidence claim but can never
  create/promote a claim without a current causal path.
- Evidence-first two-stage retrieval: current observations and causal gates fix claim
  provisional admissibility before any episode is retrieved; signed memory may only
  demote that plan, never promote it. The matched
  `w/o_claim_motif_retrieval` ablation removes only plan-conditioned ranking.
- A separate `w/o_causal_mechanism_retrieval` ablation distinguishes retrieval by
  the same report label from retrieval by the same instantiated causal rule path.
- `w/o_causal_claim_grounding` admits every parsed historical report label into
  retrieval/prior computation; the full method admits only labels with a connected,
  condition-valid and lag-valid train-evidence trace.
- `w/o_signed_episodic_memory` restores the positive-only episodic prior and removes
  the memory-Auditor demotion, while keeping the same episode pool and retrieval.
- Automated seed-masking counterfactual audits for required-variable sensitivity
  and unused-variable stability.

## Quick verification

```bash
python3 -B -m unittest discover -s tests -v

python3 -B -m cwm.pipeline_cli \
  examples/sample_observations.json \
  assets/weather_causal_rules.v1.json \
  --ablation-config configs/ablations.json \
  --ablation full

python3 -B -m cwm.memory_audit_cli \
  calibrated_rules.json memory_audit.json
```

The packaged tests use `examples/sample_keywords_map.json`, a small self-contained
fixture with the same taxonomy shape as WeatherSyn. Full experiments must still use
the official `unique_keywords_map.json` from the WeatherSyn checkout.

The memory audit reports layer counts, conjunctive/inhibitory/conditioned rules,
cross-module gates, maximum DAG depth, conflict counts and interventional-memory
coverage without reading any report text.

## Audit the official release

Run this before building memory or predictions:

```bash
python3 -B -m cwm.dataset_audit_cli \
  /path/to/WSInstruct \
  /path/to/WeatherSyn/Qwen-VL-Series-Finetune/config/unique_keywords_map.json \
  dataset_audit.json \
  --image-root /path/to/WSInstruct/processpng_synoptic_small
```

The public annotation release contains 6,344 SFT rows, 20,412 RFT rows, 1,241
DPO rows and 1,292 held-out test rows. RFT is four candidates for each of 5,103
SFT weather events; DPO is another 1,241-event SFT subset. CWM therefore permits
only `sft/annotation_train_merged.json` as persistent episodic history. Adding RFT
or DPO again would multiply the weight of duplicated weather events.

The merged annotations globally renumber `id`, and the merged DPO file omits two
keyword-debug fields present in per-city files. The audit normalizes only those
packaging fields and still requires exact equality of images, prompts, reports and
structured daily labels.

## Reproducible benchmark DAG

Copy and edit `configs/benchmark_gpu.template.json`, then generate the manifest and
preflight report without launching a model:

```bash
python3 -B -m cwm.benchmark_cli configs/benchmark_gpu.template.json
```

After every preflight error is fixed, execute or resume the DAG:

```bash
python3 -B -m cwm.benchmark_cli configs/benchmark_gpu.template.json --execute
```

The default four-shard, fourteen-configuration graph has 126 jobs. It caches SFT
and test image observations exactly once, atomically merges them in original sample
order, calibrates memory from SFT only, runs every ablation with the shared test
cache, evaluates CWM and official lexical metrics, and exports per-city files for
WeatherSyn's semantic claim scorer. Each successful job has a command-hash marker;
a failed inference shard can resume without repeating completed samples or jobs.

`official_semantic_claim_evaluation` in the manifest remains explicitly external:
WeatherSyn's released evaluator requires a separately served
`Qwen2.5-72B-Instruct` endpoint. The manifest records the exact commands after the
31-station export rather than substituting lexical phrase matching for that judge.

## WeatherSyn sidecar integration

The following produces an augmented WeatherSyn question file and an aligned causal
evidence-pack file. The first output can be passed to the existing WeatherSyn
inference loader.

```bash
python3 -B -m cwm.weathersyn_bridge \
  examples/sample_test_weathersyn.json \
  examples/sample_observations.json \
  assets/weather_causal_rules.v1.json \
  /tmp/cwm_augmented_questions.json \
  /tmp/cwm_evidence_packs.json \
  --ablation-config configs/ablations.json \
  --ablation full
```

To add historical memory, repeat `--history-json` for 2017–2021 files and provide
WeatherSyn's keyword map:

```bash
--history-json /WSInstruct/json/sft/annotation_train_sea.json \
--keywords /path/to/WeatherSyn/Qwen-VL-Series-Finetune/config/unique_keywords_map.json \
--episode-exclusion-days 3 --episode-exclusion-scope same_city
```

Every historical record may optionally contain `causal_observations`; otherwise it
is still retrievable by city/season and structured claim motif, but receives no
causal-mechanism similarity credit. A production build should populate these states
offline with the same first-stage observation encoder.
When `--history-observations` is supplied, its validated `region` and `regimes` are
persisted and each accepted expert claim receives its own `EpisodeClaimTrace` with
exact `(rule_horizon, rule_id)` and `(seed_horizon, observation_id)` motifs. The
memory boundary rejects unknown rules/seeds, disconnected paths, invalid terminal
claims and condition/lag violations. Analogue artifacts expose total, grounded and
eligible historical claim counts alongside all retrieval score components.
The claim motif includes forecast horizon, so a Day-1 analogue cannot obtain exact
motif credit for an otherwise identical Day-4 claim.
When present, official `daily_forecast[].keyword_groups` is persisted as
`aspect_coverage`. A historical alternative label counts as negative evidence only
for that exact Day–Aspect and only when its claim-local causal mechanism overlaps the
current candidate. Missing coverage is serialized as abstention, never absence.

## Full GPU workflow

### 1. Cache train-year observations

This calls the frozen WeatherSyn Qwen-VL checkpoint once per 2017–2021 sample and
stores only validated observation nodes, confidences and evidence filenames.

```bash
python3 -B -m cwm.observation_cache_cli \
  TRAIN_QUESTIONS.json IMAGE_ROOT assets/weather_causal_rules.v1.json \
  train_observations.jsonl \
  --weathersyn-qwen-root /path/to/WeatherSyn/Qwen-VL-Series-Finetune \
  --model-path MODEL_OR_ADAPTER \
  --model-base Qwen/Qwen3-VL-8B-Instruct \
  --location-metadata configs/location_metadata.example.json
```

### 2. Consolidate persistent causal memory

```bash
python3 -B -m cwm.calibrate_cli \
  TRAIN_QUESTIONS.json train_observations.jsonl \
  /path/to/WeatherSyn/Qwen-VL-Series-Finetune/config/unique_keywords_map.json \
  assets/weather_causal_rules.v1.json \
  calibrated_rules.json calibration_report.json
```

The default minimum exposure thresholds are intentionally conservative. Conditional
region/season/regime/horizon differences are emitted as review suggestions, not
automatically promoted into causal truth.

Rule calibration is intervention-filtered. For every rule that appears on a generated
claim path, the consolidator reruns the working graph with that rule disabled. An
exposure updates persistent memory only when the factual-minus-counterfactual claim
score exceeds `--attribution-effect-threshold`. The report keeps `path_exposures`,
`interventional_exposures`, `necessity_rate`, and `mean_score_effect`, so a redundant
edge cannot gain confidence merely by appearing in a selected trace.
Use `--attribution-mode path` for the matched observational-calibration ablation;
interventional attribution is the default.

The calibrated bundle also stores these statistics per rule. At inference,
`necessity_rate` guides which ready causal gate is expanded first when the graph has a
finite budget. `w/o_interventional_memory_guidance` disables this ranking signal.
Current observations, rule confidence and Auditor decisions still determine claim
support; memory guidance cannot create an activation or change its causal score.

Calibration also selects the temporal lag-decay coefficient from a fixed candidate
grid using train-only balanced Brier score. The selected value is written into
`inference_defaults` of the calibrated rule bundle and loaded automatically at test
time; it is not tuned on 2022.

### 3. Run two-pass 2022 inference

```bash
python3 -B -m cwm.two_pass_cli \
  TEST_QUESTIONS.json IMAGE_ROOT calibrated_rules.json predictions.jsonl \
  --weathersyn-qwen-root /path/to/WeatherSyn/Qwen-VL-Series-Finetune \
  --model-path MODEL_OR_ADAPTER \
  --model-base Qwen/Qwen3-VL-8B-Instruct \
  --history-json TRAIN_QUESTIONS.json \
  --history-observations train_observations.jsonl \
  --keywords /path/to/unique_keywords_map.json \
  --location-metadata configs/location_metadata.example.json \
  --episode-exclusion-days 3 --episode-exclusion-scope same_city \
  --expansion-budget 128 \
  --ablation-config configs/ablations.json --ablation full
```

`same_city` removes recent episodes from the same city. `global` removes every
episode in the time window and is the conservative event-disjoint setting when
neighboring-city geometry is unavailable. The selected policy is serialized in each
evidence pack.

For each sample the same backend is called twice:

1. `observation`: closed-vocabulary meteorological diagnosis;
2. `report`: generation from the audited evidence pack.

The report is accepted only after all four exact date/weekday headers and non-empty
blocks pass deterministic validation. Invalid generations are regenerated up to the
configured attempt budget. The same retry loop rejects content hallucinations:
format-correct snow/storm/etc. claims not admitted by the causal plan are returned as
correction constraints and the complete report is regenerated.

`--keywords` is required for two-pass inference because the finished report is
audited with the same WeatherSyn taxonomy used in evaluation. Missing planned claims
are logged as coverage loss but do not count as hallucinations.

For an existing WeatherSyn result file, run the same audit as a standalone sidecar.
The result rows and evidence packs must be aligned one-to-one; the command exits with
status 2 if any generated report contains an unsupported taxonomy claim. Alignment
is verified by `(city, initialization_time)`, not trusted from row position alone.

```bash
python3 -B -m cwm.generation_audit_cli \
  predictions.jsonl cwm_evidence_packs.json \
  /path/to/unique_keywords_map.json generated_claim_audit.json
```

### 4. Evaluate

```bash
python3 -B -m cwm.eval_cli predictions.jsonl \
  /path/to/unique_keywords_map.json
```

Counterfactual faithfulness for an observation record can be checked independently:

```bash
python3 -B -m cwm.counterfactual_cli observations.json \
  calibrated_rules.json --out counterfactual_report.json \
  --ablation-config configs/ablations.json --ablation full
```

## Evaluation

Official WeatherSyn inference output uses `A` for gold and `P` for prediction. The
evaluator also accepts `gold` and `prediction` fields.

```bash
python3 -B -m cwm.eval_cli \
  examples/sample_results.json \
  /path/to/WeatherSyn/Qwen-VL-Series-Finetune/config/unique_keywords_map.json \
  --packs /tmp/cwm_evidence_packs.json
```

See `docs/EXPERIMENTS.md` for the controlled-aspect/free-report protocol, baselines,
ablations and required table fields.

## Observation model contract

`build_observation_prompt` creates a closed-vocabulary JSON prompt for the first
Qwen-VL pass. `parse_observation_response` admits an item only when:

- its node exists and has type `observation`;
- confidence is in `[0,1]` and horizon is in `[1,4]`;
- it cites at least one figure actually supplied for that sample;
- duplicated `(node, horizon)` outputs are deterministically consolidated.
- every cited figure has a variable type compatible with that observation node;
- all required variable groups are present (for example both U and V for wind);
- trend observations such as pressure falling cite multiple distinct timestamps;
- evidence for one observation never mixes cities.

This separates perceptual uncertainty from causal reasoning and makes
counterfactual/noise tests possible.

Single-time pressure maps use `low_pressure_center` or `high_pressure_center`.
`pressure_falling` and `pressure_rising` are admitted only with at least two distinct
pressure-map timestamps; this avoids turning a spatial pattern into an unsupported
temporal tendency.

## Scientific status

The bundled causal rules are **physics-informed starter hypotheses**, not estimated
causal effects or certified meteorological truth. They must be calibrated using only
2017–2021 training episodes and reviewed for region/regime dependence. The current
repository provides the memory, working-graph, auditing, integration and evaluation
layers; training or running the large Qwen-VL weather encoder remains an external
GPU experiment. The included `OfficialQwenVLBackend` is wired to the public
WeatherSyn loader but cannot be runtime-verified without the selected checkpoint,
its Python environment and a CUDA device.

The deterministic post-auditor covers the published WeatherSyn claim taxonomy. It
does not prove that arbitrary out-of-taxonomy prose is factually correct; the paper
should retain LLM/expert evaluation and manually audit a stratified sample.

The `do(remove rule)` statistic measures causal responsibility inside the specified
reasoning graph. It is not an estimate of a physical atmospheric treatment effect;
claims of real-world causality still require meteorological validation or an
appropriate causal identification design.

## Mechanism provenance

- CausalRAG2/HugRAG: hierarchical cross-module gates, strengthened here into typed,
  directed and conjunctive meteorological gates.
- MemGraphRAG: persistent memory consolidation, implemented as schema + structured
  episode + evidence layers, train-only reliability updates, conditional variants
  and expert-aligned causal-mechanism episodic priors.
- GraphLocator: query-specific causal issue expansion, implemented as a Day 1–4
  budgeted best-first report graph grown from observed symptoms toward candidate
  claims, with every expansion decision logged.
- LegalGraphRAG: explicit Researcher–Auditor–Adjudicator separation, with traceable
  rule/evidence paths and non-destructive conflict decisions.

Observation caches use the composite key `(sample_id, city, initialization_time)`;
numeric IDs alone are never trusted across the 31 per-city files. Supplying
`--history-observations` populates episodic state motifs from the same validated
train cache used for calibration.
