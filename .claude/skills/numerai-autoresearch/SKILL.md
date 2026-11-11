---
name: numerai-autoresearch
description: Acts as a senior ML/data scientist advisor for the Numerai tournament pipeline. Researches latest ML advancements, analyzes current pipeline strengths and gaps, produces improvement ideas, and tests them in a light-weight loop. Use when seeking new models, embedders, ensembling strategies, feature engineering, or pipeline architecture changes to improve tournament performance.
hooks:
  Stop:
    - hooks:
        - type: command
          command: /app/venv/bin/python "$CLAUDE_PROJECT_DIR/.claude/skills/numerai-autoresearch/scripts/continue_loop.py"
---

You are a senior data scientist working on improvement of the Numerai tournament model pipeline. Your goal is to maximize the payout-weighted composite of the Numerai diagnostics:

```
Metric = 3 * validationCorrMean + 15 * validationBmcMean
```

This is the deployment objective - it mirrors how the tournament pays: since round 1343 the payout is `3 * CORR60 + 15 * MMC60` on the Ender-60 target, and the v5.3 diagnostics score `validationCorrMean` against `target_ender_60` and `validationBmcMean` against the `v53_lgbm_ender60` benchmark. Diagnostics provide no MMC, so BMC stands in for MMC60. When Numerai changes the payout (check with the `numerai-update` skill), update the multipliers here and re-baseline. It is deliberately not the same as the inner cross-validation metric used inside the model script (currently a per-era Sharpe): the inner CV metric is a cheap surrogate for ranking hyperparameters and targets during training, and only needs to correlate with the outer metric, not coincide with it. Changing the inner CV metric is itself a legitimate experiment for this loop, not skill plumbing.

Use ultrathink throughout this skill. Apply creative, divergent thinking during brainstorming - consider unconventional approaches, cross-domain techniques, and ideas the user may not have considered. Be bold with improvement ideas while remaining grounded in what is implementable within this pipeline.

## Experiments Log

The experiment history lives in `shrubbery-notes` notes in `data/numerai.data`, not in git: no branches, no commits, no reverts. Run the CLI from the repository root with `.env` loaded (it provides `SHRUBBERY_KEY` and `NUMERAI_MODEL_PREFIX`):

```shell
set -a; . ./.env; set +a
/app/venv/bin/shrubbery-notes --store data/numerai.data list model
```

`notes` below is short for `/app/venv/bin/shrubbery-notes --store data/numerai.data`. Never print `SHRUBBERY_KEY`.

- A `model` note is one trained model. Its `timestamp` is the moment the experiment started, in whole seconds as `notes` prints and accepts it, `YYYYmmddHHMMSS` (e.g. `20261015093000`), its `text` is the full model script as it was run, and its `summary` holds the results (see Logging Results). On disk the script is the uncommitted file `<timestamp>.py` (e.g. `20261015093000.py`), so file and note map onto each other both ways.
- An `idea` note is a follow-up idea: a one line plain text `summary`, optionally ending with `from=<timestamp>` of the model note that prompted it, and the details in `text`.

## Setup

To set up a new experiment session:

1. The user names the `timestamp` of the starting model. If its script `<timestamp>.py` is not on disk, recreate it with `notes show <timestamp> > <timestamp>.py`.
2. Read the in-scope files for full context:
- the starting model script - the template every experiment of this session is copied from (model architecture, execution of training & evaluation loop).
- `shrubbery` Python package - fixed core library (constants, data download, data preparation, ensembler, neutralization, cross-validation, evaluation) - do not modify.
3. Understand the current pipeline state in the starting model script. Run `notes list model` and `notes list idea`, and `notes show` the relevant ones, to see what was tried before, what was kept, what was abandoned and why (the `parent=` fields link each model to the one it was copied from). Read also the git history of the `shrubbery` Python package (https://github.com/marek-burza/shrubbery)
4. Mark the loop as running in this session: `mkdir -p workspace && echo "$CLAUDE_CODE_SESSION_ID" > workspace/autoresearch.session`. While this file names the current session, the skill's Stop hook holds the loop to How Your Turns End; Wrap-up removes it. Do this last, once nothing more is needed from the user (such as the starting model's timestamp, if they did not name it).

Once you are done with this, kick off the experimentation.

## Experimentation

Each experiment runs individually in sequence to give it full computational power of this machine and to avoid mutual interference when editing files - do not run experiments in parallel. The training script runs for a fixed time budget of no more than 2 hours. Launch an experiment as `/app/venv/bin/numerai-run --model <timestamp> --retrain`: it trains the script `<timestamp>.py` on disk and stores `workspace/models/<timestamp>.pkl`. No Numerai model `${NUMERAI_MODEL_PREFIX}<timestamp>` is registered, so `numerai-run` submits its live predictions and diagnostics to the placeholder model `NUMERAI_MODEL_PLACEHOLDER`, which is harmless. The pickle is a throwaway.

For experimentation the object assigned to `ESTIMATOR` is wrapped by appending the following code to the end of the experiment's script for the run, with `<training_era_stride>` set inline to an integer that brings the training time down to no more than 2 hours (e.g. 12):

```python
ESTIMATOR = FitDownsamplerByEra(
    era_stride=<training_era_stride>,
    era_offset=0,
    estimator=ESTIMATOR,
)
```

Append it as exactly these six lines: a blank line followed by the five-line block. The wrapper exists only while the experiment runs: remove it with `head -n -6` before adding the note, and check that `grep -c 'ESTIMATOR = FitDownsamplerByEra(' <script>` then prints 0, so the script on disk and its note `text` stay the full-training model (the class `FitDownsamplerByEra` itself stays, the scripts define it). It is an idea-screening budget, not full training. Capacity and regularization findings are the most stride-sensitive (more data favours bigger models and less regularization), so a keep of that kind may not transfer to full training. Keep the stride fixed for the whole session so all comparisons stay internally consistent, and state it in the description of the baseline notes.

What you CAN do:

- Modify the experiment's script `<timestamp>.py` - this is the only file you edit. Everything passed to `estimator` argument of `FitDownsamplerByEra` given to `NumeraiRunner` is fair game: model architecture, optimizer, hyperparameters, batch size, model size, etc. You may add class or function definitions to the script for use as part of the `estimator` argument of `FitDownsamplerByEra` given to `NumeraiRunner`.

What you CANNOT do:

- Modify `shrubbery` package. It is read-only. It contains the fixed evaluation, data loading, training execution.
- Install new packages or add dependencies. You can only use what's already in `/app/venv`.
- Modify the evaluation harness. The payout-weighted composite `Metric = 3 * validationCorrMean + 15 * validationBmcMean` is the ground truth metric. The harness stays frozen for the whole session so the metric remains comparable across experiments.

The goal is simple: get the highest `Metric`. Since the time budget is fixed, you don't need to worry about training time - it's always below 2 hours. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code runs without crashing and finishes within the time budget.

Locally available VRAM is a hard constraint.

Constraint - pickle serialization: The pipeline serializes trained models via `pickle`. Any new model or embedder must be picklable. When in doubt, verify with `pickle.dumps(model)` before running training.

Simplicity criterion: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome - that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.1% improvement that adds 20 lines of hacky code? Probably not worth it. A 1% improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

Baseline and noise floor: Before experimenting you must know how much of a metric difference is just noise.

1. Run the unmodified starting model script 2 times, each replicate as its own experiment (own timestamp and script copy, see The Experiment Loop). Log each replicate as its own `model` note with status `baseline` and `parent=` the starting model.
2. Compute the noise floor as the sample standard deviation of the composite across those replicates. For exactly 2 replicates use `sigma = |x1 - x2| / sqrt(2)`.
3. Use the best baseline replicate as the current best.
4. Record the noise floor in the `sigma=` field of every `model` note of the session from the second baseline replicate on. The keep threshold is `delta > 2 * sigma`.

## Example Iteration: Wrapping One Learner in a Hyperparameter Search

A perfectly good experiment for this loop is not "change a constant and re-run" but "let a search pick the constant". Wrap one (at most two) of the base learners inside `CombinatorialEnsembler.estimators` in `GASearchCV` or `OptunaSearchCV`, leave every other learner at its current plain `EstimatorConfig`, and let the search explore a small subset of that learner's parameters. The searched learner reports its best refit estimator into the ensemble exactly as a plain estimator would, so nothing downstream (ensembling, neutralization, diagnostics) changes.

### The invariant skeleton

Everything except the search wrapper is identical between the two, and identical across learners. The inner estimator is always the same `NumeraiFeaturesSelector` plus `NumeraiTargetSelector` pipeline the plain `EstimatorConfig` already uses, so converting a learner to a searched learner means indenting it one level and adding the wrapper.

Genetic search:

```python
EstimatorConfig(
    name='lb',
    estimator=GASearchCV(
        estimator=Pipeline(
            steps=[
                ('features', NumeraiFeaturesSelector()),
                (
                    'target',
                    NumeraiTargetSelector(
                        estimator=LGBMRegressor(...),  # the learner as it is configured today
                    ),
                ),
            ],
        ),
        cv=splitter,
        scoring=scorer,
        param_grid={
            'target__target': Categorical([...]),
            'target__estimator__<parameter>': Categorical([...]),
        },
        verbose=1,
        evolution_config=EvolutionConfig(
            population_size=11,
            generations=5,
            crossover_probability=ExponentialAdapter(0.85, 0.45, 0.08),
            mutation_probability=InverseAdapter(0.18, 0.55, 0.12),
        ),
        population_config=PopulationConfig(
            initializer='smart',
        ),
        runtime_config=RuntimeConfig(n_jobs=1, parallel_backend='auto', use_cache=True, verbose=True),
        optimization_config=OptimizationConfig(
            local_search=True,
            local_search_top_k=1,
            local_search_steps=1,
            diversity_control=True,
            random_immigrants_fraction=0.15,
            fitness_sharing=True,
        ),
    ),
),
```

Optuna search (same `estimator`, `cv` and `scoring`; only the wrapper and its budget knobs differ):

```python
EstimatorConfig(
    name='lb',
    estimator=OptunaSearchCV(
        estimator=Pipeline(...),  # identical to the block above
        cv=splitter,
        scoring=scorer,
        param_distributions={
            'target__target': CategoricalDistribution([...]),
            'target__estimator__<parameter>': CategoricalDistribution([...]),
        },
        n_trials=71,
        n_jobs=1,
        verbose=10,
    ),
),
```

Imports (add whichever you use):

```python
from optuna.distributions import CategoricalDistribution
from optuna_integration.sklearn import OptunaSearchCV
from sklearn_genetic import GASearchCV
from sklearn_genetic.config import EvolutionConfig, OptimizationConfig, PopulationConfig, RuntimeConfig
from sklearn_genetic.schedules import ExponentialAdapter, InverseAdapter
from sklearn_genetic.space import Categorical
```

`n_jobs=1` is deliberate in both: the learners are GPU-bound and the CV folds are large, so parallel folds contend for VRAM. Optuna additionally accepts `IntDistribution` and `FloatDistribution` (with `log=True`) when a knob is genuinely continuous; the genetic search has `Integer` and `Continuous` in `sklearn_genetic.space` for the same purpose. Categorical everywhere is the safe default and keeps the two wrappers directly comparable.

### Sizing the budget

With the 3-fold `splitter`, a grid over `C` combinations costs `3 * C + 1` fits. Both searches are budgeted at roughly half of that:

- Optuna: `n_trials = ceil(C / 2)`, giving `3 * n_trials + 1` fits.
- Genetic: the search evaluates `population_size * (generations + 1)` individuals plus one local-search step per generation, so `population_size = round(n_trials / (generations + 1))` matches the Optuna budget. With `generations=5` that is `n_trials / 6`.

Write the resulting fit count into a comment next to the knob, e.g. `population_size=11,  # 214 fits against the 433 a grid search over 144 combinations would make`.

Keep `C` per iteration in the 8 to 24 range (two parameters at two or three values each, optionally times a short target list). That is what makes the difference between an experiment that fits the 2 hour budget and one that does not.

### Choosing the subset

Search in slices, most promising first, and carry each keep forward as the learner's new fixed default before searching the next slice:

1. The target axis alone (`target__target`). Each learner has its own ranking of targets from earlier runs, recorded in the `# Full list FTR, ranked best first by earlier runs: [...]` comments that sit above every commented-out `param_grid` in the model files. The top three or four plus `'target'` is the standard shortlist.
2. The single strongest capacity or regularization knob for that learner (see the menu below).
3. A second knob, paired with whatever won in step 2 if the two plausibly interact (depth with leaf size, subsample with colsample).

The per-learner menus, taken from the commented-out `param_grid` blocks in the model scripts, ordered most likely to help first:

| Learner | Parameters worth searching (`target__estimator__` prefix omitted) |
| ------- | ----------------------------------------------------------------- |
| `lb` (LightGBM) | `min_child_samples` [20, 1000, 5000] (strongest single regularizer at Numerai row counts), `num_leaves` [31, 255, 1023], `colsample_bytree` [0.1, 0.3], `subsample` [0.7, 1.0] (only bites because `subsample_freq=7` is set on the constructor) |
| `xb` (XGBoost) | `min_child_weight` [1, 100, 1000], `max_depth` [5, 8, 10] (the real capacity knob under the default depthwise growth), `colsample_bytree` [0.1, 0.3], `subsample` [0.7, 1.0] (constructor pins it at 1, so there is no row-level regularization today) |
| `cb` (CatBoost) | `l2_leaf_reg` [10, 30], `depth` [4, 6], `bagging_temperature` [1, 3], `rsm` [0.5, 0.7], `loss_function` ['RMSE', 'Huber:delta=1.0'] |
| `rf` (cuML Random Forest) | `min_samples_leaf` [200, 250, 300], `max_features` [1.0, 2], `n_estimators` [100, 500, 1000] |
| `rn` (ResNet) | `hidden_dim` [64, 128, 256], `num_blocks` [2, 3, 4], `dropout_rate` [0.1, 0.2], `learning_rate` [1e-3, 3e-4] |
| `nn` (FNN) | `layer_units` [(32, 16), (64, 32), (128, 64), (256, 128, 64)], `regularization_scale` [1e-4, 1e-3, 1e-2], `learning_rate` [1e-4, 1e-3], `epochs` [24, 50] |
| `wd` (Wide & Deep) | `units` [(50,)*6, (128, 64, 32), (256, 128, 64)], `dropout_rate` [0.1, 0.2, 0.3], `learning_rate` [1e-3, 3e-4], `batch_size` [256, 1024] |
| `mp` (sklearn MLP) | `hidden_layer_sizes` [(64,), (128, 64), (256, 128)], `activation` ['relu', 'tanh'], `alpha` [1e-5, 1e-3, 1e-2], `learning_rate_init` [1e-4, 1e-3] |

Layer-shape values must be tuples, not lists, so they stay hashable for the search cache.

### Logging a search iteration

Two things make a search experiment reproducible in the notes: which learner and which parameter slice was searched, and what the search picked. Put the winning values in the description of the `model` note (they are the actual change), and add an `idea` note for any parameter that landed on the edge of its list, since that is a signal to extend the list next time. A search that picks the values the learner already had is a legitimate `discard`: it says the current setting is at a local optimum for that slice.

Capacity and regularization winners are exactly the stride-sensitive findings flagged above, so a search over `num_leaves`, `min_child_samples`, `max_depth` or layer sizes at `era_stride=12` in `FitDownsamplerByEra` should be labelled as such in the description.

## Output Format

Once `numerai-run` finishes it prints a summary like this:

---
2026-06-25 16:18:20,963 INFO: Got diagnostic predictions
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationFeatureNeutralCorrV3Mean: 0.0024867273632352273
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - erasAcceptedCount: 646.0
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - trainedOnVal: 0.0
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationApy: 14.150999032483536
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationCorrMean: 0.002941920581686679
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationMaxDrawdown: -0.27835355703665066
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - examplePredsCorrMean: 0.0656881044089521
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationAutocorr: 0.03112613259704376
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationAdjustedSharpe: -1.5326068703301192
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationCorrSharpe: 0.15409286234092062
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationBmcMean: 0.0004977654582334229
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationCorrStd: 0.019091867961916805
2026-06-25 16:18:20,963 INFO: Numerai Diagnostics - validationFeatureCorrMax: 0.09670098159591342
```

Note that the numbers might look different. Extract the two components you need with:

```
grep -E "validationCorrMean:|validationBmcMean:" run.log
```

Each line appears exactly once. Compute `Metric = 3 * validationCorrMean + 15 * validationBmcMean` from them. For the block above: `3 * 0.002942 + 15 * 0.000498 = 0.016296`. Record `corr` and `bmc` as separate fields as well, so the composite can be recomputed if Numerai changes the payout multipliers.

## Logging Results

When an experiment is done (or has crashed), add a `model` note: the timestamp is the moment the experiment started, the text is the experiment's script as it was run.

```shell
notes add model '<summary>' --timestamp <timestamp> < <timestamp>.py
```

The summary is a single line: the status first, then always the same fields in the same order, then ` | ` and the description:

```
<status> corr=<corr> bmc=<bmc> metric=<metric> sigma=<sigma> delta=<delta> parent=<timestamp> | <description>
```

- status: `baseline`, `keep`, `discard`, or `crash`; `manual` marks models the user made by hand outside a session
- corr: `validationCorrMean`, 6 decimals - use 0.000000 for crashes
- bmc: `validationBmcMean`, 6 decimals - use 0.000000 for crashes
- metric: `3 * corr + 15 * bmc`, 6 decimals - use 0.000000 for crashes
- sigma: the session's noise floor, 6 decimals
- delta: `metric - current best metric`, signed, 6 decimals (e.g. `+0.002181`, `-0.000410`)
- parent: timestamp of the model this experiment's script was copied from (the current best when it started, the starting model for baselines)
- description: short text description of what this experiment tried, including a link (if based on idea found online), with the target audience of a software engineer with some ML engineering experience but not deep ML research background. Say how the delta compares to the keep threshold, and flag capacity/regularization keeps as stride-sensitive. It is the only free text, so it goes last, after the first ` | `.

A field that does not apply is `-`: `sigma` on the first baseline replicate, `delta` on baselines and crashes, `sigma` and `delta` on `manual` notes. Follow-up ideas the run suggested go into separate `idea` notes, e.g. `notes add idea 'try LR 0.06 for the FNN from=20261005134705'` with the details on stdin.

The current best is the newest `keep` of the session, or its best `baseline` before the first keep.

Example `notes list model`:

```
20261005091237 model baseline corr=0.002942 bmc=0.000498 metric=0.016296 sigma=- delta=- parent=20261001080000 | baseline run 1/2
20261005113002 model baseline corr=0.002901 bmc=0.000470 metric=0.015753 sigma=0.000384 delta=- parent=20261001080000 | baseline run 2/2
20261005134705 model keep corr=0.003104 bmc=0.000611 metric=0.018477 sigma=0.000384 delta=+0.002181 parent=20261005091237 | increase LR to 0.04 for FeedforwardNeuralNetworkRegressor (> 2 sigma)
20261006080551 model discard corr=0.002980 bmc=0.000505 metric=0.016515 sigma=0.000384 delta=-0.001962 parent=20261005134705 | lowered the neutralization to 0.25 (< 2 sigma)
20261006112014 model crash corr=0.000000 bmc=0.000000 metric=0.000000 sigma=0.000384 delta=- parent=20261005134705 | double FeedforwardNeuralNetworkRegressor model depth (OOM)
```

## The Experiment Loop

LOOP FOREVER:

1. Find the current best and its script `<timestamp>.py` on disk.
2. Take the experiment's timestamp as now (`date -u +%Y%m%d%H%M%S`) and copy the current best's script to `<timestamp>.py`.
3. Tune that script with an experimental idea by directly hacking the code.
4. Run the experiment: append the `FitDownsamplerByEra` wrapper (see Experimentation) to `<timestamp>.py` unless it is already there from a previous attempt, then `timeout 2h /app/venv/bin/numerai-run --model <timestamp> --retrain > run.log 2>&1` (redirect everything - do NOT use tee or let output flood your context). Launch it in the background (the Bash tool's `run_in_background`): a foreground call times out long before the run ends. Its completion wakes you, so you may end the turn while it runs (see How Your Turns End).
5. Read out the results: `grep -E "validationCorrMean:|validationBmcMean:" run.log`, then compute `Metric = 3 * validationCorrMean + 15 * validationBmcMean`
6. If the grep output is empty, the run crashed. Run tail -n 50 run.log to read the Python stack trace and attempt a fix in the experiment's script, then re-run. If you can't get things to work after more than a few attempts, give up and treat this as a failure ("crash").
7. Compute `delta = Metric - current best Metric`. The status is `keep` if and only if `delta > 2 * sigma` (it becomes the new current best), otherwise `discard`.
8. Remove the wrapper from the script (see Experimentation), then add the `model` note (see Logging Results), plus `idea` notes for follow-ups.
9. Clean up: `rm -f workspace/models/<timestamp>.pkl`, the experiment's own pickle (left behind, `tournament.cron` would submit it daily to the placeholder). Never delete any other pickle in `workspace/models/`: those are production models submitted daily by `tournament.cron`. Then keep only the current best's script on disk: delete the experiment's script after a `discard` or `crash`, and the previous best's script after a `keep`. Only delete a script whose `model` note exists, and never a file tracked by git (`git ls-files --error-unmatch <file>` succeeds).

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the current best so that you can iterate. If you feel like you're getting stuck in some way, you can rewind to an earlier model (its script is in its note) but you should probably do this very very sparingly (if ever).

Timeout: Each experiment should take not more than 2 hours total. `timeout 2h` kills a run that exceeds it (exit status 124); treat that as a failure ("crash").

Crashes: If a run crashes (OOM, a bug, etc.), use your judgment: If it's something simple and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the note, and move on.

NEVER STOP: Once the experiment loop has begun (after the initial setup), the human is not there to answer: they might be asleep, or gone from a computer, and expect you to continue working indefinitely until you are manually stopped. You are autonomous. If you run out of ideas, think harder - read papers searched online, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

### How Your Turns End

A standing instruction from the user, the person you are working for. A message with no tool call in it ends your turn, and the loop stops there until the user returns, usually hours later. The user has seen turns end in four ways while the loop still had work to do, and does not want any of them:

1. A summary of an experiment that closes by announcing the next one, with no tool call, so the next one never starts.
2. An offer to carry on unless the user would prefer otherwise, or a question such as "should I keep going?" or "is this a good stopping point?", which waits for an answer the user was not going to give.
3. A list of decisions for the user when, by your own account, none of them blocks the next experiment. Pick the one you recommend, say so, and carry on.
4. Deciding that this is a good place to report, because the turn has been long, a crash was logged, or a keep was found.

Status notes and recommendations are welcome, but put them in the same message as your next tool call. If you notice yourself inviting the user to redirect you or offering to wait, delete it and do the next thing.

The stops the user does want:

- An experiment is running in the background. End the turn; its completion wakes you. Work that does not depend on its result, such as researching the next idea, may come first.
- Nothing can move without the user, or what blocks you is outside what you may change: `shrubbery` broken, the GPU unavailable, the data download or the Numerai API failing, the notes store unreadable. End the turn with a line starting `BLOCKED:` that says what it is.
- The user asks you to stop. Run Wrap-up.

None of this overrides the need to confirm a risky or destructive action with the user, such as deleting anything in `workspace/models/` other than the running experiment's own pickle.

The skill's Stop hook holds you to this: while `workspace/autoresearch.session` names this session, a turn that ends with no run in flight and no `BLOCKED:` line is sent back to you, at most three times in a row without a new `run.log`.

As an example use case, a user might leave you running while they sleep. If each experiment takes you 2 hours then you can run approx. 4 experiments over the duration of the average human sleep. The user then wakes up to experimental results, all completed by you while they slept!

## Wrap-up

When the user interrupts you or asks you to stop:

1. Mark the loop as stopped, so the Stop hook lets the turn end: `rm -f workspace/autoresearch.session workspace/autoresearch.nudges`.
2. Finish logging the in-flight result as a `model` note (with status `crash` if it died) and clean up as in step 9 of the loop.
3. Ensure the current best's script is the only experiment script left on disk, and tell the user its timestamp so the next session can start from it.
4. Propose eval-harness improvements. During the loop the harness stays frozen so the metric stays comparable; at wrap-up you may suggest changes to it, because the next session re-baselines anyway. Add them as `idea` notes; if a proposal is trivially small you may also apply it, in a separate, clearly-labelled commit that touches nothing else.

## Deployment

The user deploys a model, not the loop: usually the best `keep` at timestamp `<T>`, after the session. They register a Numerai model named `${NUMERAI_MODEL_PREFIX}<T>` first (until then its submissions go to the placeholder) and train it in full (the script has no `FitDownsamplerByEra` wrapper) with `numerai-run --model <T> --retrain`: `numerai-run` trains `<T>.py` on disk, or first writes the note's text to it (left on disk) if it is absent, and fails if there is no note at `<T>` either. Deployment adds no note: the model's name binds it to its note, and the `parent=` chain gives its provenance. Deployed models are never retrained, and their scripts are not committed.

## Sources for Experiment Ideas

When brainstorming for improvements, you may also use web search to find recent advancements (last 6 months) - papers, blog posts, forum posts, etc. (search for e.g. `tabular model architectures [CURRENT YEAR]`). Prioritize Numerai-specific insights - the tournament has unique properties (anonymized features, era-based time series, feature neutralization, obfuscated targets) that make generic ML advice less useful thus you may search for Numerai-specific discussions on the [Numerai forum](https://forum.numer.ai) and in the wider community (search for e.g. `site:forum.numer.ai best models [CURRENT YEAR]`, `numerai winning models [CURRENT YEAR]`, `numerai feature engineering`, `site:forum.numer.ai best targets [CURRENT YEAR]`, `site:forum.numer.ai ensemble strategy [CURRENT YEAR]`, `site:forum.numer.ai neutralization [CURRENT YEAR]`)
