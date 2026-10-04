# Numerai scoring facts and attribution pitfalls

Living reference for the `numerai-evaluation` skill. **Every fact below carries the date it was
last verified. Re-verify against the sources in step 1 of the skill before relying on it, and update
this file (with the new date) when something changed.**

## Scoring and payout (verified 2026-10-04)

| From | Main target (behind CORR / MMC) | Payout formula | Source |
|---|---|---|---|
| 2024-01-02 | Cyrus-20 (`target_cyrus_20`) | 0.5·CORR20v2 + 2·MMC | forum / blog |
| 2026-01-01 | Ender-20 (`target_ender_20`), data v5.2 "Faith II" | 0.75·CORR20v2 + 2.25·MMC | forum "New Target for Payouts and Data V5.2 - Faith II", blog "Numerai Monthly … 2026 Payout Updates" |
| round 1343 (2026-08-28) | Ender-60 (`target_ender_60`) for CORR, MMC **and BMC** | 3·CORR60 + 15·MMC60 | docs scoring page ("Ender-60 scoring cutover at round 1343"); payout multipliers from the API |

- Sources to check: `https://docs.numer.ai/numerai-tournament/scoring` (most current),
  `https://docs.numer.ai/numerai-tournament/data` (what `target` aliases),
  `https://forum.numer.ai` announcements, `https://blog.numer.ai` (Numerai Monthly).
  `https://docs.numer.ai/numerai-tournament/scoring/definitions` was **stale** on 2026-10-04 (still
  named `target_cyrus_20` / `target_jerome_60`) — never trust it alone.
- `numerai-scores --help` also carries a payout history; it is code, so it can lag announcements.

## Metrics (verified 2026-10-04)

| Metric | Horizon (final at day) | Role |
|---|---|---|
| `v2_corr20` (CORR20v2), `mmc` | 20 | Paid until round 1342; early indicator now |
| `corr60`, `mmc60` | 60 | Paid from round 1343 |
| `bmc` | **60** | Contribution after neutralizing to stake-weighted benchmark models; best single gauge of unique, regime-robust signal; not paid |
| `fnc_v3`, `cort20` (teager), `corj60` (jerome), `season_score` | 20 / 60 | Auxiliary |
| `corr_w_meta_model` | daily | Uniqueness (low = orthogonal to the crowd) |
| `apcwnm` / `mcwnm` | — | Average / max correlation with other submissions |

- 60-day metrics (incl. BMC) are final only ~84 calendar days after the round. For changes younger
  than that, BMC is partial: use it with an explicit caveat and lean on final 20-day metrics.
- Percentiles rank against all submissions and swing with the crowd. For a heavily neutralized
  family they were anti-correlated (−0.4…−0.6) with the example model's percentile while raw corr was
  uncorrelated — percentile moves were regime artefacts. Attribute on values.

## `target` alias per data version (verified on the files 2026-10-04)

| Data | `target` is identical to |
|---|---|
| v5.0 | `target_cyrusd_20` |
| v5.2 | `target_ender_20` |
| v5.3 | `target_ender_60` |

A data-version bump silently changes what anything trained on `target` (or on target index 0, since
the target list is sorted) learns — effective at the next retrain. Verify the alias for any new
version: correlation 1.0 / identical values between `target` and one named target.

## Regime references (verified 2026-10-04)

- `integration_test` — Numerai's example model: feature-exposed, tracks the "feature-momentum" regime.
- `v53_lgbm_ender60` (benchmark trained on the current payout target; name changes with data version
  and target — look up the current one, e.g. `v52_lgbm_ender60` also exists).

## Noise (measured 2026-10-04 on the family)

- Rounds are daily but scoring windows overlap: ~28 calendar days ≈ one independent 20-day
  observation, ~84 days ≈ one 60-day observation.
- Std of 28-day block means of `v2_corr20` ≈ 0.008; of 84-day block means of `bmc` ≈ 0.005.
  With ±42-day windows almost no single event reached |z| ≥ 2 — expect most attributions to be
  "suggestive" at best, and say so.

## Mechanics that decide when a change can show up

- **Config changes take effect only at the next retrain** (cron runs inference only), i.e. from the
  first round whose staking closes after the retrain — the `Date` of the Experiments Table row, or
  the end of the training run in `workspace/logs/`.
- **Shared-library (shrubbery) inference-path changes take effect immediately for all models**
  without any table row (cron pulls the latest image). They can also break unpickling of old models,
  which shows up as missed rounds. Family-wide swings without a table row may have this cause.
- numerapi re-downloads a data file when its size differs from the server's (not by content) — a new
  data version arrives on the next run, retrain or not.

## Method pitfalls seen before (2026-10)

- Co-timed changes cannot be separated — say "confounded" rather than picking one.
- A retrain with an effectively unchanged config is a natural control: a performance swing right
  after it points to regime (e.g. `neutralization_cap` 50 → None was a no-op with 42 features;
  `learning_schedule` defaults to `None`).
- Library defaults vs config: check whether a new option is actually enabled in each config at the
  time of the retrain (e.g. `refit` in `CombinatorialEnsembler` defaults to `False`).
- Ranks in Numerai's reports list follow MMC-20; they agree only weakly (≈0.4 rank corr) with BMC and
  with the 60-day payout metrics.
