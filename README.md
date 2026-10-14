# Legion

Nothing to see here, move along.

## A/B Experiments Planned for Manual Run by the User

This section is not standard project documentation - it is a living collection of user's ideas, experiments to try by the user (not the coding agent), and research links covering: model architectures, AutoML tools, metrics priorities, feature selection strategies, ensembling approaches, hyperparameter ranges, and neutralization techniques.

Random ideas:

- Add parameter to override `small`
- FractalNet?
- Enrich ensemble but with `jasper_60` / `teager2b_60`
- Bring back `RidgeCV(alphas=np.logspace(-4, 4, 20))` but without downsampling
- [Numerai MCP](https://docs.numer.ai/numerai-tournament/api#numerai-mcp)
- [GitHub: rnop/numerai-mcp-autoresearch](https://github.com/rnop/numerai-mcp-autoresearch)

Feature Selection:

- [successor to "BorutaShap"?](https://github.com/ThomasBury/arfs)
- [Towards Data Science: Tune Your Scikit-learn Model Using Evolutionary Algorithms (applying sklearn-genetic-opt)](https://towardsdatascience.com/tune-your-scikit-learn-model-using-evolutionary-algorithms-30538248ac16)
- May be relevant for the models which do not have feature selection built in (i.e. neural networks)
- Applied only on the additional features (rather than all) from medium or fncv3_features
- take x% features that are most correlated to the target variable and for rest use dimensionality reduction techniques to integrate almost all features into your model

Later:

- Replace the ensemble members' `.clip(0.0, 1.0)` with a per-era rank and make `mix_by_sum_and_rank` rank per era in all four numerai model scripts (both clip sites together, since fit drives member selection and predict drives inference), because clipping flattened 58.6% of a wide-scaled member onto the endpoints and skewed the mix (0.878/0.942 versus 0.948/0.948 when ranked first); keep mix_by_sum_and_rank's rank, since rank is non-linear and neutralize is linear in the predictions, and keep the neutralizer's final per-era rank, now the only thing guaranteeing [0, 1].
- Concatenated training and validation sets before CV?
- If era-aware cross-validation splitter & scorer cause issues then dropping eras can be an alternative (era embargo larger than 4 weeks / 20 days makes sense only if you use target which operates on 12 weeks / 60 days)
- Better NN architectures: TabM, TabNet, FT-Transformer (see `pytorch-tabular` for the latter two); Findings in [Why do tree-based models still outperform deep learning on tabular data? (Grinsztajn 2022)](https://arxiv.org/pdf/2207.08815) would suggest: 1. using FT-Transformer, 2. embeddings are more important to NN-based models, 3. putting feature selection in front of NNs could help (it is also what TabM does - it encourages selective feature use and ensembles subnetworks); Of these FT-Transformer is most suitable for distillation & transfer/continuous learning (though for the latter application TabNet might be more robust to regime shifts)

## Experiments Table

Filled in by the `numerai-autoresearch` skill (and by the user for production retrains); read by the `numerai-evaluation` skill. `Date` is when the row's model finished training, as an ISO 8601 date-time in UTC (`YYYY-MM-DDTHH:MM:SSZ`) - for a production retrain, when the change went live. `Metric = 3 * Corr + 15 * BMC` (mirrors the payout `3 * CORR60 + 15 * MMC60`, BMC standing in for MMC), where `Corr` is
`validationCorrMean` and `BMC` is `validationBmcMean` from the Numerai diagnostics. A change is kept
only when `delta = Metric - current best > 2 * sigma`, with `sigma` measured from repeated baseline
runs at the start of each session and stated here:

sigma = (not yet measured), keep threshold: delta > (not yet measured)

| Date | Commit | Corr | BMC | Metric | Status | Description | Ideas |
| ---- | ------ | ---- | --- | ------ | ------ | ----------- | ----- |
