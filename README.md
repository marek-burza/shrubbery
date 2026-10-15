# Legion

Nothing to see here, move along.

## A/B Experiments Planned for Manual Run by the User

This section is not standard project documentation - it is a living collection of user's ideas, experiments to try by the user (not the coding agent).

- [GitHub: rnop/numerai-mcp-autoresearch](https://github.com/rnop/numerai-mcp-autoresearch)

Feature Selection:

- [successor to "BorutaShap"?](https://github.com/ThomasBury/arfs)
- [Towards Data Science: Tune Your Scikit-learn Model Using Evolutionary Algorithms (applying sklearn-genetic-opt)](https://towardsdatascience.com/tune-your-scikit-learn-model-using-evolutionary-algorithms-30538248ac16)
- May be relevant for the models which do not have feature selection built in (i.e. neural networks)
- Applied only on the additional features (rather than all) from medium or fncv3_features
- take x% features that are most correlated to the target variable and for rest use dimensionality reduction techniques to integrate almost all features into your model

Later:

- Concatenated training and validation sets before CV?
