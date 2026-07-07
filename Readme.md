# rtree-hparam-sandbox

A Streamlit app for tuning Decision Tree **Regressor** hyperparameters and watching how they change the fitted curve and tree structure in real time.

This is the regression counterpart to my classification tree sandbox. Same underlying idea — regression trees have the same overfitting knobs (`max_depth`, `min_samples_split`, `min_samples_leaf`), but instead of a decision boundary you get a step-function curve trying to approximate a noisy sine wave. It's actually a really good way to *see* what "the tree memorized the training data" looks like versus "the tree found the general trend."

## What it does

- Generates a noisy sine wave dataset (`y = sin(X) + noise`) as a stand-in for any real-valued regression problem
- Lets you tune:
  - `max_depth` — maximum depth of the tree
  - `min_samples_split` — minimum samples required to split an internal node
  - `min_samples_leaf` — minimum samples required at a leaf node
  - `max_leaf_nodes` — caps the total number of leaf nodes (alternative to depth-based limiting)
  - `criterion` — the function used to measure split quality (`squared_error`, `friedman_mse`, `absolute_error`, `poisson`)
  - `splitter` — strategy for choosing the split at each node (`best` evaluates all possible splits; `random` picks a random split point)
  - `min_impurity_decrease` — a node only splits if the impurity decrease exceeds this threshold
  - `max_features` — number of features to consider when looking for the best split (`None`, `sqrt`, `log2`)
- Fits a `DecisionTreeRegressor` and shows:
  - the raw data points plus the tree's predicted curve, so you can see the blocky/step-like nature of tree-based regression
  - the actual tree structure via `plot_tree`

## Running it locally

```bash
git clone https://github.com/mohitraj3697/rtree_hparam_sandbox.git
cd rtree-hparam-sandbox
pip install -r requirements.txt
streamlit run main.py
```

Opens at `localhost:8501`.

## What to look for

- Crank `max_depth` way up (say, 10) and the prediction curve starts hugging every noisy wiggle in the data — classic overfitting, and you can see it directly in the plot instead of just reading a bad test score
- Push `max_depth` down to 1 or 2 and the curve turns into a few flat steps — underfitting, the tree can't capture the sine shape at all
- `min_samples_leaf` is a nice one to play with alongside depth — even with a high max depth, raising this forces bigger, smoother steps since each leaf needs more data to exist
- Try `max_leaf_nodes` as an alternative to `max_depth` — limiting leaf nodes to say 5 or 10 gives you direct control over model complexity
- Switch `criterion` to `absolute_error` and compare how the curve shape changes versus `squared_error` — MAE is less sensitive to outliers
- Set `splitter` to `random` to see how randomized splits produce a different (often smoother) curve even at the same depth
- Bump `min_impurity_decrease` up from 0 to skip marginal splits that don't meaningfully improve prediction
- With a single feature dataset `max_features` won't change much, but on higher-dimensional data it's crucial for controlling variance

## Notes

- The regressor is fit and predicted on the same generated data every run — there's no train/test split here, so this is purely for building visual intuition about overfitting, not a benchmark
- Dataset re-generates with a fixed `random_state`, so it's the same sine wave every time the app reloads — makes it easier to compare different hyperparameter settings side by side

## Why this exists

Wanted a way to actually watch a regression tree overfit or underfit instead of just tuning `max_depth` by trial and error against an RMSE number. Seeing the prediction curve turn jagged makes the bias-variance tradeoff click a lot faster than a metric does.

## License

MIT