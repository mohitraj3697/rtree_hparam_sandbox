import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import plot_tree

st.title("Regression Tree Sandbox")

st.sidebar.header("Hyperparameters")

max_depth = st.sidebar.slider("Max Depth", 1, 20, 3)
min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
min_samples_leaf = st.sidebar.slider("Min Samples Leaf", 1, 20, 1)

max_leaf_nodes_toggle = st.sidebar.checkbox("Limit Max Leaf Nodes", value=False)
max_leaf_nodes = None
if max_leaf_nodes_toggle:
    max_leaf_nodes = st.sidebar.slider("Max Leaf Nodes", 2, 50, 10)

criterion = st.sidebar.selectbox(
    "Criterion",
    options=["squared_error", "friedman_mse", "absolute_error", "poisson"],
    index=0,
)

splitter = st.sidebar.selectbox(
    "Splitter",
    options=["best", "random"],
    index=0,
)

min_impurity_decrease = st.sidebar.slider(
    "Min Impurity Decrease", 0.0, 0.5, 0.0, step=0.01
)

max_features_option = st.sidebar.selectbox(
    "Max Features",
    options=["None", "sqrt", "log2"],
    index=0,
)
max_features = None if max_features_option == "None" else max_features_option

run = st.sidebar.button("Run")

if run:
    np.random.seed(42)
    X = np.sort(5 * np.random.rand(80, 1), axis=0)
    y = np.sin(X).ravel() + np.random.normal(0, 0.1, X.shape[0])

    regressor = DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_leaf_nodes=max_leaf_nodes,
        criterion=criterion,
        splitter=splitter,
        min_impurity_decrease=min_impurity_decrease,
        max_features=max_features,
    )
    regressor.fit(X, y)

    X_test = np.arange(0.0, 5.0, 0.01)[:, np.newaxis]
    y_pred = regressor.predict(X_test)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(X, y, s=20, edgecolor="black", c="darkorange", label="data")
    ax.plot(X_test, y_pred, color="cornflowerblue", label="prediction", linewidth=2)
    ax.set_xlabel("Data (X)")
    ax.set_ylabel("Target (y)")
    ax.set_title("Decision Tree Regression")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Tree Structure")
    fig_tree, ax_tree = plt.subplots(figsize=(12, 8))
    plot_tree(regressor, filled=True, feature_names=["X"], ax=ax_tree)
    st.pyplot(fig_tree)