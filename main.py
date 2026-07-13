"""
ML Model Comparison Dashboard
------------------------------
A Streamlit app that lets you pick a classifier, tune its hyperparameters,
and instantly see how the decision boundary and accuracy change.

Run with:
    streamlit run ml_model_dashboard.py

Requires:
    pip install streamlit scikit-learn matplotlib numpy
"""

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.datasets import make_moons, make_circles, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(page_title="ML Model Comparison Dashboard", layout="wide")

MODELS = {
    "Logistic Regression": {
        "icon": "📈",
        "blurb": "Linear decision boundary. Fast, interpretable, struggles with non-linear data.",
    },
    "Decision Tree": {
        "icon": "🌳",
        "blurb": "Splits data with axis-aligned rules. Prone to overfitting if too deep.",
    },
    "Random Forest": {
        "icon": "🌲",
        "blurb": "Ensemble of trees. Smoother boundaries, more robust than a single tree.",
    },
    "SVM": {
        "icon": "🧮",
        "blurb": "Finds a max-margin boundary. Kernel trick handles non-linear data well.",
    },
    "KNN": {
        "icon": "📍",
        "blurb": "Classifies by nearest neighbors. Simple, but sensitive to noisy data.",
    },
}

# --------------------------------------------------------------------------
# Session state (controls which "screen" we're on)
# --------------------------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "select"
if "model" not in st.session_state:
    st.session_state.model = None


def go_to_detail(model_name):
    st.session_state.model = model_name
    st.session_state.page = "detail"


def go_to_select():
    st.session_state.page = "select"


# --------------------------------------------------------------------------
# Dataset loading (shared across both screens, controlled from sidebar)
# --------------------------------------------------------------------------
def load_dataset(name, n_samples, noise):
    if name == "Moons (non-linear)":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    elif name == "Circles (non-linear)":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=42)
    else:  # Iris (2 features, linearly separable-ish, 3 classes)
        data = load_iris()
        X, y = data.data[:, :2], data.target
    return X, y


def prepare_data(X, y, test_size):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test


# --------------------------------------------------------------------------
# Decision boundary plot
# --------------------------------------------------------------------------
def plot_decision_boundary(model, X_train, y_train, X_test, y_test, title):
    X_all = np.vstack([X_train, X_test])
    x_min, x_max = X_all[:, 0].min() - 0.5, X_all[:, 0].max() + 0.5
    y_min, y_max = X_all[:, 1].min() - 0.5, X_all[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
    ax.scatter(
        X_train[:, 0], X_train[:, 1], c=y_train, cmap="coolwarm",
        edgecolors="k", s=40, label="Train", marker="o"
    )
    ax.scatter(
        X_test[:, 0], X_test[:, 1], c=y_test, cmap="coolwarm",
        edgecolors="k", s=70, label="Test", marker="^"
    )
    ax.set_title(title)
    ax.set_xlabel("Feature 1 (scaled)")
    ax.set_ylabel("Feature 2 (scaled)")
    ax.legend(loc="upper right")
    return fig


# --------------------------------------------------------------------------
# Build model from hyperparameters chosen per-model
# --------------------------------------------------------------------------
def build_model(model_name, params):
    if model_name == "Logistic Regression":
        return LogisticRegression(C=params["C"], penalty=params["penalty"], solver="liblinear")
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=params["max_depth"], min_samples_split=params["min_samples_split"],
            random_state=42,
        )
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"], max_depth=params["max_depth"],
            random_state=42,
        )
    if model_name == "SVM":
        return SVC(C=params["C"], kernel=params["kernel"], gamma=params["gamma"])
    if model_name == "KNN":
        return KNeighborsClassifier(
            n_neighbors=params["n_neighbors"], weights=params["weights"]
        )
    raise ValueError(f"Unknown model: {model_name}")


def render_hyperparam_controls(model_name):
    """Renders sliders/selects in the sidebar specific to the chosen model."""
    params = {}
    st.sidebar.subheader("Hyperparameters")

    if model_name == "Logistic Regression":
        params["C"] = st.sidebar.slider("C (inverse regularization strength)", 0.01, 10.0, 1.0, 0.01)
        params["penalty"] = st.sidebar.selectbox("Penalty", ["l1", "l2"])

    elif model_name == "Decision Tree":
        params["max_depth"] = st.sidebar.slider("Max depth", 1, 20, 5)
        params["min_samples_split"] = st.sidebar.slider("Min samples split", 2, 20, 2)

    elif model_name == "Random Forest":
        params["n_estimators"] = st.sidebar.slider("Number of trees", 10, 300, 100, 10)
        params["max_depth"] = st.sidebar.slider("Max depth", 1, 20, 5)

    elif model_name == "SVM":
        params["kernel"] = st.sidebar.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"])
        params["C"] = st.sidebar.slider("C (regularization)", 0.01, 10.0, 1.0, 0.01)
        gamma_mode = st.sidebar.radio("Gamma", ["scale", "auto", "custom"], horizontal=True)
        if gamma_mode == "custom":
            params["gamma"] = st.sidebar.slider("Gamma value", 0.001, 5.0, 0.1, 0.001)
        else:
            params["gamma"] = gamma_mode

    elif model_name == "KNN":
        params["n_neighbors"] = st.sidebar.slider("Number of neighbors (k)", 1, 30, 5)
        params["weights"] = st.sidebar.selectbox("Weights", ["uniform", "distance"])

    return params


# --------------------------------------------------------------------------
# SCREEN 1: Model selection
# --------------------------------------------------------------------------
def render_selection_screen():
    st.title("🔍 ML Model Comparison Dashboard")
    st.write(
        "Pick a model below to explore how its hyperparameters shape the "
        "decision boundary on a 2D dataset."
    )
    st.divider()

    cols = st.columns(len(MODELS))
    for col, (name, info) in zip(cols, MODELS.items()):
        with col:
            st.markdown(f"### {info['icon']} {name}")
            st.caption(info["blurb"])
            if st.button("Select", key=f"select_{name}", use_container_width=True):
                go_to_detail(name)
                st.rerun()


# --------------------------------------------------------------------------
# SCREEN 2: Model detail / visualization
# --------------------------------------------------------------------------
def render_detail_screen():
    model_name = st.session_state.model

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.title(f"{MODELS[model_name]['icon']} {model_name}")
        st.caption(MODELS[model_name]["blurb"])
    with top_right:
        if st.button("⬅ Back to model selection", use_container_width=True):
            go_to_select()
            st.rerun()

    # --- Sidebar: dataset controls (shared) ---
    st.sidebar.header("Dataset")
    dataset_name = st.sidebar.selectbox(
        "Dataset", ["Moons (non-linear)", "Circles (non-linear)", "Iris (2 features)"]
    )
    n_samples = st.sidebar.slider("Number of samples", 50, 1000, 300, 50)
    noise = st.sidebar.slider("Noise", 0.0, 0.5, 0.2, 0.01)
    test_size = st.sidebar.slider("Test set fraction", 0.1, 0.5, 0.3, 0.05)

    st.sidebar.divider()

    # --- Sidebar: model-specific hyperparameters ---
    params = render_hyperparam_controls(model_name)

    # --- Load data, train, predict ---
    X, y = load_dataset(dataset_name, n_samples, noise)
    X_train, X_test, y_train, y_test = prepare_data(X, y, test_size)

    model = build_model(model_name, params)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    # --- Layout: plot + metrics ---
    plot_col, metric_col = st.columns([3, 1])

    with plot_col:
        fig = plot_decision_boundary(
            model, X_train, y_train, X_test, y_test,
            title=f"{model_name} — Decision Boundary"
        )
        st.pyplot(fig)

    with metric_col:
        st.metric("Train Accuracy", f"{train_acc:.2%}")
        st.metric("Test Accuracy", f"{test_acc:.2%}")
        gap = train_acc - test_acc
        st.metric("Train–Test Gap", f"{gap:.2%}", delta=f"{gap:.2%}", delta_color="inverse")
        if gap > 0.15:
            st.warning("Large gap — possible overfitting. Try reducing model complexity.")
        st.caption("Current hyperparameters:")
        st.json(params)


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------
if st.session_state.page == "select":
    render_selection_screen()
else:
    render_detail_screen()