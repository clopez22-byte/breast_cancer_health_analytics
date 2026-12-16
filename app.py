
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance

st.set_page_config(
    page_title="Breast Health Analytics | Research Dashboard",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #fbf9fc; }
[data-testid="stSidebar"] { background: #2b1745; }
[data-testid="stSidebar"] * { color: #ffffff !important; }
.hero {
    background: linear-gradient(115deg, #321b50 0%, #60366f 55%, #b66a91 100%);
    padding: 28px 30px; border-radius: 18px; color: white; margin-bottom: 18px;
}
.hero h1 { color: white; font-family: 'Manrope', sans-serif; font-size: 2rem; margin: 0; }
.hero p { color: #f5eaf4; margin: 8px 0 0 0; font-size: 1rem; }
.section-title { color: #39234f; font-family: 'Manrope', sans-serif; font-weight: 800; }
.metric-card {
    background: white; border: 1px solid #eee5f0; border-radius: 14px;
    padding: 16px 18px; box-shadow: 0 3px 14px rgba(52,27,75,.04);
}
.note {
    background: #fff4f8; border-left: 4px solid #b65b86; padding: 12px 15px;
    border-radius: 8px; color: #4d3550; margin: 10px 0 16px 0;
}
.small-muted { color: #75677d; font-size: .88rem; }
div[data-testid="stMetric"] {
    background: white; border: 1px solid #eee5f0; padding: 14px 16px;
    border-radius: 13px; box-shadow: 0 3px 14px rgba(52,27,75,.04);
}
.stButton button, .stDownloadButton button {
    border-radius: 10px; font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ---------- Data and models ----------
@st.cache_data
def load_data():
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    # Convert scikit-learn's labels (e.g. "mean radius") to the
    # conventional UCI naming style (e.g. "radius_mean").
    def standardize_feature_name(name):
        if name.startswith("mean "):
            return name[5:] + "_mean"
        if name.startswith("worst "):
            return name[6:] + "_worst"
        if name.endswith(" error"):
            return name[:-6] + "_se"
        return name
    X.columns = [standardize_feature_name(c) for c in X.columns]
    # sklearn labels: 0=malignant, 1=benign. Convert to readable target.
    y = pd.Series(
        np.where(bunch.target.to_numpy() == 0, "Malignant", "Benign"),
        name="Diagnosis"
    )
    df = X.copy()
    df["Diagnosis"] = y
    return X, y, df, list(X.columns)

@st.cache_resource
def train_models():
    X, y, _, _ = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    models = {
        "Decision Tree": Pipeline([
            ("model", DecisionTreeClassifier(max_depth=5, random_state=42,
                                             class_weight="balanced"))
        ]),
        "Random Forest": Pipeline([
            ("model", RandomForestClassifier(n_estimators=300, random_state=42,
                                             class_weight="balanced", n_jobs=-1))
        ]),
        "SVM": Pipeline([
            ("scale", StandardScaler()),
            ("model", SVC(C=1.0, kernel="rbf", probability=True,
                          class_weight="balanced", random_state=42))
        ]),
        "Logistic Regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=3000, class_weight="balanced"))
        ])
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models, X_train, X_test, y_train, y_test

X, y, df, feature_names = load_data()
models, X_train, X_test, y_train, y_test = train_models()
LABELS = ["Benign", "Malignant"]
COLORS = {"Benign": "#7baf9b", "Malignant": "#c66a91"}

def get_metrics(model, X_eval=X_test, y_eval=y_test):
    pred = model.predict(X_eval)
    proba = model.predict_proba(X_eval)
    classes = list(model.classes_)
    malignant_idx = classes.index("Malignant")
    return {
        "Accuracy": accuracy_score(y_eval, pred),
        "Precision (Malignant)": precision_score(y_eval, pred, pos_label="Malignant", zero_division=0),
        "Recall (Malignant)": recall_score(y_eval, pred, pos_label="Malignant", zero_division=0),
        "F1-score (Malignant)": f1_score(y_eval, pred, pos_label="Malignant", zero_division=0),
        "ROC-AUC": roc_auc_score((y_eval == "Malignant").astype(int), proba[:, malignant_idx])
    }

metrics_df = pd.DataFrame({name: get_metrics(model) for name, model in models.items()}).T
metrics_df.index.name = "Model"

def hero(title, subtitle):
    st.markdown(f"""
    <div class="hero">
      <h1>{title}</h1>
      <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

def section(text):
    st.markdown(f'<h3 class="section-title">{text}</h3>', unsafe_allow_html=True)

def show_disclaimer():
    st.markdown("""
    <div class="note"><b>Research-use notice:</b> This dashboard is an educational machine-learning prototype using a public historical dataset. It is not a medical device, screening service, or diagnostic tool. Outputs must never be used to diagnose a person or guide treatment. Clinical decisions belong to qualified healthcare professionals.</div>
    """, unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🎗️ Breast Health Analytics")
    st.caption("Machine Learning Research Dashboard")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard Overview",
            "Dataset Explorer",
            "Classification Analysis",
            "Cell-Nuclei Measurements",
            "Feature Importance",
            "Model Comparison",
            "Classification Demonstration",
            "Analytical Interpretation",
            "Recommendation Center",
            "Model Evaluation"
        ],
        label_visibility="visible"
    )
    st.markdown("---")
    st.caption("Dataset: Breast Cancer Wisconsin (Diagnostic)")
    st.caption("UCI ID: 17 · 569 records · 30 predictors")
    st.caption("Prototype for academic research")

show_disclaimer()

# ---------- 1 Overview ----------
if page == "Dashboard Overview":
    hero("Breast Cancer Classification Analytics",
         "Explore a public diagnostic dataset through machine learning, visualization, and explainable results.")
    st.markdown("### Research dashboard overview")
    total = len(df)
    benign = int((y == "Benign").sum())
    malignant = int((y == "Malignant").sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset records", f"{total:,}")
    c2.metric("Predictor variables", len(feature_names))
    c3.metric("Benign records", f"{benign:,}", f"{benign/total:.1%} of dataset")
    c4.metric("Malignant records", f"{malignant:,}", f"{malignant/total:.1%} of dataset")

    left, right = st.columns([1.05, 1])
    with left:
        section("Classification distribution")
        counts = df["Diagnosis"].value_counts().rename_axis("Diagnosis").reset_index(name="Records")
        fig = px.pie(counts, names="Diagnosis", values="Records", hole=.62,
                     color="Diagnosis", color_discrete_map=COLORS)
        fig.update_traces(textposition="inside", textinfo="label+percent")
        fig.update_layout(margin=dict(t=10,b=10,l=10,r=10), legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        section("Dataset profile")
        st.write("The dataset contains numerical measurements computed from digitized images of fine needle aspirates of breast masses.")
        st.write("**Measurement families:** radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.")
        st.write("**Statistics:** each family includes mean, standard error, and worst-value measurements.")
        st.info("The dataset is historical and contains no patient names or direct identifiers in the predictor table.")
    section("Baseline model snapshot")
    st.dataframe(metrics_df.style.format("{:.3f}"), use_container_width=True)
    st.download_button("Download model comparison CSV",
                       metrics_df.reset_index().to_csv(index=False).encode("utf-8"),
                       "model_comparison_metrics.csv", "text/csv")
    st.markdown("**Official dataset:** [UCI Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)")

# ---------- 2 Dataset Explorer ----------
elif page == "Dataset Explorer":
    hero("Dataset Explorer", "Inspect the 30 numerical predictor variables and explore the original dataset records.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", len(df))
    c2.metric("Predictors", len(feature_names))
    c3.metric("Missing cells", int(df.isna().sum().sum()))
    search = st.text_input("Search a variable name", placeholder="e.g. radius, texture, concavity")
    category = st.selectbox("Measurement family", ["All"] + sorted(set(
        name.rsplit("_", 1)[0] for name in feature_names
    )))
    filtered_features = [f for f in feature_names
                         if (search.lower() in f.lower())
                         and (category == "All" or f.rsplit("_",1)[0] == category)]
    st.caption(f"Showing {len(filtered_features)} matching predictor variables.")
    selected_cols = filtered_features + ["Diagnosis"]
    st.dataframe(df[selected_cols].head(100), use_container_width=True, height=380)
    st.markdown("#### Descriptive statistics")
    if filtered_features:
        st.dataframe(df[filtered_features].describe().T, use_container_width=True)
    else:
        st.warning("No variables match the selected filters.")
    st.download_button("Download complete dataset CSV",
                       df.to_csv(index=False).encode("utf-8"),
                       "breast_cancer_wisconsin_diagnostic.csv", "text/csv")
    st.caption("The dataset is loaded from scikit-learn's copy of the UCI Wisconsin Diagnostic dataset. The app does not upload data to an external service.")

# ---------- 3 Classification Analysis ----------
elif page == "Classification Analysis":
    hero("Classification Analysis", "Explore the distribution and separation of the two historical diagnosis labels.")
    counts = df["Diagnosis"].value_counts().reindex(LABELS).reset_index()
    counts.columns = ["Diagnosis", "Records"]
    a, b = st.columns(2)
    with a:
        fig = px.bar(counts, x="Diagnosis", y="Records", color="Diagnosis",
                     color_discrete_map=COLORS, text="Records")
        fig.update_layout(showlegend=False, yaxis_title="Number of records")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        fig = px.pie(counts, names="Diagnosis", values="Records", hole=.55,
                     color="Diagnosis", color_discrete_map=COLORS)
        st.plotly_chart(fig, use_container_width=True)
    section("Compare selected measurements by dataset class")
    feature = st.selectbox("Choose a measurement", feature_names, index=0)
    fig = px.box(df, x="Diagnosis", y=feature, color="Diagnosis",
                 color_discrete_map=COLORS, points="outliers")
    st.plotly_chart(fig, use_container_width=True)
    st.write(f"**Interpretation prompt:** Compare the distribution and spread of `{feature}` across the two dataset labels. Differences in distributions may help explain why this measurement is useful to a classifier; they do not establish a medical cause.")

# ---------- 4 Cell nuclei ----------
elif page == "Cell-Nuclei Measurements":
    hero("Cell-Nuclei Measurement Analysis", "Explore numerical distributions, pairwise relationships, and correlations.")
    family = st.selectbox("Measurement family", ["All"] + sorted(set(
        name.rsplit("_", 1)[0] for name in feature_names
    )))
    measure_features = feature_names if family == "All" else [f for f in feature_names if f.rsplit("_",1)[0] == family]
    if family == "All":
        corr = df[feature_names].corr()
        fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        aspect="auto", title="Correlation heatmap – all 30 predictors")
        fig.update_layout(height=780)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write(f"Showing measurements in the **{family}** family.")
        long_df = df[measure_features + ["Diagnosis"]].melt(
            id_vars="Diagnosis", var_name="Measurement", value_name="Value"
        )
        fig = px.box(long_df, x="Measurement", y="Value", color="Diagnosis",
                     color_discrete_map=COLORS, points=False)
        st.plotly_chart(fig, use_container_width=True)
    selected = st.multiselect("Choose variables for scatter plot",
                              feature_names, default=feature_names[:2], max_selections=4)
    if len(selected) >= 2:
        xvar = st.selectbox("X-axis", selected, index=0)
        y_choices = [x for x in selected if x != xvar]
        yvar = st.selectbox("Y-axis", y_choices)
        fig = px.scatter(df, x=xvar, y=yvar, color="Diagnosis",
                         color_discrete_map=COLORS, opacity=.72)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select at least two variables to display a scatter plot.")

# ---------- 5 Feature Importance ----------
elif page == "Feature Importance":
    hero("Feature Importance", "Examine which variables contribute most to a trained model's predictions.")
    model_name = st.selectbox("Select model", list(models.keys()), index=1)
    model = models[model_name]
    st.caption("Permutation importance is calculated on the held-out test set. It measures the change in model score when a feature is shuffled.")
    with st.spinner("Calculating permutation importance..."):
        result = permutation_importance(model, X_test, y_test, n_repeats=8,
                                        random_state=42, scoring="f1",
                                        n_jobs=-1)
    imp = pd.DataFrame({
        "Feature": feature_names,
        "Importance": result.importances_mean,
        "Std": result.importances_std
    }).sort_values("Importance", ascending=False)
    top_n = st.slider("Number of variables to display", 5, 30, 15)
    fig = px.bar(imp.head(top_n).sort_values("Importance"),
                 x="Importance", y="Feature", orientation="h",
                 error_x="Std", color="Importance",
                 color_continuous_scale=["#ead8e8", "#8d5a91", "#48275f"])
    fig.update_layout(height=max(430, top_n*28), coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(imp.head(top_n).reset_index(drop=True), use_container_width=True)
    st.download_button("Download feature importance CSV",
                       imp.to_csv(index=False).encode("utf-8"),
                       "feature_importance.csv", "text/csv")
    st.info("Feature importance is model-specific and does not show that a measurement causes a diagnosis.")

# ---------- 6 Model Comparison ----------
elif page == "Model Comparison":
    hero("Model Comparison", "Compare four machine learning algorithms using the same held-out test data.")
    metric_choice = st.selectbox("Metric to visualize", list(metrics_df.columns), index=0)
    chart_df = metrics_df.reset_index()
    fig = px.bar(chart_df, x="Model", y=metric_choice, color="Model",
                 text_auto=".3f", range_y=[0, 1.05],
                 color_discrete_sequence=["#9872a6", "#c66a91", "#7baf9b", "#d5a4b8"])
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)
    section("Full model comparison")
    st.dataframe(metrics_df.style.format("{:.3f}"), use_container_width=True)
    best_model = metrics_df[metric_choice].idxmax()
    st.success(f"Highest {metric_choice} on this test split: **{best_model}** ({metrics_df.loc[best_model, metric_choice]:.3f}).")
    st.caption("The best model may differ depending on the metric. In medical classification research, review malignant-class recall and false negatives rather than choosing by accuracy alone.")

# ---------- 7 Classification Demonstration ----------
elif page == "Classification Demonstration":
    hero("Experimental Classification Demonstration", "Explore how a trained model responds to selected numerical feature values.")
    st.markdown("""
    <div class="note"><b>For research demonstration only.</b> These controls use synthetic feature values based on the dataset's observed ranges. Do not enter patient data. The output is not a diagnosis, screening result, or medical advice.</div>
    """, unsafe_allow_html=True)
    model_name = st.selectbox("Choose trained model", list(models.keys()), index=1)
    st.write("Adjust selected variables. All other variables remain at their dataset median.")
    defaults = X.median()
    input_values = defaults.copy()
    important = list(X.var().sort_values(ascending=False).head(8).index)
    cols = st.columns(2)
    for i, feat in enumerate(important):
        lo, hi = float(X[feat].min()), float(X[feat].max())
        default = float(X[feat].median())
        step = max((hi-lo)/200, 0.0001)
        with cols[i % 2]:
            input_values[feat] = st.slider(
                feat, min_value=lo, max_value=hi, value=default, step=step,
                help="Synthetic demonstration value from the public dataset range."
            )
    if st.button("Run experimental classification", type="primary"):
        sample = pd.DataFrame([input_values], columns=feature_names)
        model = models[model_name]
        prediction = model.predict(sample)[0]
        probs = model.predict_proba(sample)[0]
        prob_map = dict(zip(model.classes_, probs))
        st.subheader("Experimental model output")
        st.metric("Predicted dataset label", prediction)
        st.write("Model probability estimates (not clinical probabilities):")
        prob_df = pd.DataFrame({"Dataset label": list(prob_map.keys()),
                                "Model score": list(prob_map.values())})
        fig = px.bar(prob_df, x="Dataset label", y="Model score",
                     color="Dataset label", color_discrete_map=COLORS,
                     range_y=[0,1], text_auto=".3f")
        st.plotly_chart(fig, use_container_width=True)
        st.warning("This result is generated from a public research model and synthetic input values. It must not be interpreted as a person's health status.")
    else:
        st.info("Adjust the example values and select **Run experimental classification** to view a model demonstration.")

# ---------- 8 Analytical Interpretation ----------
elif page == "Analytical Interpretation":
    hero("Analytical Interpretation", "Translate model and dataset results into plain-language research observations.")
    section("Dataset-level observations")
    counts = y.value_counts()
    st.write(f"The dataset contains **{len(df):,} records** and **{len(feature_names)} numerical predictors**.")
    st.write(f"There are **{counts['Benign']} benign-labelled records** and **{counts['Malignant']} malignant-labelled records** in the source dataset.")
    section("Model-level observations")
    best_acc = metrics_df["Accuracy"].idxmax()
    best_recall = metrics_df["Recall (Malignant)"].idxmax()
    st.write(f"On the current held-out test split, **{best_acc}** has the highest accuracy ({metrics_df.loc[best_acc, 'Accuracy']:.3f}).")
    st.write(f"**{best_recall}** has the highest malignant-class recall ({metrics_df.loc[best_recall, 'Recall (Malignant)']:.3f}).")
    st.caption("These are separate criteria; the model with the highest accuracy is not necessarily the best model for every research objective.")
    section("Selected model's classification report")
    chosen = st.selectbox("Choose model for interpretation", list(models.keys()))
    report = classification_report(y_test, models[chosen].predict(X_test),
                                   output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
    st.info("Interpretation is descriptive and specific to this dataset and test split. It does not establish causation or clinical validity.")

# ---------- 9 Recommendations ----------
elif page == "Recommendation Center":
    hero("Recommendation Center", "Generate research and model-improvement recommendations from observed analytical results.")
    chosen = st.selectbox("Select model to review", list(models.keys()), index=1)
    m = metrics_df.loc[chosen]
    recs = []
    if m["Recall (Malignant)"] < 0.90:
        recs.append(("Review malignant-class false negatives",
                     "The model's malignant-class recall is below the illustrative 0.90 review threshold. Inspect false-negative cases and evaluate whether additional validation or model tuning is warranted."))
    else:
        recs.append(("Continue monitoring malignant-class recall",
                     "The current test split shows relatively high malignant-class recall. Confirm stability using cross-validation and independent data before drawing broader conclusions."))
    if m["Precision (Malignant)"] < 0.90:
        recs.append(("Review false-positive classifications",
                     "Inspect false-positive cases and assess the trade-off between precision and recall. Do not optimize one metric without considering the research objective."))
    if m["ROC-AUC"] < 0.90:
        recs.append(("Compare alternative model configurations",
                     "The ROC-AUC result suggests there may be room to investigate other hyperparameters, preprocessing choices, and validation approaches."))
    recs.append(("Validate beyond the benchmark dataset",
                 "The dataset is small and historical. Any future research application should be tested on appropriately governed, independent, representative data."))
    recs.append(("Document model limitations and intended use",
                 "Report the dataset source, split strategy, metrics, class-specific errors, and limitations. Keep the prototype restricted to research and education."))
    for title, body in recs:
        with st.expander(title, expanded=True):
            st.write(body)
    st.caption("Thresholds are configurable research review triggers, not clinical standards or medical recommendations.")
    report_text = "Research recommendation summary\n\n" + "\n\n".join(
        [f"{i+1}. {title}\n{body}" for i,(title,body) in enumerate(recs)]
    )
    st.download_button("Download recommendation report", report_text,
                       "research_recommendations.txt", "text/plain")

# ---------- 10 Evaluation ----------
elif page == "Model Evaluation":
    hero("Model Evaluation", "Review classification metrics, confusion matrices, and cross-validation stability.")
    chosen = st.selectbox("Select model", list(models.keys()), index=1)
    model = models[chosen]
    m = metrics_df.loc[chosen]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['Accuracy']:.3f}")
    c2.metric("Malignant precision", f"{m['Precision (Malignant)']:.3f}")
    c3.metric("Malignant recall", f"{m['Recall (Malignant)']:.3f}")
    c4.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}")
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=LABELS)
    fig = px.imshow(cm, x=LABELS, y=LABELS, text_auto=True,
                    color_continuous_scale="Purples",
                    labels=dict(x="Predicted label", y="Actual label", color="Count"),
                    title="Confusion matrix")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Rows represent actual labels; columns represent predicted labels. Review malignant false negatives carefully.")
    section("Cross-validation")
    if st.button("Run 5-fold stratified cross-validation"):
        from sklearn.metrics import make_scorer
        malignant_precision = make_scorer(precision_score, pos_label="Malignant", zero_division=0)
        malignant_recall = make_scorer(recall_score, pos_label="Malignant", zero_division=0)
        malignant_f1 = make_scorer(f1_score, pos_label="Malignant", zero_division=0)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scoring = {
            "accuracy": "accuracy",
            "precision_malignant": malignant_precision,
            "recall_malignant": malignant_recall,
            "f1_malignant": malignant_f1,
            "roc_auc": "roc_auc"
        }
        with st.spinner("Running cross-validation..."):
            scores = cross_validate(
                model, X, y, cv=cv, scoring=scoring, n_jobs=-1
            )
        keys = ["accuracy", "precision_malignant", "recall_malignant",
                "f1_malignant", "roc_auc"]
        labels = ["Accuracy", "Precision (Malignant)", "Recall (Malignant)",
                  "F1-score (Malignant)", "ROC-AUC"]
        cv_df = pd.DataFrame({
            "Metric": labels,
            "Mean": [scores[f"test_{x}"].mean() for x in keys],
            "Standard deviation": [scores[f"test_{x}"].std() for x in keys]
        })
        st.dataframe(cv_df.round(3), use_container_width=True)
        st.caption("Precision, recall, and F1-score use Malignant as the positive class. ROC-AUC uses the malignant class probability.")
    st.download_button("Download all model evaluation metrics",
                       metrics_df.reset_index().to_csv(index=False).encode("utf-8"),
                       "all_model_evaluation_metrics.csv", "text/csv")

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#8a7b90;font-size:.82rem;'>"
    "Academic Capstone 1 Prototype · Breast Cancer Wisconsin (Diagnostic) Dataset · "
    "Not for clinical diagnosis or treatment decisions"
    "</div>", unsafe_allow_html=True
)
