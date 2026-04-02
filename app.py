import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)
import shap
from scipy.stats import spearmanr, wasserstein_distance, ks_2samp

os.makedirs("figures", exist_ok=True)

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(page_title="Robustness & XAI Lab", layout="wide")

# Increase font size for academic readability
st.markdown("""
<style>
html, body, [class*="css"]  {
    font-size: 20px;
}
h1 { font-size: 34px !important; }
h2 { font-size: 26px !important; }
h3 { font-size: 22px !important; }
</style>
""", unsafe_allow_html=True)

st.title("Robustness and Explainability Laboratory")
st.markdown("---")
st.markdown("""
This research tool investigates:

- Cross-dataset robustness of classical ML models  
- Performance degradation under domain shift  
- Evaluation under statistical feature abstraction  
""")

# ============================================================
# SIDEBAR CONFIGURATION
# ============================================================

st.sidebar.header("Experiment Configuration")

experiment_mode = st.sidebar.selectbox(
    "Experiment Mode",
    ["Within-Dataset Evaluation", "Cross-Dataset Evaluation"]
)

run_button = st.sidebar.button("Run Experiment")

# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_ai4i():
    return pd.read_csv("data/ai4i2020.csv")

@st.cache_data
def load_iot():
    return pd.read_csv("data/iot.csv")

df_ai4i = load_ai4i()

# ============================================================
# DATASET OVERVIEW
# ============================================================

st.subheader("AI4I Dataset Overview")
st.write("Shape:", df_ai4i.shape)
st.dataframe(df_ai4i.head())

target_column = "Machine failure"

st.subheader("Class Distribution (AI4I)")
class_counts = df_ai4i[target_column].value_counts()

fig_dist, ax_dist = plt.subplots()
sns.barplot(x=class_counts.index, y=class_counts.values, ax=ax_dist)
ax_dist.set_xlabel("Class")
ax_dist.set_ylabel("Count")
st.pyplot(fig_dist)

# ============================================================
# STATISTICAL FEATURE ABSTRACTION
# ============================================================

def statistical_abstraction(X):
    """
    Row-wise statistical abstraction to create
    domain-invariant feature representation.
    """
    features = pd.DataFrame()
    features["mean"] = X.mean(axis=1)
    features["std"] = X.std(axis=1)
    features["min"] = X.min(axis=1)
    features["max"] = X.max(axis=1)
    features["skew"] = X.skew(axis=1)
    features["kurtosis"] = X.kurtosis(axis=1)
    return features


# ===========================================================
# CORRELATION ALIGNMENT (CORAL) FUNCTION
# ===========================================================

def coral(source, target):
    """
    Perform CORAL domain adaptation.
    Aligns covariance of source to target.
    """
    # Convert to numpy
    Xs = np.array(source)
    Xt = np.array(target)

    # Compute covariance
    cov_s = np.cov(Xs, rowvar=False) + np.eye(Xs.shape[1])
    cov_t = np.cov(Xt, rowvar=False) + np.eye(Xt.shape[1])

    # Matrix square root
    U_s, S_s, _ = np.linalg.svd(cov_s)
    U_t, S_t, _ = np.linalg.svd(cov_t)

    cov_s_inv_sqrt = U_s @ np.diag(1.0 / np.sqrt(S_s)) @ U_s.T
    cov_t_sqrt = U_t @ np.diag(np.sqrt(S_t)) @ U_t.T

    Xs_aligned = Xs @ cov_s_inv_sqrt @ cov_t_sqrt
    # convert back to DataFrame with feature names
    Xs_aligned = pd.DataFrame(Xs_aligned, columns=source.columns)

    return Xs_aligned

# ============================================================
# MAIN EXPERIMENT LOGIC
# ============================================================

if run_button:

    # --------------------------------------------------------
    # STEP 1: CLEAN AI4I DATA
    # --------------------------------------------------------

    df_model = df_ai4i.copy()

    # Drop identifiers
    drop_cols = ["UDI", "Product ID", "Type"]
    for col in drop_cols:
        if col in df_model.columns:
            df_model.drop(columns=col, inplace=True)

    # Remove leakage columns
    leakage_cols = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    for col in leakage_cols:
        if col in df_model.columns:
            df_model.drop(columns=col, inplace=True)

    X_raw = df_model.drop(columns=[target_column])
    y = df_model[target_column]

    # --------------------------------------------------------
    # STEP 2: APPLY STATISTICAL ABSTRACTION
    # --------------------------------------------------------

    X = statistical_abstraction(X_raw)

    # --------------------------------------------------------
    # STEP 3: WITHIN-DATASET TRAIN/TEST SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # --------------------------------------------------------
    # STEP 4: TRAIN BASELINE MODEL
    # --------------------------------------------------------

    baseline_model = RandomForestClassifier(random_state=42)
    baseline_model.fit(X_train, y_train)

    y_pred_base = baseline_model.predict(X_test)
    y_proba_base = baseline_model.predict_proba(X_test)[:, 1]

    # --------------------------------------------------------
    # STEP 5: TRAIN BALANCED MODEL
    # --------------------------------------------------------

    balanced_model = RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    )
    balanced_model.fit(X_train, y_train)

    y_pred_bal = balanced_model.predict(X_test)
    y_proba_bal = balanced_model.predict_proba(X_test)[:, 1]

    # --------------------------------------------------------
    # STEP 6: METRICS
    # --------------------------------------------------------

    def compute_metrics(y_true, y_pred, y_proba):
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1": f1_score(y_true, y_pred),
            "ROC_AUC": roc_auc_score(y_true, y_proba),
            "AP": average_precision_score(y_true, y_proba)
        }

    metrics_base = compute_metrics(y_test, y_pred_base, y_proba_base)
    metrics_bal = compute_metrics(y_test, y_pred_bal, y_proba_bal)

    # --------------------------------------------------------
    # DISPLAY SIDE-BY-SIDE RESULTS
    # --------------------------------------------------------

    st.subheader("Within-Dataset Model Comparison")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Baseline Random Forest")
        for k, v in metrics_base.items():
            st.write(f"{k}:", round(v, 4))

    with col2:
        st.markdown("### Balanced Random Forest")
        for k, v in metrics_bal.items():
            st.write(f"{k}:", round(v, 4))

    # --------------------------------------------------------
    # ROC CURVE
    # --------------------------------------------------------

    st.subheader("ROC Curve Comparison")

    fpr_base, tpr_base, _ = roc_curve(y_test, y_proba_base)
    fpr_bal, tpr_bal, _ = roc_curve(y_test, y_proba_bal)

    fig_roc, ax_roc = plt.subplots()
    ax_roc.plot(fpr_base, tpr_base, label="Baseline")
    ax_roc.plot(fpr_bal, tpr_bal, label="Balanced")
    ax_roc.plot([0, 1], [0, 1], linestyle="--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend()
    fig_roc.savefig("figures/roc_curve.png", dpi=300, bbox_inches="tight")
    st.pyplot(fig_roc)

    # --------------------------------------------------------
    # PRECISION-RECALL CURVE
    # --------------------------------------------------------

    st.subheader("Precision-Recall Curve Comparison")

    prec_base, rec_base, _ = precision_recall_curve(y_test, y_proba_base)
    prec_bal, rec_bal, _ = precision_recall_curve(y_test, y_proba_bal)

    fig_pr, ax_pr = plt.subplots()
    ax_pr.plot(rec_base, prec_base, label="Baseline")
    ax_pr.plot(rec_bal, prec_bal, label="Balanced")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend()
    fig_pr.savefig("figures/pr_curve.png", dpi=300, bbox_inches="tight")
    st.pyplot(fig_pr)

    # --------------------------------------------------------
    # CONFUSION MATRICES
    # --------------------------------------------------------

    st.subheader("Confusion Matrices")

    fig_cm1, ax1 = plt.subplots()
    sns.heatmap(confusion_matrix(y_test, y_pred_base),
                annot=True, fmt="d", cmap="Blues", ax=ax1)
    ax1.set_title("Baseline")
    st.pyplot(fig_cm1)

    fig_cm2, ax2 = plt.subplots()
    sns.heatmap(confusion_matrix(y_test, y_pred_bal),
                annot=True, fmt="d", cmap="Blues", ax=ax2)
    ax2.set_title("Balanced")
    st.pyplot(fig_cm2)

    # ============================================================
    # CROSS-DATASET EVALUATION
    # ============================================================

    if experiment_mode == "Cross-Dataset Evaluation":

        st.subheader("Cross-Dataset Evaluation (Train: AI4I → Test: IoT)")

        df_iot = load_iot()

        # Clean IoT dataset
        drop_iot_cols = ["timestamp", "machine_id"]
        for col in drop_iot_cols:
            if col in df_iot.columns:
                df_iot.drop(columns=col, inplace=True)

        X_iot_raw = df_iot.drop(columns=["label"])
        y_iot = df_iot["label"]

        X_iot = statistical_abstraction(X_iot_raw)

        # Visualize distribution overalap
        st.subheader("Abstracted Feature Distribution Comparison")

        df_ai4i_abstract = X.copy()
        df_ai4i_abstract["Dataset"] = "AI4I"

        df_iot_abstract = X_iot.copy()
        df_iot_abstract["Dataset"] = "IoT"

        combined_df = pd.concat([df_ai4i_abstract, df_iot_abstract])

        for feature in ["mean", "std", "min", "max", "skew", "kurtosis"]:
            fig, ax = plt.subplots()
            sns.kdeplot(
                data=combined_df,
                x=feature,
                hue="Dataset",
                fill=True,
                common_norm=False,
                alpha=0.4,
                ax=ax
            )
            ax.set_title(f"Distribution Comparison: {feature}")
            fig.savefig(f"figures/dist_{feature}.png", dpi=300, bbox_inches="tight")
            st.pyplot(fig)

        # Train on FULL AI4I (abstracted)
        st.subheader("Feature Distribution Comparison")

        st.write("AI4I Abstracted Feature Means:")
        st.write(X.mean())

        st.write("IoT Abstracted Feature Means:")
        st.write(X_iot.mean())

        cross_model = RandomForestClassifier(random_state=42)
        # Standardize based on AI4I training distribution
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_iot_scaled = scaler.transform(X_iot)

        cross_model = RandomForestClassifier(random_state=42)
        cross_model.fit(X_scaled, y)

        y_pred_cross = cross_model.predict(X_iot_scaled)
        y_proba_cross = cross_model.predict_proba(X_iot_scaled)[:, 1]

        cross_metrics = compute_metrics(y_iot, y_pred_cross, y_proba_cross)

        for k, v in cross_metrics.items():
            st.write(f"{k}:", round(v, 4))

        degradation = metrics_base["Recall"] - cross_metrics["Recall"]
        st.markdown("### Recall Degradation (In → Cross)")
        st.write(round(degradation, 4))

        # Train on IoT → Test on AI4I
        scaler2 = StandardScaler()
        X_iot_scaled2 = scaler2.fit_transform(X_iot)
        X_ai4i_scaled2 = scaler2.transform(X)

        reverse_model = RandomForestClassifier(random_state=42)
        reverse_model.fit(X_iot_scaled2, y_iot)

        y_pred_reverse = reverse_model.predict(X_ai4i_scaled2)
        y_proba_reverse = reverse_model.predict_proba(X_ai4i_scaled2)[:, 1]

        reverse_metrics = compute_metrics(y, y_pred_reverse, y_proba_reverse)

        st.subheader("Reverse Cross Evaluation (Train: IoT → Test: AI4I)")
        for k, v in reverse_metrics.items():
            st.write(f"{k}:", round(v, 4))

        # ============================================================
        # SHAP INTERPRETABILITY ANALYSIS
        # ============================================================

        st.subheader("Interpretability Stability Analysis (SHAP)")

        # -------------------------
        # Train AI4I Full Model
        # -------------------------

        model_ai4i_full = RandomForestClassifier(random_state=42)
        model_ai4i_full.fit(X, y)

        explainer_ai4i = shap.TreeExplainer(model_ai4i_full)
        shap_values_ai4i = explainer_ai4i.shap_values(X)

        # Handle different SHAP output formats
        if isinstance(shap_values_ai4i, list):
            shap_ai4i_class1 = shap_values_ai4i[1]
        else:
            shap_ai4i_class1 = shap_values_ai4i[:, :, 1]

        importance_ai4i = np.abs(shap_ai4i_class1).mean(axis=0)
        
        shap.summary_plot(shap_ai4i_class1, X, show=False)
        plt.savefig("figures/shap_ai4i.png", dpi=300, bbox_inches="tight")
        plt.clf()

        # -------------------------
        # Train IoT Full Model
        # -------------------------

        df_iot = load_iot()

        # Clean IoT
        drop_iot_cols = ["timestamp", "machine_id"]
        for col in drop_iot_cols:
            if col in df_iot.columns:
                df_iot.drop(columns=col, inplace=True)

        X_iot_raw = df_iot.drop(columns=["label"])
        y_iot = df_iot["label"]

        X_iot = statistical_abstraction(X_iot_raw)

        model_iot_full = RandomForestClassifier(random_state=42)
        model_iot_full.fit(X_iot, y_iot)

        explainer_iot = shap.TreeExplainer(model_iot_full)
        shap_values_iot = explainer_iot.shap_values(X_iot)

        if isinstance(shap_values_iot, list):
            shap_iot_class1 = shap_values_iot[1]
        else:
            shap_iot_class1 = shap_values_iot[:, :, 1]

        importance_iot = np.abs(shap_iot_class1).mean(axis=0)

        shap.summary_plot(shap_iot_class1, X_iot, show=False)
        plt.savefig("figures/shap_iot.png", dpi=300, bbox_inches="tight")
        plt.clf()

        # -------------------------
        # Create Importance DataFrame
        # -------------------------
        
        feature_names = X.columns

        st.write("Feature count:", len(feature_names))
        st.write("AI4I importance length:", len(importance_ai4i))
        st.write("IoT importance length:", len(importance_iot))

        df_importance = pd.DataFrame({
            "Feature": feature_names,
            "AI4I Importance": importance_ai4i,
            "IoT Importance": importance_iot
        })

        df_importance["AI4I Rank"] = df_importance["AI4I Importance"].rank(ascending=False)
        df_importance["IoT Rank"] = df_importance["IoT Importance"].rank(ascending=False)

        st.dataframe(df_importance.sort_values("AI4I Rank"))

        # -------------------------
        # Spearman Rank Correlation
        # -------------------------

        corr, p_value = spearmanr(
            df_importance["AI4I Rank"],
            df_importance["IoT Rank"]
        )

        st.markdown("### Rank Correlation Between Domains")
        st.write("Spearman Correlation:", round(corr, 4))
        st.write("p-value:", round(p_value, 4))

        # ============================================================
        # DOMAIN DISTANCE QUANTIFICATION
        # ============================================================

        st.subheader("Domain Distance Quantification")

        distance_results = []

        for feature in X.columns:
            w_dist = wasserstein_distance(X[feature], X_iot[feature])
            ks_stat, ks_p = ks_2samp(X[feature], X_iot[feature])
            
            distance_results.append({
                "Feature": feature,
                "Wasserstein Distance": w_dist,
                "KS Statistic": ks_stat,
                "KS p-value": ks_p
            })

        df_distance = pd.DataFrame(distance_results)

        st.dataframe(df_distance)

        st.markdown("### Average Domain Distance")

        st.write("Average Wasserstein Distance:",
                round(df_distance["Wasserstein Distance"].mean(), 4))

        st.write("Average KS Statistic:",
                round(df_distance["KS Statistic"].mean(), 4))

        
        # ============================================================
        # LINK DOMAIN SHIFT TO IMPORTANCE CHANGE
        # ============================================================

        st.subheader("Feature Shift vs Importance Change")

        df_analysis = df_distance.copy()

        # Add SHAP importance difference
        df_analysis["Importance Difference"] = np.abs(
            df_importance["AI4I Importance"] - df_importance["IoT Importance"]
        )

        st.dataframe(df_analysis)

        # Correlation between shift and importance change
        corr_shift, p_shift = spearmanr(
            df_analysis["Wasserstein Distance"],
            df_analysis["Importance Difference"]
        )

        st.markdown("### Correlation: Domain Shift vs Importance Change")
        st.write("Spearman Correlation:", round(corr_shift, 4))
        st.write("p-value:", round(p_shift, 4))


        st.subheader("Feature-wise Domain Behavior")

        for feature in X.columns:
            st.markdown(f"### {feature}")
            
            st.write("AI4I mean:", round(X[feature].mean(), 4))
            st.write("IoT mean:", round(X_iot[feature].mean(), 4))
            
            st.write("AI4I std:", round(X[feature].std(), 4))
            st.write("IoT std:", round(X_iot[feature].std(), 4))


        st.subheader("Cross-Domain Prediction Confidence")

        fig_prob, ax_prob = plt.subplots()

        sns.histplot(y_proba_cross, bins=30, kde=True, ax=ax_prob)

        ax_prob.set_title("Prediction Probabilities (Cross-Domain)")
        st.pyplot(fig_prob)


        # CORAL Experiment

        st.subheader("Domain Adaptation: CORAL")

        # Apply CORAL
        X_coral = coral(X, X_iot)

        # Train on adapted source
        model_coral = RandomForestClassifier(random_state=42)
        model_coral.fit(X_coral, y)

        # Test on target (unchanged)
        y_pred_coral = model_coral.predict(X_iot)
        y_proba_coral = model_coral.predict_proba(X_iot)[:, 1]

        coral_metrics = compute_metrics(y_iot, y_pred_coral, y_proba_coral)

        for k, v in coral_metrics.items():
            st.write(f"{k}:", round(v, 4))

    
        # Fine Tuning Section
        st.subheader("Semi-Supervised: Fine-Tuning with Small Target Data")

        # Split IoT into small labeled + test
        X_iot_train_small, X_iot_test_small, y_iot_train_small, y_iot_test_small = train_test_split(
            X_iot, y_iot, test_size=0.9, random_state=42, stratify=y_iot
        )

        # Combine source + small target
        X_combined = pd.concat([X, X_iot_train_small], axis=0)
        y_combined = np.concatenate([y, y_iot_train_small])

        # Train model
        model_finetune = RandomForestClassifier(random_state=42)
        model_finetune.fit(X_combined, y_combined)

        # Evaluate on remaining IoT
        y_pred_ft = model_finetune.predict(X_iot_test_small)
        y_proba_ft = model_finetune.predict_proba(X_iot_test_small)[:, 1]

        ft_metrics = compute_metrics(y_iot_test_small, y_pred_ft, y_proba_ft)

        for k, v in ft_metrics.items():
            st.write(f"{k}:", round(v, 4))