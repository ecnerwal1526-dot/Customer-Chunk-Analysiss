# Customer-Chunk-Analysiss
"""
Customer Churn Analysis Pipeline
=================================
1. Generate synthetic customer subscription dataset
2. Exploratory Data Analysis (EDA) + visualisations
3. Feature engineering
4. Churn prediction model (Random Forest + Logistic Regression)
5. Feature importance & retention recommendations
6. Export cleaned dataset, model metrics, and charts
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ── Design system ────────────────────────────────────────────────────────────
PALETTE = {
    "churn":    "#E24B4A",
    "retain":   "#1D9E75",
    "neutral":  "#888780",
    "purple":   "#7F77DD",
    "amber":    "#EF9F27",
    "bg":       "#F8F8F6",
    "grid":     "#E8E6DF",
    "text":     "#2C2C2A",
}
plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    "#FFFFFF",
    "axes.edgecolor":    PALETTE["grid"],
    "axes.labelcolor":   PALETTE["text"],
    "axes.titleweight":  "medium",
    "axes.titlesize":    12,
    "axes.labelsize":    10,
    "xtick.color":       PALETTE["neutral"],
    "ytick.color":       PALETTE["neutral"],
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "grid.color":        PALETTE["grid"],
    "grid.linewidth":    0.6,
    "text.color":        PALETTE["text"],
    "font.family":       "sans-serif",
    "legend.fontsize":   9,
    "legend.framealpha": 0.85,
})

OUT = "/mnt/user-data/outputs"


# ─────────────────────────────────────────────────────────────────────────────
# 1. SYNTHETIC DATASET
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(n=1500, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    plans     = rng.choice(["Basic", "Standard", "Premium"], n, p=[0.40, 0.35, 0.25])
    tenure    = rng.integers(1, 72, n)                          # months
    age       = rng.integers(18, 65, n)
    support   = rng.integers(0, 12, n)                          # support tickets / year

    # Engagement: logins/month — Premium users engage more
    plan_boost = {"Basic": 0, "Standard": 3, "Premium": 8}
    logins = np.clip(
        rng.normal(6, 4, n) + np.array([plan_boost[p] for p in plans]),
        0, 40
    ).astype(int)

    # Feature usage (0–10 features)
    features_used = np.clip(
        rng.normal(4, 2, n) + (logins / 10),
        0, 10
    ).astype(int)

    # Monthly spend
    base_spend = {"Basic": 9.99, "Standard": 19.99, "Premium": 39.99}
    monthly_spend = np.array([base_spend[p] for p in plans]) + rng.normal(0, 2, n)
    monthly_spend = np.clip(monthly_spend, 5, 60).round(2)

    # Payment failures
    payment_failures = rng.choice([0, 1, 2, 3], n, p=[0.70, 0.18, 0.08, 0.04])

    # NPS score (1–10)
    nps = np.clip(
        rng.normal(7, 2, n) - payment_failures * 1.5 - support * 0.3,
        1, 10
    ).round(1)

    # Days since last login
    days_inactive = np.clip(rng.exponential(15, n), 0, 180).astype(int)

    # ── Churn probability (logistic-like) ────────────────────────────────────
    log_odds = (
        -2.5
        + 0.03  * days_inactive
        - 0.04  * logins
        - 0.06  * features_used
        - 0.02  * tenure
        + 0.5   * payment_failures
        - 0.25  * nps
        + 0.4   * support
        + np.where(plans == "Basic", 0.6, np.where(plans == "Standard", 0.2, -0.4))
    )
    prob_churn = 1 / (1 + np.exp(-log_odds))
    churn = (rng.random(n) < prob_churn).astype(int)

    df = pd.DataFrame({
        "customer_id":     [f"C{str(i).zfill(5)}" for i in range(1, n + 1)],
        "age":             age,
        "plan":            plans,
        "tenure_months":   tenure,
        "logins_per_month": logins,
        "features_used":   features_used,
        "monthly_spend":   monthly_spend,
        "support_tickets": support,
        "payment_failures": payment_failures,
        "nps_score":       nps,
        "days_inactive":   days_inactive,
        "churned":         churn,
    })
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. EDA DASHBOARD  (Figure 1)
# ─────────────────────────────────────────────────────────────────────────────

def plot_eda(df: pd.DataFrame):
    churn_rate = df["churned"].mean()
    churned    = df[df["churned"] == 1]
    retained   = df[df["churned"] == 0]

    fig = plt.figure(figsize=(16, 12), facecolor=PALETTE["bg"])
    fig.suptitle("Customer Churn — Exploratory Analysis", fontsize=15,
                 fontweight="medium", y=0.98, color=PALETTE["text"])

    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)

    colors_cr = [PALETTE["retain"], PALETTE["churn"]]

    # ── A: Overall churn rate (donut) ────────────────────────────────────────
    ax0 = fig.add_subplot(gs[0, 0])
    sizes = [1 - churn_rate, churn_rate]
    wedges, _ = ax0.pie(
        sizes, colors=colors_cr, startangle=90,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
    )
    ax0.text(0, 0, f"{churn_rate:.1%}", ha="center", va="center",
             fontsize=17, fontweight="medium", color=PALETTE["churn"])
    ax0.set_title("Overall churn rate")
    ax0.legend(["Retained", "Churned"], loc="lower center",
               bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)

    # ── B: Churn by plan ─────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    plan_churn = df.groupby("plan")["churned"].mean().reindex(["Basic", "Standard", "Premium"])
    bars = ax1.bar(plan_churn.index, plan_churn.values * 100,
                   color=[PALETTE["churn"], PALETTE["amber"], PALETTE["retain"]],
                   width=0.5, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, plan_churn.values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.1%}", ha="center", va="bottom", fontsize=9)
    ax1.set_title("Churn rate by plan")
    ax1.set_ylabel("Churn rate (%)")
    ax1.set_ylim(0, plan_churn.max() * 130)
    ax1.yaxis.grid(True); ax1.set_axisbelow(True)

    # ── C: Tenure distribution ───────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.hist(retained["tenure_months"], bins=24, alpha=0.72, color=PALETTE["retain"],
             label="Retained", edgecolor="white", linewidth=0.5)
    ax2.hist(churned["tenure_months"],  bins=24, alpha=0.72, color=PALETTE["churn"],
             label="Churned",  edgecolor="white", linewidth=0.5)
    ax2.set_title("Tenure distribution")
    ax2.set_xlabel("Tenure (months)")
    ax2.set_ylabel("Customers")
    ax2.legend(frameon=False)
    ax2.yaxis.grid(True); ax2.set_axisbelow(True)

    # ── D: Logins per month ──────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(retained["logins_per_month"], bins=20, alpha=0.72, color=PALETTE["retain"],
             label="Retained", edgecolor="white", linewidth=0.5)
    ax3.hist(churned["logins_per_month"],  bins=20, alpha=0.72, color=PALETTE["churn"],
             label="Churned",  edgecolor="white", linewidth=0.5)
    ax3.set_title("Logins per month")
    ax3.set_xlabel("Logins / month")
    ax3.set_ylabel("Customers")
    ax3.legend(frameon=False)
    ax3.yaxis.grid(True); ax3.set_axisbelow(True)

    # ── E: NPS score vs churn ────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    nps_churn = df.groupby(df["nps_score"].round(0).astype(int))["churned"].mean() * 100
    ax4.bar(nps_churn.index, nps_churn.values,
            color=[PALETTE["churn"] if v > 30 else PALETTE["amber"] if v > 15 else PALETTE["retain"]
                   for v in nps_churn.values],
            edgecolor="white", linewidth=0.8)
    ax4.set_title("Churn rate by NPS score")
    ax4.set_xlabel("NPS score")
    ax4.set_ylabel("Churn rate (%)")
    ax4.yaxis.grid(True); ax4.set_axisbelow(True)

    # ── F: Days inactive vs churn (box) ─────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    data_box = [retained["days_inactive"].values, churned["days_inactive"].values]
    bp = ax5.boxplot(data_box, patch_artist=True, widths=0.45,
                     medianprops=dict(color="white", linewidth=2),
                     whiskerprops=dict(color=PALETTE["neutral"]),
                     capprops=dict(color=PALETTE["neutral"]),
                     flierprops=dict(marker="o", markersize=3, alpha=0.3,
                                     markerfacecolor=PALETTE["neutral"], linestyle="none"))
    bp["boxes"][0].set_facecolor(PALETTE["retain"])
    bp["boxes"][1].set_facecolor(PALETTE["churn"])
    ax5.set_xticks([1, 2])
    ax5.set_xticklabels(["Retained", "Churned"])
    ax5.set_title("Days since last login")
    ax5.set_ylabel("Days inactive")
    ax5.yaxis.grid(True); ax5.set_axisbelow(True)

    # ── G: Payment failures ──────────────────────────────────────────────────
    ax6 = fig.add_subplot(gs[2, 0])
    pf_churn = df.groupby("payment_failures")["churned"].mean() * 100
    ax6.bar(pf_churn.index, pf_churn.values,
            color=[PALETTE["retain"], PALETTE["amber"], PALETTE["churn"], PALETTE["churn"]],
            edgecolor="white", linewidth=0.8)
    for i, v in enumerate(pf_churn.values):
        ax6.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax6.set_title("Churn rate by payment failures")
    ax6.set_xlabel("Payment failures")
    ax6.set_ylabel("Churn rate (%)")
    ax6.set_xticks(pf_churn.index)
    ax6.yaxis.grid(True); ax6.set_axisbelow(True)

    # ── H: Features used ─────────────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, 1])
    feat_churn = df.groupby("features_used")["churned"].mean() * 100
    ax7.plot(feat_churn.index, feat_churn.values, color=PALETTE["purple"],
             linewidth=2, marker="o", markersize=5)
    ax7.fill_between(feat_churn.index, feat_churn.values, alpha=0.12, color=PALETTE["purple"])
    ax7.set_title("Churn rate by features used")
    ax7.set_xlabel("Features used (count)")
    ax7.set_ylabel("Churn rate (%)")
    ax7.yaxis.grid(True); ax7.set_axisbelow(True)

    # ── I: Correlation heatmap ───────────────────────────────────────────────
    ax8 = fig.add_subplot(gs[2, 2])
    num_cols = ["tenure_months", "logins_per_month", "features_used",
                "support_tickets", "payment_failures", "nps_score",
                "days_inactive", "churned"]
    corr = df[num_cols].corr()[["churned"]].drop("churned")
    corr_sorted = corr.sort_values("churned")
    bar_colors = [PALETTE["churn"] if v > 0 else PALETTE["retain"] for v in corr_sorted["churned"]]
    ax8.barh(corr_sorted.index, corr_sorted["churned"], color=bar_colors,
             edgecolor="white", linewidth=0.8)
    ax8.axvline(0, color=PALETTE["neutral"], linewidth=0.8, linestyle="--")
    ax8.set_title("Correlation with churn")
    ax8.set_xlabel("Pearson r")
    ax8.xaxis.grid(True); ax8.set_axisbelow(True)

    fig.savefig(f"{OUT}/fig1_eda.png", dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    plt.close(fig)
    print("  ✓ fig1_eda.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["engagement_score"] = (
        df["logins_per_month"] * 0.4
        + df["features_used"]  * 0.4
        - df["days_inactive"]  * 0.02
    ).clip(lower=0).round(3)

    df["risk_score"] = (
        df["payment_failures"] * 2
        + df["support_tickets"] * 0.5
        - df["nps_score"]       * 0.3
        + df["days_inactive"]   * 0.05
    ).clip(lower=0).round(3)

    df["plan_enc"] = df["plan"].map({"Basic": 0, "Standard": 1, "Premium": 2})
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4. MODELLING
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "age", "plan_enc", "tenure_months", "logins_per_month",
    "features_used", "monthly_spend", "support_tickets",
    "payment_failures", "nps_score", "days_inactive",
    "engagement_score", "risk_score",
]
FEATURE_LABELS = {
    "age":               "Age",
    "plan_enc":          "Plan tier",
    "tenure_months":     "Tenure (months)",
    "logins_per_month":  "Logins / month",
    "features_used":     "Features used",
    "monthly_spend":     "Monthly spend",
    "support_tickets":   "Support tickets",
    "payment_failures":  "Payment failures",
    "nps_score":         "NPS score",
    "days_inactive":     "Days inactive",
    "engagement_score":  "Engagement score",
    "risk_score":        "Risk score",
}

def train_models(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, max_depth=8,
                                random_state=42, class_weight="balanced")
    rf.fit(X_train, y_train)
    rf_pred  = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_auc   = roc_auc_score(y_test, rf_proba)
    rf_cv    = cross_val_score(rf, X, y, cv=5, scoring="roc_auc").mean()

    # Logistic Regression
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
    ])
    lr_pipe.fit(X_train, y_train)
    lr_pred  = lr_pipe.predict(X_test)
    lr_proba = lr_pipe.predict_proba(X_test)[:, 1]
    lr_auc   = roc_auc_score(y_test, lr_proba)

    print(f"\n  Random Forest  AUC: {rf_auc:.4f}  (CV mean: {rf_cv:.4f})")
    print(f"  Logistic Reg.  AUC: {lr_auc:.4f}")
    print("\n  Random Forest classification report:")
    print(classification_report(y_test, rf_pred, target_names=["Retained", "Churned"]))

    return {
        "rf": rf, "lr": lr_pipe,
        "X_test": X_test, "y_test": y_test,
        "rf_proba": rf_proba, "lr_proba": lr_proba,
        "rf_pred": rf_pred,
        "rf_auc": rf_auc, "lr_auc": lr_auc,
        "rf_importances": pd.Series(
            rf.feature_importances_,
            index=[FEATURE_LABELS[c] for c in FEATURE_COLS]
        ).sort_values(ascending=False),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. MODEL RESULTS DASHBOARD  (Figure 2)
# ─────────────────────────────────────────────────────────────────────────────

def plot_model(results: dict):
    fig = plt.figure(figsize=(16, 10), facecolor=PALETTE["bg"])
    fig.suptitle("Churn Prediction Model — Results & Feature Importance",
                 fontsize=15, fontweight="medium", y=0.98, color=PALETTE["text"])
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.52, wspace=0.38)

    # ── A: Feature importance ────────────────────────────────────────────────
    ax0 = fig.add_subplot(gs[:, 0])
    imp = results["rf_importances"]
    bar_colors = [PALETTE["churn"] if i < 4 else PALETTE["amber"] if i < 7 else PALETTE["neutral"]
                  for i in range(len(imp))]
    ax0.barh(imp.index[::-1], imp.values[::-1], color=bar_colors[::-1],
             edgecolor="white", linewidth=0.8)
    ax0.set_title("Feature importance (Random Forest)")
    ax0.set_xlabel("Importance score")
    ax0.xaxis.grid(True); ax0.set_axisbelow(True)
    for i, (val, label) in enumerate(zip(imp.values[::-1], imp.index[::-1])):
        ax0.text(val + 0.001, i, f"{val:.3f}", va="center", fontsize=8)

    # ── B: ROC curves ────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 1])
    for label, proba, color in [
        ("Random Forest", results["rf_proba"], PALETTE["purple"]),
        ("Logistic Reg.",  results["lr_proba"], PALETTE["amber"]),
    ]:
        fpr, tpr, _ = roc_curve(results["y_test"], proba)
        auc = roc_auc_score(results["y_test"], proba)
        ax1.plot(fpr, tpr, color=color, linewidth=2, label=f"{label} (AUC={auc:.3f})")
    ax1.plot([0, 1], [0, 1], "--", color=PALETTE["neutral"], linewidth=1)
    ax1.set_title("ROC curves")
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.legend(frameon=True)
    ax1.yaxis.grid(True); ax1.xaxis.grid(True); ax1.set_axisbelow(True)

    # ── C: Confusion matrix ──────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    cm = confusion_matrix(results["y_test"], results["rf_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["Retained", "Churned"])
    disp.plot(ax=ax2, colorbar=False, cmap="RdYlGn_r")
    ax2.set_title("Confusion matrix (Random Forest)")
    ax2.images[0].set_clim(0, cm.max())

    # ── D: Churn probability distribution ────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    prob_retained = results["rf_proba"][results["y_test"] == 0]
    prob_churned  = results["rf_proba"][results["y_test"] == 1]
    ax3.hist(prob_retained, bins=30, alpha=0.7, color=PALETTE["retain"],
             label="Retained", edgecolor="white", linewidth=0.4)
    ax3.hist(prob_churned,  bins=30, alpha=0.7, color=PALETTE["churn"],
             label="Churned",  edgecolor="white", linewidth=0.4)
    ax3.axvline(0.5, color=PALETTE["neutral"], linestyle="--", linewidth=1.2, label="Threshold 0.5")
    ax3.set_title("Predicted churn probability distribution")
    ax3.set_xlabel("Predicted probability")
    ax3.set_ylabel("Customers")
    ax3.legend(frameon=False)
    ax3.yaxis.grid(True); ax3.set_axisbelow(True)

    # ── E: Risk segments ─────────────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 2])
    proba_all = results["rf"].predict_proba(
        results["X_test"]
    )[:, 1]
    bins = pd.cut(proba_all, bins=[0, 0.25, 0.5, 0.75, 1.0],
                  labels=["Low\n(<25%)", "Medium\n(25–50%)", "High\n(50–75%)", "Critical\n(>75%)"])
    seg_counts = bins.value_counts().sort_index()
    seg_colors = [PALETTE["retain"], PALETTE["amber"], PALETTE["churn"], "#8B1A1A"]
    bars = ax4.bar(seg_counts.index, seg_counts.values,
                   color=seg_colors, edgecolor="white", linewidth=1)
    for bar, val in zip(bars, seg_counts.values):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 str(val), ha="center", fontsize=9)
    ax4.set_title("Customers by churn risk segment")
    ax4.set_xlabel("Risk segment")
    ax4.set_ylabel("Customers")
    ax4.yaxis.grid(True); ax4.set_axisbelow(True)

    fig.savefig(f"{OUT}/fig2_model.png", dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    plt.close(fig)
    print("  ✓ fig2_model.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. RETENTION INSIGHTS CHART  (Figure 3)
# ─────────────────────────────────────────────────────────────────────────────

def plot_retention_insights(df: pd.DataFrame):
    fig = plt.figure(figsize=(16, 6), facecolor=PALETTE["bg"])
    fig.suptitle("Retention Opportunity Analysis",
                 fontsize=15, fontweight="medium", y=1.01, color=PALETTE["text"])
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)

    # ── A: Churn rate by engagement quartile ─────────────────────────────────
    ax0 = fig.add_subplot(gs[0])
    df["eng_quartile"] = pd.qcut(df["engagement_score"], 4,
                                 labels=["Q1\n(lowest)", "Q2", "Q3", "Q4\n(highest)"])
    eng_churn = df.groupby("eng_quartile", observed=True)["churned"].mean() * 100
    bar_colors = [PALETTE["churn"], PALETTE["amber"], PALETTE["amber"], PALETTE["retain"]]
    bars = ax0.bar(eng_churn.index, eng_churn.values, color=bar_colors,
                   edgecolor="white", linewidth=1, width=0.55)
    for bar, val in zip(bars, eng_churn.values):
        ax0.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f"{val:.1f}%", ha="center", fontsize=9.5)
    ax0.set_title("Churn rate by engagement level")
    ax0.set_xlabel("Engagement quartile")
    ax0.set_ylabel("Churn rate (%)")
    ax0.set_ylim(0, eng_churn.max() * 1.3)
    ax0.yaxis.grid(True); ax0.set_axisbelow(True)

    # ── B: Tenure cohort churn ────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[1])
    df["tenure_band"] = pd.cut(df["tenure_months"],
                               bins=[0, 6, 12, 24, 48, 72],
                               labels=["0–6m", "6–12m", "12–24m", "24–48m", "48m+"])
    ten_churn = df.groupby("tenure_band", observed=True)["churned"].mean() * 100
    ax1.plot(ten_churn.index, ten_churn.values, color=PALETTE["purple"],
             linewidth=2.5, marker="o", markersize=7, zorder=3)
    ax1.fill_between(range(len(ten_churn)), ten_churn.values,
                     alpha=0.12, color=PALETTE["purple"])
    ax1.set_xticks(range(len(ten_churn)))
    ax1.set_xticklabels(ten_churn.index)
    ax1.set_title("Churn rate by tenure cohort")
    ax1.set_xlabel("Customer tenure")
    ax1.set_ylabel("Churn rate (%)")
    ax1.yaxis.grid(True); ax1.set_axisbelow(True)

    # ── C: Revenue at risk by segment ────────────────────────────────────────
    ax2 = fig.add_subplot(gs[2])
    at_risk = df[df["churned"] == 1].groupby("plan")["monthly_spend"].sum().reindex(
        ["Basic", "Standard", "Premium"])
    bar_colors2 = [PALETTE["churn"], PALETTE["amber"], PALETTE["retain"]]
    bars2 = ax2.bar(at_risk.index, at_risk.values,
                    color=bar_colors2, edgecolor="white", linewidth=1, width=0.5)
    for bar, val in zip(bars2, at_risk.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                 f"${val:,.0f}", ha="center", fontsize=9.5)
    ax2.set_title("Monthly revenue lost to churn by plan")
    ax2.set_xlabel("Plan")
    ax2.set_ylabel("Monthly revenue lost ($)")
    ax2.yaxis.grid(True); ax2.set_axisbelow(True)

    fig.savefig(f"{OUT}/fig3_retention.png", dpi=150, bbox_inches="tight",
                facecolor=PALETTE["bg"])
    plt.close(fig)
    print("  ✓ fig3_retention.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7. EXPORTS
# ─────────────────────────────────────────────────────────────────────────────

def export_data(df: pd.DataFrame, results: dict):
    df.to_csv(f"{OUT}/churn_dataset.csv", index=False)

    metrics = {
        "random_forest_auc":  results["rf_auc"],
        "logistic_reg_auc":   results["lr_auc"],
        "total_customers":    len(df),
        "churn_rate_pct":     round(df["churned"].mean() * 100, 2),
        "churned_count":      int(df["churned"].sum()),
        "monthly_rev_at_risk": round(df[df["churned"] == 1]["monthly_spend"].sum(), 2),
    }
    pd.DataFrame([metrics]).to_csv(f"{OUT}/model_metrics.csv", index=False)

    imp_df = results["rf_importances"].reset_index()
    imp_df.columns = ["feature", "importance"]
    imp_df.to_csv(f"{OUT}/feature_importance.csv", index=False)

    print("  ✓ churn_dataset.csv")
    print("  ✓ model_metrics.csv")
    print("  ✓ feature_importance.csv")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n[1] Generating dataset...")
    df_raw = generate_dataset(n=1500)

    print("[2] Engineering features...")
    df = engineer_features(df_raw)

    print("[3] Plotting EDA dashboard...")
    plot_eda(df)

    print("[4] Training models...")
    results = train_models(df)

    print("[5] Plotting model results...")
    plot_model(results)

    print("[6] Plotting retention insights...")
    plot_retention_insights(df)

    print("[7] Exporting data...")
    export_data(df, results)

    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    print(f"  Customers analysed : {len(df):,}")
    print(f"  Churn rate         : {df['churned'].mean():.1%}")
    print(f"  RF model AUC       : {results['rf_auc']:.4f}")
    print(f"  Monthly rev at risk: ${df[df['churned']==1]['monthly_spend'].sum():,.2f}")
    print(f"  Top churn driver   : {results['rf_importances'].index[0]}")
    print(f"{'='*50}\n")
