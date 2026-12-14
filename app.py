import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)

st.set_page_config(
    page_title="4Ps Children Beneficiaries Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Number of Children Beneficiaries of the 4Ps Program")
st.caption("Descriptive analytics and classification model comparison")

ELEMENTARY = "Elementary (6-11 years)"
HIGH_SCHOOL = "High School (12-18 years)"
REQUIRED = ["Region", ELEMENTARY, HIGH_SCHOOL]

def sample_data():
    # These are the simulated values used in the submitted Colab notebook.
    data = {
        "Region": [
            "NCR", "CAR", "Region I", "Region II", "Region III",
            "Region IV-A", "MIMAROPA", "Region V", "Region VI",
            "Region VII", "Region VIII", "Region IX", "Region X",
            "Region XI", "Region XII", "CARAGA", "BARMM"
        ],
        ELEMENTARY: [
            125000, 45000, 98000, 72000, 185000, 210000, 89000,
            245000, 195000, 180000, 165000, 140000, 155000,
            138000, 148000, 95000, 280000
        ],
        HIGH_SCHOOL: [
            95000, 32000, 78000, 55000, 140000, 160000, 68000,
            190000, 150000, 135000, 125000, 105000, 115000,
            102000, 110000, 72000, 210000
        ]
    }
    frame = pd.DataFrame(data)
    frame["Total Beneficiary Children"] = frame[ELEMENTARY] + frame[HIGH_SCHOOL]
    return frame

st.sidebar.header("Data")
uploaded = st.sidebar.file_uploader("Upload a CSV dataset (optional)", type=["csv"])

if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        missing = [col for col in REQUIRED if col not in df.columns]
        if missing:
            st.error("The CSV is missing required columns: " + ", ".join(missing))
            st.stop()
        df = df.copy()
        for col in [ELEMENTARY, HIGH_SCHOOL]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=REQUIRED)
        if df.empty:
            st.error("The uploaded CSV has no usable rows.")
            st.stop()
        df["Total Beneficiary Children"] = df[ELEMENTARY] + df[HIGH_SCHOOL]
        data_note = "Uploaded CSV dataset"
    except Exception as exc:
        st.error(f"Could not read the CSV file: {exc}")
        st.stop()
else:
    df = sample_data()
    data_note = "Simulated sample data copied from the submitted Colab notebook"

st.info(
    f"**Data source:** {data_note}. "
    "The default values are simulated examples, not verified official 4Ps statistics. "
    "Upload a CSV containing Region, Elementary (6-11 years), and "
    "High School (12-18 years) to analyze your own data."
)

if len(df) < 6:
    st.warning("At least 6 valid regional rows are needed for the classification model comparison.")
    st.dataframe(df, use_container_width=True)
    st.stop()

df = df.reset_index(drop=True)

st.subheader("Dataset Overview")
c1, c2, c3 = st.columns(3)
c1.metric("Number of regions", f"{len(df):,}")
c2.metric("Elementary beneficiaries", f"{int(df[ELEMENTARY].sum()):,}")
c3.metric("High school beneficiaries", f"{int(df[HIGH_SCHOOL].sum()):,}")
st.dataframe(df, use_container_width=True)

st.subheader("1. Descriptive Analytics")
melted = df.melt(
    id_vars=["Region"],
    value_vars=[ELEMENTARY, HIGH_SCHOOL],
    var_name="Age Group",
    value_name="Number of Children"
)
fig, ax = plt.subplots(figsize=(13, 6))
sns.barplot(data=melted, x="Region", y="Number of Children", hue="Age Group", ax=ax)
ax.set_title("Number of Children Beneficiaries by Region and Age Group")
ax.set_xlabel("Region")
ax.set_ylabel("Number of Children Beneficiaries")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

regional_totals = df.groupby("Region")["Total Beneficiary Children"].sum().sort_values(ascending=False)
left, right = st.columns(2)
with left:
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.pie(
        regional_totals.values,
        labels=regional_totals.index,
        autopct="%1.1f%%",
        startangle=140,
        wedgeprops={"edgecolor": "white", "linewidth": 1}
    )
    ax.set_title("Percentage Share of Child Beneficiaries by Region")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with right:
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.scatterplot(
        data=df, x=ELEMENTARY, y=HIGH_SCHOOL,
        hue="Region", s=120, ax=ax, legend=False
    )
    for _, row in df.iterrows():
        ax.annotate(
            str(row["Region"]),
            (row[ELEMENTARY], row[HIGH_SCHOOL]),
            xytext=(4, 4), textcoords="offset points", fontsize=8
        )
    ax.set_title("Elementary vs. High School Beneficiaries")
    ax.set_xlabel("Elementary Beneficiaries (6–11 years)")
    ax.set_ylabel("High School Beneficiaries (12–18 years)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.subheader("2. Classification Modeling")
st.write(
    "A region is labeled **High Beneficiary** when its total is above the dataset median; "
    "otherwise it is labeled **Low/Moderate Beneficiary**. The models use the elementary "
    "and high-school counts as input features."
)

median_beneficiaries = df["Total Beneficiary Children"].median()
df["Is_High_Beneficiary"] = (
    df["Total Beneficiary Children"] > median_beneficiaries
).astype(int)

X = df[[ELEMENTARY, HIGH_SCHOOL]]
y = df["Is_High_Beneficiary"]

if y.nunique() < 2 or y.value_counts().min() < 2:
    st.warning("The current data does not contain enough examples in both classes for a stratified train/test split.")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

models = {
    "Gaussian Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42)
}

predictions = {}
probabilities = {}
metric_rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    predictions[name] = pred
    probabilities[name] = prob
    metric_rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-Score": f1_score(y_test, pred, zero_division=0)
    })

metrics_df = pd.DataFrame(metric_rows).set_index("Model")
st.write(f"**Target median threshold:** {median_beneficiaries:,.0f} children")
st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)

st.subheader("3. Confusion Matrix Comparison")
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, (name, pred) in zip(axes.flat, predictions.items()):
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Low/Moderate", "High"],
        yticklabels=["Low/Moderate", "High"],
        ax=ax
    )
    ax.set_title(name)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("4. ROC Curve Comparison")
fig, ax = plt.subplots(figsize=(8, 6))
for name, prob in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC = {roc_auc:.4f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.05])
ax.set_xlabel("False Positive Rate (1 - Specificity)")
ax.set_ylabel("True Positive Rate (Sensitivity)")
ax.set_title("ROC Curve Comparison")
ax.legend(loc="lower right")
ax.grid(True, linestyle=":", alpha=0.5)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

with st.expander("Classification reports"):
    for name, pred in predictions.items():
        st.markdown(f"**{name}**")
        report = classification_report(
            y_test, pred,
            labels=[0, 1],
            target_names=["Low/Moderate", "High"],
            zero_division=0,
            output_dict=True
        )
        st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

st.caption(
    "Note: The default notebook data has only 17 regional rows. "
    "Model metrics can vary substantially with such a small dataset and should not be treated "
    "as proof of real-world predictive performance."
)
