import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

st.set_page_config(page_title="Spotify Churn Prediction", layout="centered")
st.title("🎧 Spotify User Churn Prediction")

df = pd.read_csv("spotify_churn_dataset.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

df = df.drop("user_id", axis=1)

df = pd.get_dummies(df, drop_first=True)

X = df.drop("is_churned", axis=1)
y = df["is_churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)

lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

def get_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred)
    }

lr_metrics = get_metrics(y_test, lr_pred)
rf_metrics = get_metrics(y_test, rf_pred)

st.subheader("📊 Model Performance Metrics")

metrics_df = pd.DataFrame({
    "Metric": lr_metrics.keys(),
    "Logistic Regression": lr_metrics.values(),
    "Random Forest": rf_metrics.values()
})

st.dataframe(metrics_df)

st.subheader("🧮 Confusion Matrix (Random Forest)")

cm = confusion_matrix(y_test, rf_pred)

fig, ax = plt.subplots()
ax.matshow(cm)
for (i, j), val in zip([(0,0),(0,1),(1,0),(1,1)], cm.flatten()):
    ax.text(j, i, val, ha="center", va="center")

ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

st.subheader("Accuracy Comparison")

acc_df = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [
        lr_metrics["Accuracy"],
        rf_metrics["Accuracy"]
    ]
})

st.bar_chart(acc_df.set_index("Model"))

st.subheader("Churn vs Subscription Type")

df_plot = pd.read_csv("spotify_churn_dataset.csv")
churn_by_sub = df_plot.groupby(
    ["subscription_type", "is_churned"]
).size().unstack()

fig2, ax2 = plt.subplots()
churn_by_sub.plot(kind="bar", ax=ax2)
ax2.set_xlabel("Subscription Type")
ax2.set_ylabel("Number of Users")
ax2.set_title("Churn vs Subscription Type")

st.pyplot(fig2)