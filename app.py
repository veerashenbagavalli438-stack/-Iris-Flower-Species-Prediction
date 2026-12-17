import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import os

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="Iris Flower Species Predictor Pro",
    page_icon="🌸",
    layout="wide"
)

st.title("🌸 Iris Flower Species Prediction & Analytics Pro")
st.markdown("An interactive Machine Learning web application featuring **multi-model comparison**, **live predictions**, **EDA visualizations**, and **batch prediction**.")

# ---------------- Data Loading ----------------
@st.cache_data
def load_data():
    if os.path.exists("iris dataset.xlsx"):
        df = pd.read_excel("iris dataset.xlsx")
        # Standardize column names if needed
        df.columns = [c.strip() for c in df.columns]
    else:
        iris = load_iris(as_frame=True)
        df = iris.frame
        df['species'] = df['target'].map({0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'})
        df = df.drop(columns=['target'])
        df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
    return df

df = load_data()

# Identify feature & target columns dynamically
target_col = df.columns[-1]
feature_cols = list(df.columns[:-1])

X = df[feature_cols]
y = df[target_col]

# ---------------- Sidebar: Model Selection ----------------
st.sidebar.header("⚙️ Model Configuration")
model_name = st.sidebar.selectbox(
    "Choose ML Model",
    ("Random Forest", "Support Vector Machine (SVM)", "Logistic Regression", "K-Nearest Neighbors (KNN)")
)

test_size = st.sidebar.slider("Test Set Size (%)", 10, 40, 20, step=5) / 100.0

# Split & Scale Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize Models
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine (SVM)": SVC(probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
    "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5)
}

model = models[model_name]
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

st.sidebar.metric(label=f"{model_name} Accuracy", value=f"{acc * 100:.2f}%")

# ---------------- Main Tabs ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Live Prediction", 
    "📊 EDA Dashboard", 
    "📈 Model Comparison", 
    "📂 Batch Prediction"
])

# === TAB 1: LIVE PREDICTION ===
with tab1:
    st.subheader("Enter Flower Measurements")
    col1, col2 = st.columns([1, 1.2])

    user_inputs = {}
    with col1:
        for col in feature_cols:
            min_val = float(df[col].min())
            max_val = float(df[col].max())
            mean_val = float(df[col].mean())
            user_inputs[col] = st.slider(
                f"{col.replace('_', ' ').title()} (cm)",
                min_value=min_val,
                max_value=max_val,
                value=mean_val,
                step=0.1
            )
        
        input_df = pd.DataFrame([user_inputs])
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]

    with col2:
        st.success(f"### Predicted Species: **{str(prediction).upper()}**")
        st.write(f"Model Used: **{model_name}** | Accuracy: **{acc*100:.2f}%**")
        
        prob_df = pd.DataFrame({
            "Species": model.classes_,
            "Probability (%)": probabilities * 100
        })
        fig_prob = px.bar(
            prob_df, x="Species", y="Probability (%)", color="Species",
            text_auto=".1f", title="Prediction Confidence Score",
            range_y=[0, 100]
        )
        st.plotly_chart(fig_prob, use_container_width=True)

# === TAB 2: EDA DASHBOARD ===
with tab2:
    st.subheader("Exploratory Data Analysis")
    c1, c2 = st.columns(2)
    with c1:
        x_axis = st.selectbox("X-Axis Feature", feature_cols, index=0)
    with c2:
        y_axis = st.selectbox("Y-Axis Feature", feature_cols, index=2)

    fig_scatter = px.scatter(
        df, x=x_axis, y=y_axis, color=target_col,
        title=f"{x_axis.title()} vs {y_axis.title()} by Species",
        size_max=10
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.write("### Feature Correlation Heatmap")
    corr = df[feature_cols].corr()
    fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale="Blues", title="Correlation Matrix")
    st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("View Raw Dataset"):
        st.dataframe(df, use_container_width=True)

# === TAB 3: MODEL COMPARISON & EVALUATION ===
with tab3:
    st.subheader("Compare All Machine Learning Models")
    results = []
    for name, clf in models.items():
        clf.fit(X_train_scaled, y_train)
        preds = clf.predict(X_test_scaled)
        results.append({"Model": name, "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2)})
    
    res_df = pd.DataFrame(results).sort_values(by="Accuracy (%)", ascending=False)
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        fig_comp = px.bar(res_df, x="Model", y="Accuracy (%)", color="Model", text_auto=True, range_y=[0, 105])
        st.plotly_chart(fig_comp, use_container_width=True)
    with col_m2:
        st.write(f"### Confusion Matrix ({model_name})")
        cm = confusion_matrix(y_test, y_pred)
        labels = [str(c) for c in model.classes_]
        fig_cm = ff.create_annotated_heatmap(z=cm, x=labels, y=labels, colorscale="Viridis")
        fig_cm.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
        st.plotly_chart(fig_cm, use_container_width=True)

# === TAB 4: BATCH PREDICTION ===
with tab4:
    st.subheader("Upload CSV / Excel for Batch Prediction")
    st.info(f"Upload a file containing these columns: `{', '.join(feature_cols)}`")
    uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            batch_df = pd.read_csv(uploaded_file)
        else:
            batch_df = pd.read_excel(uploaded_file)
        
        try:
            batch_scaled = scaler.transform(batch_df[feature_cols])
            batch_df["Predicted_Species"] = model.predict(batch_scaled)
            st.success("Batch Prediction Completed!")
            st.dataframe(batch_df, use_container_width=True)
            
            csv = batch_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Predictions as CSV",
                data=csv,
                file_name="iris_batch_predictions.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"Column mismatch error: {e}")