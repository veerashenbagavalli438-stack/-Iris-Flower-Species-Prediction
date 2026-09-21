import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score 

iris = load_iris()

X = iris.data
y = iris.target

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["Flower Species"] = iris.target_names[iris.target]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)


# ==============================
# STREAMLIT TITLE
# ==============================

st.title("🌸 Iris Flower Species Prediction")

st.write(
    "Enter the flower measurements to predict the Iris flower species."
)


# ==============================
# INPUT
# ==============================

st.subheader("🌱 Enter Flower Measurements")

sepal_length = st.number_input(
    "Sepal Length",
    min_value=0.0,
    value=5.1
)

sepal_width = st.number_input(
    "Sepal Width",
    min_value=0.0,
    value=3.5
)

petal_length = st.number_input(
    "Petal Length",
    min_value=0.0,
    value=1.4
)

petal_width = st.number_input(
    "Petal Width",
    min_value=0.0,
    value=0.2
)


# ==============================
# PREDICTION
# ==============================

if st.button("🔮 Predict Flower"):

    new_flower = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    prediction = model.predict(new_flower)

    flower_name = iris.target_names[prediction[0]]

    st.success(
        f"🌸 Predicted Flower Species: {flower_name.capitalize()}"
    )

    st.info(
        f"🎯 Model Accuracy: {accuracy * 100:.2f}%"
    )


# ==============================
# FLOWER COUNT
# ==============================

st.subheader("📊 Flower Species Distribution")

flower_counts = df["Flower Species"].value_counts()


# ==============================
# BAR GRAPH
# ==============================

st.write("### 📊 Bar Graph")

fig1, ax1 = plt.subplots()

ax1.bar(
    flower_counts.index,
    flower_counts.values
)

ax1.set_xlabel("Flower Species")
ax1.set_ylabel("Number of Flowers")
ax1.set_title("Iris Flower Species Count")

st.pyplot(fig1)


# ==============================
# PIE GRAPH
# ==============================

st.write("### 🥧 Pie Graph")

fig2, ax2 = plt.subplots()

ax2.pie(
    flower_counts.values,
    labels=flower_counts.index,
    autopct="%1.1f%%"
)

ax2.set_title("Iris Flower Species Distribution")

st.pyplot(fig2)