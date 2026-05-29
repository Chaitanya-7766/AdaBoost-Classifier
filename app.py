import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split
)

from sklearn.preprocessing import LabelEncoder

from sklearn.ensemble import AdaBoostClassifier

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="AdaBoost Titanic Classification",
    page_icon="🚢",
    layout="wide"
)

# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
    color: white;
}

h1, h2, h3 {
    color: #00F5FF;
}

.stButton>button {
    background-color: #00F5FF;
    color: black;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# =====================================
# TITLE
# =====================================

st.title("🚢 Titanic Survival Prediction using AdaBoost")

st.markdown("---")

# =====================================
# LOAD DATASET
# =====================================

df = sns.load_dataset('titanic')

# =====================================
# SELECT IMPORTANT COLUMNS
# =====================================

df = df[
    [
        'survived',
        'pclass',
        'sex',
        'age',
        'sibsp',
        'parch',
        'fare',
        'embarked'
    ]
]

# =====================================
# HANDLE MISSING VALUES
# =====================================

df['age'] = df['age'].fillna(df['age'].median())

df['embarked'] = df['embarked'].fillna(
    df['embarked'].mode()[0]
)

# =====================================
# LABEL ENCODING
# =====================================

encoder = LabelEncoder()

df['sex'] = encoder.fit_transform(df['sex'])

df['embarked'] = encoder.fit_transform(df['embarked'])

# =====================================
# DATA PREVIEW
# =====================================

st.subheader("📊 Dataset Preview")

st.dataframe(df.head())

# =====================================
# DATASET SHAPE
# =====================================

st.subheader("📐 Dataset Shape")

st.write(df.shape)

# =====================================
# VISUALIZATION
# =====================================

st.subheader("📈 Data Visualization")

col1, col2 = st.columns(2)

# -------- SURVIVAL COUNT --------

with col1:

    fig1, ax1 = plt.subplots(figsize=(4,3))

    sns.countplot(
        x='survived',
        data=df,
        ax=ax1
    )

    ax1.set_title("Survival Distribution")

    st.pyplot(fig1)

# -------- FARE VS AGE --------

with col2:

    fig2, ax2 = plt.subplots(figsize=(4,3))

    scatter = ax2.scatter(
        df['age'],
        df['fare'],
        c=df['survived']
    )

    ax2.set_xlabel("Age")

    ax2.set_ylabel("Fare")

    ax2.set_title("Age vs Fare")

    st.pyplot(fig2)

# =====================================
# HEATMAP
# =====================================

st.subheader("🔥 Correlation Heatmap")

fig_heat, ax_heat = plt.subplots(figsize=(8,6))

sns.heatmap(
    df.corr(),
    cmap='coolwarm',
    linewidths=0.5,
    annot=True,
    ax=ax_heat
)

ax_heat.set_title("Correlation Heatmap")

st.pyplot(fig_heat)

# =====================================
# FEATURES & TARGET
# =====================================

X = df.drop('survived', axis=1)

y = df['survived']

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# BASE ESTIMATOR
# =====================================

base_model = DecisionTreeClassifier(
    max_depth=1
)

# =====================================
# ADABOOST MODEL
# =====================================

model = AdaBoostClassifier(
    estimator=base_model,
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

# =====================================
# TRAIN MODEL
# =====================================

model.fit(X_train, y_train)

# =====================================
# PREDICTIONS
# =====================================

y_pred = model.predict(X_test)

# =====================================
# ACCURACY
# =====================================

accuracy = accuracy_score(y_test, y_pred)

# =====================================
# MODEL PERFORMANCE
# =====================================

st.subheader("📊 Model Performance")

m1, m2 = st.columns(2)

with m1:

    st.metric(
        "Accuracy",
        round(accuracy, 4)
    )

with m2:

    st.metric(
        "Correct Predictions",
        f"{(y_pred == y_test).sum()}/{len(y_test)}"
    )

# =====================================
# MODEL PARAMETERS
# =====================================

st.subheader("⚙️ Model Parameters")

st.write({
    "n_estimators": 100,
    "learning_rate": 0.1,
    "base_estimator": "Decision Tree (max_depth=1)"
})

# =====================================
# CONFUSION MATRIX
# =====================================

st.subheader("📉 Confusion Matrix")

fig3, ax3 = plt.subplots(figsize=(4,3))

cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax3
)

ax3.set_title("Confusion Matrix")

ax3.set_xlabel("Predicted")

ax3.set_ylabel("Actual")

st.pyplot(fig3)

# =====================================
# CLASSIFICATION REPORT
# =====================================

st.subheader("🧠 Classification Report")

report = classification_report(
    y_test,
    y_pred,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df)

# =====================================
# FEATURE IMPORTANCE
# =====================================

st.subheader("⭐ Feature Importance")

importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

importance = importance.sort_values(
    by='Importance',
    ascending=False
)

fig4, ax4 = plt.subplots(figsize=(7,5))

ax4.barh(
    importance['Feature'],
    importance['Importance']
)

ax4.set_xlabel("Importance")

ax4.set_ylabel("Feature")

ax4.set_title("Feature Importance")

ax4.invert_yaxis()

st.pyplot(fig4)

# =====================================
# USER INPUT SECTION
# =====================================

st.markdown("---")

st.subheader("🚢 Predict Titanic Survival")

c1, c2 = st.columns(2)

with c1:

    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3]
    )

    sex = st.selectbox(
        "Sex",
        ["Male", "Female"]
    )

    age = st.slider(
        "Age",
        1,
        80,
        25
    )

    sibsp = st.slider(
        "Siblings/Spouses",
        0,
        8,
        0
    )

with c2:

    parch = st.slider(
        "Parents/Children",
        0,
        6,
        0
    )

    fare = st.slider(
        "Fare",
        0.0,
        600.0,
        50.0
    )

    embarked = st.selectbox(
        "Embarked",
        ["C", "Q", "S"]
    )

# =====================================
# ENCODE USER INPUT
# =====================================

sex_value = 1 if sex == "male" else 0

embarked_mapping = {
    "C": 0,
    "Q": 1,
    "S": 2
}

embarked_value = embarked_mapping[embarked]

# =====================================
# INPUT DATAFRAME
# =====================================

input_df = pd.DataFrame([[
    pclass,
    sex_value,
    age,
    sibsp,
    parch,
    fare,
    embarked_value
]], columns=X.columns)

# =====================================
# PREDICTION
# =====================================

prediction = model.predict(input_df)

result = (
    "Survived ✅"
    if prediction[0] == 1
    else "Did Not Survive ❌"
)

# =====================================
# BUTTON
# =====================================

if st.button("Predict Survival"):

    if prediction[0] == 1:

        st.success(f"🎉 Prediction: {result}")

    else:

        st.error(f"⚠️ Prediction: {result}")

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.info("Titanic Dataset + AdaBoost Classification + Streamlit")