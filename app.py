
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Load saved model and features
# --------------------------------

model = joblib.load("titanic_model.pkl")
model_features = joblib.load("model_features.pkl")

st.set_page_config(
    page_title="Titanic Predictor",
    page_icon="🚢"
)

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival probability.")

# --------------------------------
# 2. Passenger details
# --------------------------------

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["male", "female"])
    age = st.slider("Age", 0.0, 80.0, 28.0)
    embarked = st.selectbox(
        "Embarkation Port",
        ["Southampton", "Cherbourg", "Queenstown"]
    )

with col2:
    fare = st.number_input(
        "Fare Paid ($)", value=15.0, min_value=0.0
    )
    sibsp = st.number_input(
        "Siblings / Spouses aboard", value=0, min_value=0
    )
    parch = st.number_input(
        "Parents / Children aboard", value=0, min_value=0
    )

# --------------------------------
# 3. Predict survival
# --------------------------------

if st.button("Predict Survival", type="primary"):

    # Feature engineering
    is_alone = 1 if sibsp == 0 and parch == 0 else 0
    is_male = 1 if sex == "male" else 0
    is_adult_male = 1 if is_male and age >= 16 else 0

    # Input features
    input_data = {
        "pclass": pclass,
        "age": age,
        "sibsp": sibsp,
        "parch": parch,
        "fare": fare,
        "adult_male": is_adult_male,
        "alone": is_alone,
        "sex_male": is_male,
        "embarked_Q": int(embarked == "Queenstown"),
        "embarked_S": int(embarked == "Southampton"),
        "who_man": int(sex == "male" and age >= 16),
        "who_woman": int(sex == "female" and age >= 16)
    }

    try:
        # Get exact features expected by the model
        if hasattr(model, "feature_names_in_"):
            expected_features = list(model.feature_names_in_)
        else:
            expected_features = list(model_features)

        # Create input DataFrame
        input_df = pd.DataFrame([input_data])

        # Add missing expected columns with default zero
        for feature in expected_features:
            if feature not in input_df.columns:
                input_df[feature] = 0

        # Select columns in exact model order
        input_df = input_df[expected_features]

        # Make prediction
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]

        # Find survival probability using class labels
        classes = list(model.classes_)
        survival_index = classes.index(1)
        prob_survived = probability[survival_index]

        # Display result
        st.divider()

        if prediction == 1:
            st.success(
                f"🎉 Survived! Survival Chance: "
                f"{prob_survived * 100:.1f}%"
            )
        else:
            st.error(
                f"Did not survive. Survival Chance: "
                f"{prob_survived * 100:.1f}%"
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.write("Expected features:", expected_features)
        st.write("Available input features:", list(input_data.keys()))
