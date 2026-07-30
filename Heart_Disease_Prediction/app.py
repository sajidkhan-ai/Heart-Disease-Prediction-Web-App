import streamlit as st
import pandas as pd
import joblib
import os

# -----------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------
# Load the trained model
# -----------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")


@st.cache_resource
def load_model():
    """Load the trained model from the same folder as app.py."""
    try:
        if not os.path.exists(MODEL_PATH):
            return None
        
        model = joblib.load(MODEL_PATH)
        return model

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


model = load_model()

# -----------------------------------------------------------------------
# Sidebar — branding, status, and disclaimer
# -----------------------------------------------------------------------
with st.sidebar:
    st.markdown("# ❤️ HeartCheck")
    st.caption("AI-powered heart disease risk estimator")

    st.divider()

    st.markdown("### 🩺 Model Status")
    if model is not None:
        st.success("Model loaded and ready", icon="✅")
    else:
        st.error("Model not found", icon="🚫")

    st.divider()

    with st.expander("ℹ️ About this app", expanded=False):
        st.write(
            "This tool uses a **Random Forest** model trained on patient "
            "clinical data to estimate the likelihood of heart disease. "
            "Fill in the patient details and click **Predict**."
        )

    with st.expander("📋 Features used by the model"):
        st.write(
            "- Age\n"
            "- Sex\n"
            "- Chest Pain Type\n"
            "- Resting Blood Pressure\n"
            "- Cholesterol\n"
            "- Fasting Blood Sugar\n"
            "- Resting ECG\n"
            "- Max Heart Rate\n"
            "- Exercise-Induced Angina\n"
            "- Oldpeak\n"
            "- ST Slope"
        )

    st.divider()
    st.caption(
        "⚠️ Educational use only. Not a substitute for professional "
        "medical advice."
    )

# -----------------------------------------------------------------------
# Main header
# -----------------------------------------------------------------------
title_col, spacer_col = st.columns([5, 1])
with title_col:
    st.title("❤️ Heart Disease Prediction")
    st.write(
        "Enter the patient's clinical details below to estimate the "
        "likelihood of heart disease, along with a confidence score."
    )

# Friendly error if the model file is missing
if model is None:
    st.error(
        "⚠️ Model file 'model.pkl' was not found. "
        "Please make sure 'model.pkl' is placed in the same folder as this app."
    )
    st.stop()

st.write("")  # small vertical spacing

# -----------------------------------------------------------------------
# Input fields, grouped into clean bordered cards
# These match exactly the 11 features the model was trained on.
# -----------------------------------------------------------------------
input_tab, about_tab = st.tabs(["📝 Patient Details", "📊 Model Info"])

with input_tab:

    # --- Card 1: Demographics ---
    with st.container(border=True):
        st.markdown("#### 👤 Demographics")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input(
                "Age (years)", min_value=1, max_value=120, value=45, step=1
            )
        with col2:
            sex = st.selectbox("Sex", options=["Male", "Female"])

    # --- Card 2: Vital Signs ---
    with st.container(border=True):
        st.markdown("#### 🩺 Vital Signs")
        col1, col2, col3 = st.columns(3)
        with col1:
            resting_bp = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=1, max_value=300, value=120, step=1
            )
        with col2:
            cholesterol = st.number_input(
                "Cholesterol (mm/dl)", min_value=1, max_value=700, value=200, step=1
            )
        with col3:
            max_hr = st.number_input(
                "Max Heart Rate Achieved", min_value=60, max_value=220, value=150, step=1
            )

        col4, col5 = st.columns(2)
        with col4:
            fasting_bs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl?", options=["No", "Yes"]
            )
        with col5:
            resting_ecg = st.selectbox(
                "Resting ECG Result",
                options=["Normal", "ST (ST-T wave abnormality)",
                         "LVH (Left Ventricular Hypertrophy)"]
            )

    # --- Card 3: Heart Health Indicators ---
    with st.container(border=True):
        st.markdown("#### 💓 Heart Health Indicators")
        col1, col2 = st.columns(2)
        with col1:
            chest_pain_type = st.selectbox(
                "Chest Pain Type",
                options=["ATA (Atypical Angina)", "NAP (Non-Anginal Pain)",
                         "ASY (Asymptomatic)", "TA (Typical Angina)"]
            )
            exercise_angina = st.selectbox(
                "Exercise-Induced Angina", options=["No", "Yes"]
            )
        with col2:
            st_slope = st.selectbox(
                "ST Slope (Peak Exercise)", options=["Up", "Flat", "Down"]
            )
            oldpeak = st.number_input(
                "Oldpeak (ST depression induced by exercise)",
                min_value=-10.0, max_value=10.0, value=0.0, step=0.1, format="%.1f"
            )

    st.write("")
    predict_clicked = st.button(
        "🔍 Predict Heart Disease Risk", use_container_width=True, type="primary"
    )

    # -----------------------------------------------------------------------
    # Prediction logic
    # -----------------------------------------------------------------------
    if predict_clicked:

        # ---------------------------------------------------------------
        # Input validation
        # ---------------------------------------------------------------
        errors = []
        if resting_bp <= 0:
            errors.append("Resting Blood Pressure must be greater than 0.")
        if cholesterol <= 0:
            errors.append("Cholesterol must be greater than 0.")
        if age <= 0:
            errors.append("Age must be greater than 0.")
        if max_hr <= 0:
            errors.append("Maximum Heart Rate must be greater than 0.")

        if errors:
            for e in errors:
                st.error(f"⚠️ {e}")
        else:
            try:
                # -----------------------------------------------------------
                # Encode categorical inputs EXACTLY as done in the notebook
                # -----------------------------------------------------------
                sex_map = {"Female": 0, "Male": 1}

                chest_pain_map = {
                    "ATA (Atypical Angina)": 0,
                    "NAP (Non-Anginal Pain)": 1,
                    "ASY (Asymptomatic)": 2,
                    "TA (Typical Angina)": 3
                }

                resting_ecg_map = {
                    "Normal": 0,
                    "ST (ST-T wave abnormality)": 1,
                    "LVH (Left Ventricular Hypertrophy)": 2
                }

                exercise_angina_map = {"No": 0, "Yes": 1}
                st_slope_map = {"Up": 0, "Flat": 1, "Down": 2}
                fasting_bs_map = {"No": 0, "Yes": 1}

                # -----------------------------------------------------------
                # Build the input DataFrame in the EXACT column order
                # used during training
                # -----------------------------------------------------------
                input_data = pd.DataFrame([{
                    "Age": age,
                    "Sex": sex_map[sex],
                    "ChestPainType": chest_pain_map[chest_pain_type],
                    "RestingBP": resting_bp,
                    "Cholesterol": cholesterol,
                    "FastingBS": fasting_bs_map[fasting_bs],
                    "RestingECG": resting_ecg_map[resting_ecg],
                    "MaxHR": max_hr,
                    "ExerciseAngina": exercise_angina_map[exercise_angina],
                    "Oldpeak": oldpeak,
                    "ST_Slope": st_slope_map[st_slope]
                }])

                # -----------------------------------------------------------
                # Run prediction
                # -----------------------------------------------------------
                prediction = model.predict(input_data)[0]

                confidence = None
                probabilities = None
                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(input_data)[0]
                    confidence = probabilities[prediction] * 100

                st.write("")
                st.markdown("### 🎯 Prediction Result")

                # --- Result card ---
                with st.container(border=True):
                    result_col, metric_col = st.columns([2, 1])

                    with result_col:
                        if prediction == 1:
                            st.error("💔 **Heart Disease Likely**")
                            st.write(
                                "The model detected patterns in this patient's "
                                "data that are associated with a higher risk "
                                "of heart disease."
                            )
                        else:
                            st.success("💚 **No Heart Disease Detected**")
                            st.write(
                                "The model did not detect patterns strongly "
                                "associated with heart disease for this patient."
                            )

                    with metric_col:
                        if confidence is not None:
                            st.metric(label="Confidence", value=f"{confidence:.1f}%")

                    if confidence is not None:
                        st.progress(int(confidence))

                    if probabilities is not None:
                        with st.expander("📈 See detailed probability breakdown"):
                            prob_col1, prob_col2 = st.columns(2)
                            with prob_col1:
                                st.metric(
                                    "No Heart Disease",
                                    f"{probabilities[0] * 100:.2f}%"
                                )
                            with prob_col2:
                                st.metric(
                                    "Heart Disease",
                                    f"{probabilities[1] * 100:.2f}%"
                                )

            except Exception as e:
                st.error(
                    "⚠️ Something went wrong while making the prediction. "
                    f"Details: {e}"
                )

with about_tab:
    st.markdown("#### 🧠 About the Model")
    st.write(
        "This app uses a **Random Forest Classifier** trained on the "
        "Heart Failure Prediction dataset."
    )

    st.markdown("##### Features used (in order):")
    feature_table = pd.DataFrame({
        "Feature": [
            "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol",
            "FastingBS", "RestingECG", "MaxHR", "ExerciseAngina",
            "Oldpeak", "ST_Slope"
        ],
        "Description": [
            "Patient's age in years",
            "Male / Female",
            "ATA / NAP / ASY / TA",
            "Resting blood pressure (mm Hg)",
            "Serum cholesterol (mm/dl)",
            "Fasting blood sugar > 120 mg/dl (Yes/No)",
            "Normal / ST / LVH",
            "Maximum heart rate achieved",
            "Exercise-induced angina (Yes/No)",
            "ST depression induced by exercise",
            "Up / Flat / Down"
        ]
    })
    st.dataframe(feature_table, use_container_width=True, hide_index=True)

    st.info(
        "⚠️ This app is for educational purposes only and is not a "
        "substitute for professional medical advice.",
        icon="⚠️"
    )