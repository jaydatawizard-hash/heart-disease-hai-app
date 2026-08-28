
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

APP_DIR = Path("/content/drive/MyDrive/Colab Notebooks/HeartDisease_Streamlit_App")
MODEL_PATH = APP_DIR / "heart_disease_mitigated_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

st.title("Heart Disease Prediction")
st.caption("Educational machine-learning prototype")

st.warning(
    "Important: This tool is for educational demonstration only. It is not a medical "
    "diagnosis tool, does not recommend treatment, and must not be used for emergency "
    "decisions. Consult a qualified healthcare professional."
)

st.subheader("Enter patient information")
st.write("Provide the recorded clinical and demographic attributes below.")

with st.form("prediction_form"):
    age = st.number_input("Age (years)", min_value=18, max_value=100, value=54)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain_type = st.selectbox("Chest pain type", ["ASY", "ATA", "NAP", "TA"])

    resting_bp = st.number_input(
        "Resting blood pressure (mm Hg)",
        min_value=50,
        max_value=250,
        value=140
    )

    cholesterol = st.number_input(
        "Cholesterol (mg/dL)",
        min_value=0,
        max_value=700,
        value=239
    )

    fasting_bs = st.selectbox(
        "Fasting blood sugar above 120 mg/dL?",
        options=[0, 1],
        format_func=lambda value: "No (0)" if value == 0 else "Yes (1)"
    )

    resting_ecg = st.selectbox("Resting ECG result", ["Normal", "ST", "LVH"])

    max_hr = st.number_input(
        "Maximum heart rate",
        min_value=50,
        max_value=250,
        value=160
    )

    exercise_angina = st.selectbox(
        "Exercise-induced angina",
        ["N", "Y"],
        format_func=lambda value: "No (N)" if value == "N" else "Yes (Y)"
    )

    oldpeak = st.number_input(
        "Oldpeak",
        min_value=-5.0,
        max_value=10.0,
        value=1.2,
        step=0.1
    )

    st_slope = st.selectbox("ST slope", ["Up", "Flat", "Down"])

    submitted = st.form_submit_button("Generate educational prediction")

if submitted:
    user_input = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "ChestPainType": chest_pain_type,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "RestingECG": resting_ecg,
        "MaxHR": max_hr,
        "ExerciseAngina": exercise_angina,
        "Oldpeak": oldpeak,
        "ST_Slope": st_slope
    }])

    prediction = model.predict(user_input)[0]
    probability = model.predict_proba(user_input)[0][1]

    st.subheader("Educational prediction result")

    if prediction == 1:
        st.error("Model output: HeartDisease = 1")
    else:
        st.success("Model output: HeartDisease = 0")

    st.metric(
        "Estimated probability of HeartDisease = 1",
        f"{probability:.1%}"
    )

    st.info(
        "This result is an educational model output, not a diagnosis. "
        "A qualified healthcare professional must make medical decisions."
    )

st.divider()
st.subheader("Performance and fairness transparency")

st.write(
    "The baseline model achieved accuracy 0.886, precision 0.872, recall 0.931, "
    "and F1-score 0.900 on the test set."
)

st.warning(
    "Female patients are underrepresented in the dataset. Fairness measurements for "
    "smaller groups may be less stable. This model must not be used for diagnosis or treatment decisions."
)

st.subheader("HAX design considerations")

st.write(
    "The interface sets appropriate expectations through its educational warning, "
    "shows an estimated probability alongside the model output, and uses constrained "
    "input options to make corrections easier."
)
