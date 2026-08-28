\# Heart Disease Prediction: Human-AI Interface



\## Purpose

This is an educational Human-AI application that estimates the model's predicted probability of the HeartDisease dataset label using 11 recorded patient attributes.



\## Intended users

Healthcare-AI learners, researchers, and clinical-support trainees exploring responsible machine-learning predictions.



\## Important limitation

This prototype is for educational demonstration only. It is not a medical diagnosis tool, does not recommend treatment, and must not be used for emergency or clinical decisions.



\## Features

\- Streamlit form for 11 patient input variables

\- Predicted class and estimated probability

\- Safety warning and responsible-use guidance

\- Overall model performance indicators

\- Sex-based fairness indicators before and after sample-reweighting mitigation

\- HAX-informed interface design



\## Run locally

```bash

pip install -r requirements.txt

streamlit run app.py

```



\## Files

\- `app.py`: Streamlit frontend and prediction logic

\- `heart\_disease\_mitigated\_model.pkl`: Saved trained model pipeline

\- `requirements.txt`: Python package requirements



\## Links

\- Live application: Add after deployment

\- Colab notebook: Add your Colab link

