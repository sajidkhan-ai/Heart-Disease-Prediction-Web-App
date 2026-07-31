
## 🎥 Project Demo
https://github.com/user-attachments/assets/d20c91e0-c417-478a-81e5-507fcad4ef54

# ❤️ Heart Disease Prediction Web App

A machine learning-powered **Heart Disease Prediction** web application built with **Streamlit**. The app allows users to enter medical information through an interactive interface and instantly predicts whether a patient is likely to have heart disease.

---

## 🚀 Live Demo

> https://heart-disease-prediction-web-app-wmzm5j9kfljopqrkchbopv.streamlit.app/

---

## 📌 Project Overview

This project demonstrates the deployment of a machine learning model using **Streamlit**. The model predicts the likelihood of heart disease based on clinical and physiological attributes.

The application provides a simple and user-friendly interface, making it easy for users to interact with the model without requiring any technical knowledge.

---

## 🎯 Features

- Clean and responsive Streamlit interface
- Interactive medical input form
- Real-time heart disease prediction
- Prediction probability (if supported by the model)
- Input validation for better user experience
- Fast and lightweight application

---

## 📊 Input Features

The prediction is based on the following medical attributes:

| Feature | Description |
|---------|-------------|
| Age | Age of the patient |
| Sex | Gender of the patient |
| ChestPainType | Type of chest pain |
| RestingBP | Resting blood pressure (mm Hg) |
| Cholesterol | Serum cholesterol (mg/dL) |
| FastingBS | Fasting blood sugar (>120 mg/dL = 1, else 0) |
| RestingECG | Resting electrocardiographic results |
| MaxHR | Maximum heart rate achieved |
| ExerciseAngina | Exercise-induced angina |
| Oldpeak | ST depression induced by exercise |
| ST_Slope | Slope of the ST segment |

---

## 🤖 Machine Learning Model

The prediction model was trained using Scikit-learn after performing:

- Data preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering
- Feature encoding
- Model training
- Model evaluation

The final model was selected based on its performance for medical diagnosis, with particular emphasis on **Recall**, as minimizing false negatives is critical in healthcare applications.

---

## 📈 Model Performance

| Metric | Score |
|---------|-------|
| Accuracy | ~92–93% |
| Recall | ~92% |
| False Negatives | Very Low |

High recall ensures that the model correctly identifies the majority of patients with heart disease.

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Joblib

---

## 📂 Project Structure

```
Heart-Disease-Prediction-App/
│
├── notebook/
│   └── Heart_Disease_Prediction.ipynb
├── app.py
├── model.pkl
└── requirements.txt
```

---

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/your-username/Heart-Disease-Prediction-App.git
```

Navigate to the project directory:

```bash
cd Heart-Disease-Prediction-App
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

---

## 🌐 Deployment

This application is designed to be deployed easily on **Streamlit Community Cloud**.

---

## 📸 Application Preview

> Add screenshots of your Streamlit application here after deployment.

---

## 📄 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Sajid Khan**

GitHub: https://github.com/sajidkhan-ai
