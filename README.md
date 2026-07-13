# 💳 Credit Card Fraud Detection Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-Latest-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow)

A complete **Machine Learning-based Credit Card Fraud Detection System** that detects fraudulent credit card transactions using multiple supervised learning algorithms. The project includes an interactive **Streamlit web application** for real-time prediction, model comparison, and fraud analytics.

---

# 📖 Table of Contents

- Overview
- Features
- Dataset
- Machine Learning Models
- Technologies Used
- Project Structure
- Installation
- Running the Project
- Workflow
- Model Evaluation
- Future Improvements
- Author

---

# 📌 Overview

Credit card fraud has become one of the biggest challenges in the digital payment ecosystem. Financial institutions process millions of transactions every day, making manual fraud detection impossible.

This project applies **Machine Learning** techniques to automatically classify transactions as **Legitimate** or **Fraudulent** based on transaction behaviour, customer information, and account-related features.

The project also provides an interactive **Streamlit dashboard** that allows users to enter transaction details and receive real-time fraud predictions.

---

# ✨ Features

✔ Data preprocessing

✔ Label Encoding

✔ Feature Scaling

✔ Five Machine Learning Models

✔ Model Performance Comparison

✔ Confusion Matrix

✔ ROC Curve Analysis

✔ Real-Time Fraud Prediction

✔ Streamlit Dashboard

✔ CSV Upload Support

✔ Interactive Data Visualizations

---

# 📊 Dataset

The project uses a realistic credit card transaction dataset.

| Property | Value |
|----------|------:|
| Total Records | 5,300 |
| Legitimate Transactions | 5,000 |
| Fraudulent Transactions | 300 |
| Input Features | 12 |
| Target Variable | is_fraud |

### Input Features

- Amount
- Transaction Hour
- Merchant Category
- Card Type
- Transaction Channel
- Location
- Distance From Home
- Previous Transactions (24 Hours)
- Card Age (Months)
- Customer Age
- Credit Score
- Account Status

### Target

```
0 → Legitimate

1 → Fraudulent
```

---

# 🤖 Machine Learning Models

The following supervised learning algorithms are implemented and evaluated.

| Model | Purpose |
|--------|----------|
| Logistic Regression | Baseline Linear Model |
| Random Forest | Ensemble Learning |
| Gradient Boosting | Boosting Algorithm |
| XGBoost | Optimized Gradient Boosting |
| K-Nearest Neighbors | Distance-Based Classification |

The best-performing model is automatically saved and used for prediction in the Streamlit application.

---

# 📈 Evaluation Metrics

Each model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

These metrics help compare the performance of different classifiers on imbalanced fraud data.

---

# 🛠 Technologies Used

## Programming Language

- Python

## Libraries

- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Streamlit
- Plotly
- Matplotlib
- Seaborn
- Joblib

---

# 📁 Project Structure

```
Credit-Card-Fraud-Detection/
│
├── app.py
├── train_models.py
├── jupyter.ipynb
├── credit_card_fraud_realistic.csv
├── requirements.txt
├── README.md
│
├── models/
│   ├── Logistic_Regression.pkl
│   ├── Random_Forest.pkl
│   ├── Gradient_Boosting.pkl
│   ├── XGBoost.pkl
│   ├── KNN.pkl
│   ├── scaler.pkl
│   ├── encoders.pkl
│   ├── feature_names.pkl
│   └── results.json
│
├── logs/
│
└── images/
```

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/abhi-sharma-prog/Credit-card-Fraud-detection-.git
```

Move into the project folder

```bash
cd Credit-Card-Fraud-Detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# ▶ Running the Project

## Train Models

```bash
python train_models.py
```

## Launch Streamlit

```bash
streamlit run app.py
```

Open the local URL shown in the terminal.

---

# 🔄 Project Workflow

```
Dataset
    │
    ▼
Data Cleaning
    │
    ▼
Feature Engineering
    │
    ▼
Label Encoding
    │
    ▼
Feature Scaling
    │
    ▼
Train/Test Split
    │
    ▼
Train ML Models
    │
    ▼
Performance Evaluation
    │
    ▼
Save Trained Models
    │
    ▼
Streamlit Dashboard
    │
    ▼
Fraud Prediction
```

---

# 📸 Application Screenshots

### Dashboard

> Add image here

```
images/Dashboard.png
```

---

### Model Selection

> Add image here

```
images/model_selection.png
```

---

### Prediction Page

> Add image here

```
images/prediction.png
```

---

# 📌 Results

The project compares five machine learning algorithms and selects the best-performing model for deployment.

Typical evaluation metrics include:

- High Accuracy
- High Precision
- High Recall
- Excellent F1 Score
- Strong ROC-AUC Performance

The trained model is deployed through an interactive Streamlit web application for real-time fraud detection.

---

# 🚀 Future Improvements

- Deep Learning Models (ANN, LSTM)
- Real-Time Banking API Integration
- Explainable AI (SHAP/LIME)
- Cloud Deployment
- Docker Support
- CI/CD Pipeline
- REST API using FastAPI

---

# 🤝 Contributing

Contributions are welcome.

If you find a bug or have an idea for improvement, feel free to fork the repository and submit a pull request.

---

# 📜 License

This project is intended for educational and research purposes.

---

# 👨‍💻 Author

**Abhishek**

Master of Computer Applications (MCA)

Machine Learning • Data Analytics • Python • Streamlit • Data Science

---

## ⭐ If you found this project useful, consider giving it a Star on GitHub!