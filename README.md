# 💳 Credit Card Fraud Detection using Machine Learning

A machine learning-based Credit Card Fraud Detection System that identifies fraudulent transactions using multiple classification algorithms. The project includes a modern Streamlit web application for real-time fraud prediction and an interactive dashboard for transaction analysis.

---

## 📌 Project Overview

Credit card fraud is a major challenge for financial institutions due to the increasing number of online transactions. This project applies supervised machine learning techniques to classify transactions as **Legitimate** or **Fraudulent** based on customer, transaction, and account-related features.

The project compares multiple machine learning algorithms and deploys the trained models through an interactive Streamlit application.

---

## 🚀 Features

- Data preprocessing and feature engineering
- Label encoding for categorical features
- Feature scaling using StandardScaler
- Comparison of five machine learning models
- Performance evaluation using multiple metrics
- Real-time fraud prediction
- Interactive Streamlit dashboard
- CSV upload for batch prediction
- Attractive visualizations using Plotly

---

## 📂 Dataset

The project uses a realistic credit card transaction dataset containing:

- **5,300 Transactions**
- **12 Input Features**
- **300 Fraudulent Transactions**
- **5,000 Legitimate Transactions**

### Features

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

**Target Variable**

- `is_fraud`
  - 0 → Legitimate
  - 1 → Fraud

---

## 🤖 Machine Learning Models

The following models are implemented and compared:

- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost
- K-Nearest Neighbors (KNN)

The best-performing model is saved and used for real-time predictions.

---

## 📊 Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix

---

## 🛠️ Technologies Used

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Plotly
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

## 📁 Project Structure

```
Credit-Card-Fraud-Detection/
│
├── app.py
├── train_models.py
├── credit_card_fraud_realistic.csv
├── requirements.txt
├── README.md
├── jupyter.ipynb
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
└── logs/
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Credit-Card-Fraud-Detection.git
```

Move into the project directory

```bash
cd Credit-Card-Fraud-Detection
```

Install the required packages

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Train the Models

```bash
python train_models.py
```

### Launch the Streamlit Application

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

---

## 🔄 Workflow

```
Dataset
      │
      ▼
Data Preprocessing
      │
      ▼
Feature Engineering
      │
      ▼
Train/Test Split
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
Save Best Models
      │
      ▼
Streamlit Web Application
      │
      ▼
Fraud Prediction
```

--- 
## 📸 Application Screenshots


### Dashboard

![Dashboard](images/dashboard.png)

### Model Selection

![Model Selection](images/model_selection.png)

### Prediction Page

![Prediction](images/prediction.png)

---

## 📈 Future Improvements

- Deep Learning Models (LSTM / ANN)
- Real-time API Integration
- Cloud Deployment
- Explainable AI (SHAP)
- Live Banking Transaction Support

---

## 👨‍💻 Author

**Abhishek**

Master of Computer Applications (MCA)

Machine Learning | Data Analytics | Data Science | Python | Streamlit

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub.