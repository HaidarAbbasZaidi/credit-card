
# 🛡️ CreditGuard – Credit Card Fraud Detection System

CreditGuard is a Machine Learning-based credit card fraud detection system that identifies potentially fraudulent transactions using a trained Random Forest classifier.

The project combines data preprocessing, model comparison, fraud probability estimation, and an interactive Streamlit dashboard.

## 🚀 Features

- Credit card transaction analysis
- Data preprocessing and duplicate removal
- Handling imbalanced datasets
- Comparison of Logistic Regression, Random Forest and XGBoost
- Fraud probability prediction
- Low, Medium and High risk classification
- CSV dataset upload
- Downloadable fraud analysis reports
- Interactive Streamlit dashboard

## 🧠 Machine Learning Workflow

1. Dataset collection
2. Exploratory Data Analysis
3. Missing value and duplicate handling
4. Stratified train, validation and test split
5. Model training and comparison
6. Threshold optimization
7. Model evaluation
8. Model serialization using Joblib
9. Streamlit application development

## 📊 Model Performance

Selected Model: Random Forest

| Metric | Score |
|---|---:|
| Precision | 0.85 |
| Recall | 0.77 |
| F1-Score | 0.81 |
| PR-AUC | 0.7892 |
| ROC-AUC | 0.9409 |

Classification threshold: 0.15

These results were obtained on the held-out test dataset.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Joblib
- Streamlit

## 📁 Project Structure

```text
credit-card-fraud-detection/
│
├── app.py
├── test_model.py
├── credit_fraud_model.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/HaidarAbbasZaidi/credit-card.git
```

### 2. Open project directory

```bash
cd credit-card
```

### 3. Create virtual environment

```bash
python -m venv venv
```

### 4. Activate virtual environment

Windows Git Bash:

```bash
source venv/Scripts/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The dashboard will open at:

http://localhost:8501

## 📂 Dataset

The project uses the Credit Card Fraud Detection dataset from Kaggle.

Dataset Link:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The original dataset is not included in this repository.

For prediction, upload a CSV containing the required transaction features:
`Time`, `V1`–`V28`, and `Amount`.

## ⚠️ Disclaimer

CreditGuard provides machine learning-based fraud probability estimates. It is an educational project and should not be used as the sole basis for real financial decisions.

## 👨‍💻 Author

Haidar Abbas Zaidi

GitHub: https://github.com/HaidarAbbasZaidi
