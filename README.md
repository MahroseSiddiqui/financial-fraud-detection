
# 💳 Financial Fraud Detection

An educational machine learning project that uses Python to identify potentially fraudulent credit card transactions through data analysis, machine learning and an interactive Streamlit dashboard.

This project demonstrates an end-to-end machine learning workflow, including data preprocessing, exploratory data analysis, model training, evaluation and prediction.

**Project Type:** Machine Learning | Data Analytics | Financial Technology

---

## 📌 Project Overview

Credit card fraud is a major challenge in the financial services industry. Detecting fraudulent transactions is difficult because fraudulent transactions represent a very small proportion of all transactions.

The aim of this project is to develop a machine learning model that can identify potentially fraudulent transactions while balancing fraud detection and false alarms.

The project uses an anonymised historical credit card transaction dataset and compares machine learning approaches before selecting a model based on validation performance.

---

## 🎯 Project Objectives

- Explore and understand an imbalanced financial transaction dataset.
- Perform exploratory data analysis (EDA).
- Prepare data for machine learning.
- Train and compare classification models.
- Evaluate model performance using appropriate metrics.
- Develop an interactive Streamlit dashboard.
- Support individual and batch transaction predictions.

---

## 📂 Dataset

**Dataset:** Credit Card Fraud Detection

**Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains:

- 284,807 transactions.
- 492 fraudulent transactions.
- 30 input features.
- One target variable (`Class`).

### Dataset Features

| Feature | Description |
|---|---|
| Time | Seconds elapsed between a transaction and the first transaction in the dataset |
| V1–V28 | Anonymised numerical features |
| Amount | Transaction amount |
| Class | Target variable: 0 = Legitimate, 1 = Fraud |

The dataset is highly imbalanced, making precision, recall and Precision-Recall AUC particularly important evaluation metrics.

**Note:** The original dataset is not included in this GitHub repository. Download it from Kaggle and place `creditcard.csv` inside `data/raw/`.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Git and GitHub

---

## 🤖 Machine Learning Approach

The project follows an end-to-end machine learning workflow.

### 1. Data Loading
- Loaded the historical credit card transaction dataset.
- Examined dataset dimensions, data types and missing values.

### 2. Exploratory Data Analysis
- Analysed transaction distributions.
- Investigated class imbalance.
- Explored transaction amounts and numerical features.
- Generated visualisations to understand the dataset.

### 3. Data Preprocessing
- Prepared input features and target labels.
- Used stratified training, validation and test splits.
- Applied preprocessing through a machine learning pipeline.
- Addressed class imbalance using class weights.

### 4. Model Training
The following classification algorithms were used:

- Logistic Regression
- Random Forest Classifier

The models were compared using validation Average Precision (PR-AUC).

### 5. Model Evaluation
- Selected the model using validation performance.
- Chose a decision threshold using the validation F2-score.
- Evaluated the selected model on a held-out test dataset.

### 6. Prediction
- Saved the trained pipeline using Joblib.
- Implemented individual transaction prediction.
- Implemented batch CSV transaction prediction.

---

## 📊 Model Evaluation

The selected Random Forest model was evaluated on a held-out test dataset containing 56,962 transactions, including 98 fraudulent transactions.

### Test Performance

| Metric | Result |
|---|---:|
| Selected Model | Random Forest |
| Average Precision (PR-AUC) | 0.8600 |
| ROC-AUC | 0.9511 |
| Fraud Precision | 0.6905 |
| Fraud Recall | 0.8878 |
| Fraud F1-score | 0.7768 |
| Overall Accuracy | 0.9991 |
| Decision Threshold | 0.0839 |

### Confusion Matrix

| Actual Class | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Legitimate | 56,825 | 39 |
| Fraud | 11 | 87 |

### Results Interpretation

- The model correctly identified 87 out of 98 fraudulent transactions.
- It correctly classified 56,825 legitimate transactions.
- It incorrectly flagged 39 legitimate transactions as fraudulent.
- It failed to identify 11 fraudulent transactions.

The model achieved approximately 88.78% fraud recall, meaning it detected most fraudulent transactions in the held-out test dataset.

**Important:** Overall accuracy can be misleading when working with highly imbalanced datasets. Precision, recall, F1-score and PR-AUC provide additional insight into fraud detection performance.

These results are from an educational experiment and do not represent production banking performance.

---

## 🖥️ Streamlit Dashboard

An interactive Streamlit application was developed to demonstrate the trained machine learning model.

### Dashboard Overview

![Dashboard Overview](dashboard_overview.png)

### Batch Prediction Results

![Batch Predictions](batch_predictions.png)

### Dashboard Features

- Interactive dashboard interface.
- Individual transaction prediction.
- Batch CSV file upload.
- Fraud probability estimation.
- Predicted transaction classification.
- Prediction summary.
- Downloadable prediction results.

---

## 📁 Project Structure

```text
financial-fraud-detection/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── sample_transaction.py
├── sample_transactions.csv
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── data/
│   └── raw/
│       └── README.md
│
├── models/
│
└── reports/
    ├── figures/
    └── metrics/
```

**Note:** Dataset files and trained model artefacts are excluded from the public repository.

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/MahroseSiddiqui/financial-fraud-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd financial-fraud-detection
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the Dataset

Download the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place the downloaded `creditcard.csv` file inside:

```text
data/raw/creditcard.csv
```

### 7. Run Exploratory Data Analysis

```bash
python -m src.eda
```

### 8. Train the Machine Learning Model

```bash
python -m src.train
```

### 9. Evaluate the Model

```bash
python -m src.evaluate
```

### 10. Launch the Streamlit Dashboard

```bash
python -m streamlit run app.py
```

The dashboard will open in your web browser.

---

## ⚠️ Limitations

- The project uses a historical anonymised dataset.
- The dataset may not represent current real-world fraud patterns.
- The model has not been tested in a live banking environment.
- Predictions are dependent on the quality and distribution of input data.
- False positives and false negatives remain possible.

This project is intended for educational and portfolio demonstration purposes only. It is not a production banking control, does not authorise payments and must not be used to make real financial decisions.

---

## 🚀 Future Improvements

- Experiment with additional machine learning algorithms.
- Explore hyperparameter optimisation.
- Improve model interpretability using SHAP.
- Add more interactive dashboard visualisations.
- Explore model monitoring and data drift.
- Investigate deployment options for a demonstration environment.

---

## 👩‍💻 Author

**Mahrose Siddiqui**

MSc Big Data Technologies | University of East London

Interested in Data Analytics, Machine Learning, Cloud Technologies and Artificial Intelligence.

- **GitHub:** [MahroseSiddiqui](https://github.com/MahroseSiddiqui)
- **Project Repository:** [Financial Fraud Detection](https://github.com/MahroseSiddiqui/financial-fraud-detection)

---

⭐ If you find this project interesting, feel free to explore the repository.
