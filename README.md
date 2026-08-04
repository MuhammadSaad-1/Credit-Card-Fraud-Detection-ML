# Credit-Card-Fraud-Detection-ML
A professional, modular Machine Learning project for detecting fraudulent credit card transactions, complete with Python pipeline scripts, joblib model serialization, and an interactive Streamlit web application.

**Dataset**: Kaggle - Credit Card Transactions Fraud Detection Dataset by Kartik Shenoy  
**Dataset Link**: https://www.kaggle.com/datasets/kartik2112/fraud-detection

---

## 📁 Project Structure

```text
Credit-Card-Fraud-Detection-ML/
├── Code/
│   └── Main_code_file.ipynb        # Original Jupyter Notebook (Phases 1-3)
├── Dataset/
│   ├── fraudTrain.csv              # Training Dataset
│   └── fraudTest.csv               # Testing Dataset
├── PDF/                            # PDF Progress Reports
├── Word/                           # Word Progress Reports
├── models/                         # Serialized Model & Preprocessor Artifacts (.joblib)
│   ├── random_forest_model.joblib
│   ├── scaler.joblib
│   ├── label_encoders.joblib
│   └── category_risk_map.joblib
├── src/                            # Modular Python Source Scripts
│   ├── utils.py                    # Helper functions (Haversine, SafeLabelEncoder)
│   ├── preprocessing.py            # Data loading & duplicate cleaning
│   ├── feature_engineering.py      # Feature engineering & categorical encoding
│   ├── model_loader.py             # Serialization loading module
│   └── predict.py                  # End-to-end inference pipeline
├── app/                            # Application & Deployment Files
│   ├── train_and_save.py           # Model training & Joblib serialization script
│   └── app.py                      # Interactive Streamlit Web Portal
├── requirements.txt                # Project dependencies
├── LICENSE
└── README.md
```

---

## 🛠️ Tech Stack & Libraries

- **Language**: Python 3.10+
- **Data Manipulation**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn (StandardScaler, RandomForestClassifier, LabelEncoder)
- **Class Balancing**: Imbalanced-Learn (RandomUnderSampler, SMOTE-Tomek)
- **Model Serialization**: Joblib
- **Frontend / Application Framework**: Streamlit

---

## 🚀 Getting Started

### 1. Installation & Environment Setup
Clone the repository and install the required dependencies:

```bash
git clone https://github.com/<your-username>/Credit-Card-Fraud-Detection-ML.git
cd Credit-Card-Fraud-Detection-ML
pip install -r requirements.txt
```

### 2. Train and Serialize Model Artifacts
Run the standalone training script to execute data preprocessing, SMOTE balancing, Random Forest training, and save `.joblib` model artifacts to the `models/` directory:

```bash
python app/train_and_save.py
```

*Outputs created in `models/`:*
- `random_forest_model.joblib`: Trained Random Forest Classifier (100 estimators, max depth 15)
- `scaler.joblib`: Fitted StandardScaler
- `label_encoders.joblib`: Safe Label Encoder mappings
- `category_risk_map.joblib`: Fraud risk score mapping per category with global default fallback

### 3. Run the Streamlit Application
Launch the interactive web portal for real-time transaction fraud checking:

```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser to test transactions!

---

## 🔍 How the Pipeline Scripts Work

1. **`src/utils.py`**: Provides the Haversine distance algorithm and `SafeLabelEncoder` class which handles unseen category labels or non-US region codes gracefully without throwing errors.
2. **`src/preprocessing.py`**: Loads raw transaction CSV files, cleans duplicate records, and formats timestamp attributes.
3. **`src/feature_engineering.py`**: Engineers 13 predictive features (`age`, `trans_hour`, `trans_day_of_week`, `trans_month`, `is_night`, `is_weekend`, `log_amt`, `amt_per_age`, `category_risk_score`, label-encoded attributes). Includes global fallback score handling for unknown categories.
4. **`src/model_loader.py`**: Efficiently loads `.joblib` model artifacts into memory with caching support.
5. **`src/predict.py`**: Accepts raw JSON/dictionary inputs from user forms or APIs, applies the full feature transformation pipeline, and returns the classification decision (`Legitimate` vs `Fraudulent`) and confidence probability.
