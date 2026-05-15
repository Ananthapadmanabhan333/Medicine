# Medicine IQ: Personalized Drug Response Predictor

Medicine IQ is a machine learning-powered platform designed to predict drug effectiveness based on genetic profiles, mutation types, and patient demographics. By leveraging advanced gradient boosting algorithms, it provides data-driven insights into personalized treatment strategies.

## 🚀 Key Features

- **Genetic Profiling**: Analyzes gene-specific mutations to predict therapeutic outcomes.
- **Precision Analytics**: Uses XGBoost for high-accuracy classification of drug responses.
- **Automated Preprocessing**: Integrated pipeline for handling categorical genetic data and numerical patient metrics.
- **Comprehensive Evaluation**: Generates detailed classification reports and confusion matrices for model validation.

## 🛠️ Technology Stack

- **Language**: Python 3.x
- **Machine Learning**: XGBoost, Scikit-learn
- **Data Manipulation**: Pandas, NumPy
- **Preprocessing**: StandardScaler, OneHotEncoder

## 📂 Project Structure

- `personalized_medicine.py`: Main execution script for model training and evaluation.
- `drug_response.csv`: Dataset containing patient genetic data and drug outcomes.
- `.gitignore`: Configured to exclude environments and cache.

## 🚦 Getting Started

### Prerequisites
- Python 3.8+
- pip

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/Ananthapadmanabhan333/Medicine.git
   cd Medicine
   ```
2. Set up a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install pandas scikit-learn xgboost
   ```

### Usage
Run the main script to train the model and see results:
```bash
python personalized_medicine.py
```

## 📊 Model Performance
The system evaluates performance using:
- **Accuracy Score**
- **Precision, Recall, and F1-Score**
- **Confusion Matrix**

---
Built by Ananthapadmanabhan for the future of Personalized Medicine.
