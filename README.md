# Machine Learning Assignment 2: Classification Analysis & Streamlit Deployment

## 1. Problem Statement
The objective of this assignment is to implement multiple machine learning classification models to predict the diagnosis of breast cancer (Malignant or Benign) based on cell nucleus features. The project involves training 6 different classifiers, evaluating their performance, and deploying a user-friendly web application using Streamlit to demonstrate the models and provide real-time inference on new data.

## 2. Dataset Description
- **Dataset Name**: Breast Cancer Wisconsin (Diagnostic) Dataset
- **Source**: UCI Machine Learning Repository (accessed via `sklearn.datasets`)
- **Instances**: 569
- **Features**: 30 numeric, predictive attributes (e.g., radius, texture, perimeter, area, smoothness, etc.)
- **Target**: Diagnosis (Malignant or Benign)

## 3. Models Used & Performance Comparison
The following classification models were trained and evaluated on the test set (20% split). The features were scaled using `StandardScaler` before training.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | **0.9737** | **0.9974** | **0.9722** | **0.9859** | **0.9790** | **0.9439** |
| Decision Tree | 0.9474 | 0.9440 | 0.9577 | 0.9577 | 0.9577 | 0.8880 |
| k-Nearest Neighbors | 0.9474 | 0.9820 | 0.9577 | 0.9577 | 0.9577 | 0.8880 |
| Naive Bayes | 0.9649 | 0.9974 | 0.9589 | 0.9859 | 0.9722 | 0.9253 |
| Random Forest (Ensemble) | 0.9649 | 0.9953 | 0.9589 | 0.9859 | 0.9722 | 0.9253 |
| XGBoost (Ensemble) | 0.9561 | 0.9908 | 0.9583 | 0.9718 | 0.9650 | 0.9064 |

**Observations:**
- **Logistic Regression** achieved the highest overall performance with an Accuracy of 97.37% and an AUC of 0.9974.
- **Naive Bayes** and **Random Forest** also performed exceptionally well, showing robustness.
- **Decision Tree** had slightly lower performance, likely due to overfitting potential, though still achieved ~94.7% accuracy.

## 4. Project Structure
```
project-folder/
|-- app.py                  # Streamlit application
|-- requirements.txt        # Dependencies
|-- README.md               # This file
|-- model/                  # Saved model files
|   |-- logistic_regression.pkl
|   |-- decision_tree.pkl
|   |-- ...
|   |-- scaler.pkl
|-- src/
    |-- train.py            # Training script
|-- breast_cancer_dataset.csv # Reference dataset
|-- model_metrics.csv       # Computed metrics
```

## 5. How to Run

### Prerequisites
- Python 3.8+
- Recommended to use a virtual environment.

### Installation
1.  Clone the repository or download the files.
2.  Create and activate a virtual environment (optional but recommended):
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```
3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
    *Note: If on macOS with Apple Silicon and you encounter issues with XGBoost, ensure `libomp` is installed (`brew install libomp`).*

### Training Models (Optional)
Models are already pre-trained in the `model/` directory. To retrain:
```bash
python src/train.py
```

### Running the App
To launch the Streamlit application:
```bash
streamlit run app.py
```
The app will open in your default browser at `http://localhost:8501`.

### Using the App
1.  **Select Model**: Choose a model from the dropdown menu to see its performance metrics.
2.  **Upload Data**: Upload a CSV file (e.g., `breast_cancer_dataset.csv`) to generate predictions.
3.  **View Results**: The app displays the predictions, downloadable results, and (if input contains target labels) a confusion matrix.
