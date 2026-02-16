import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Page Config
st.set_page_config(page_title="ML Assignment 2 - Breast Cancer Classification", layout="wide")

# Custom CSS for styling
st.markdown("""
<style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        color: white;
        background-color: #4CAF50;
        border-radius: 8px;
    }
    h1 {
        color: #2c3e50;
        text-align: center;
    }
    h2 {
        color: #34495e;
    }
</style>
""", unsafe_allow_html=True)

# Title and Details
st.title("🔬 Breast Cancer Classification App")
st.markdown("### Machine Learning Assignment 2")
# st.sidebar.header("Assignment Details")
# st.sidebar.info("Name: [Your Name]\nID: [Your ID]") 

# Load Models & Scaler
@st.cache_resource
def load_artifacts():
    models = {}
    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Decision Tree": "decision_tree.pkl",
        "k-Nearest Neighbors": "k_nearest_neighbors.pkl",
        "Naive Bayes": "naive_bayes.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl"
    }
    
    for name, file in model_files.items():
        path = os.path.join("model", file)
        if os.path.exists(path):
            models[name] = joblib.load(path)
        else:
            st.warning(f"Model file {file} not found.")
            
    scaler_path = os.path.join("model", "scaler.pkl")
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    
    # Load Pre-computed Metrics
    try:
        metrics_df = pd.read_csv("model_metrics.csv")
    except:
        metrics_df = pd.DataFrame()
        
    return models, scaler, metrics_df

models, scaler, metrics_df = load_artifacts()

# Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.header("⚙️ Settings")
    
    # Model Selection
    model_name = st.selectbox("Select Classification Model", list(models.keys()))
    
    if not models:
        st.error("No models loaded. Please run training script.")
        st.stop()
        
    selected_model = models[model_name]
    
    # Display Metrics for Selected Model
    st.markdown("### Model Performance (Test Set)")
    if not metrics_df.empty:
        model_metrics = metrics_df[metrics_df["ML Model Name"] == model_name].iloc[0]
        st.write(f"**Accuracy:** {model_metrics['Accuracy']:.4f}")
        st.write(f"**AUC Score:** {model_metrics['AUC']:.4f}")
        st.write(f"**F1 Score:** {model_metrics['F1']:.4f}")
        st.write(f"**MCC:** {model_metrics['MCC']:.4f}")
    else:
        st.write("Metrics not available.")

with col2:
    st.header("📊 Inference & Analysis")
    
    uploaded_file = st.file_uploader("Upload CSV file for Prediction", type=["csv"])
    
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            st.write("Uploaded Data Preview:", input_df.head())
            
            # Identify target column if present (assuming 'target' or similar from training data)
            target_col = None
            if 'target' in input_df.columns:
                target_col = 'target'
                X_input = input_df.drop(columns=[target_col])
                y_true = input_df[target_col]
            else:
                X_input = input_df
                y_true = None
                
            # Preprocess
            if scaler:
                # Ensure columns match scaler's expected input roughly
                # Ideally check feature names, but X_train columns aren't saved in scaler.
                # Assuming input has same feature order/count.
                try:
                    X_scaled = scaler.transform(X_input)
                except Exception as e:
                    st.error(f"Scaling failed: {e}. Ensure features match training data (30 features).")
                    st.stop()
            else:
                X_scaled = X_input
                
            # Predict
            predictions = selected_model.predict(X_scaled)
            pred_df = pd.DataFrame(predictions, columns=["Predicted Class"])
            pred_df["Predicted Label"] = pred_df["Predicted Class"].map({0: "Malignant", 1: "Benign"}) # Check dataset mapping. usually 0=Malignant, 1=Benign for breast_cancer
            
            st.subheader("Results")
            result_df = pd.concat([X_input.reset_index(drop=True), pred_df], axis=1)
            st.dataframe(result_df)
            
            # Download Results
            csv = result_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download Predictions", csv, "predictions.csv", "text/csv")
            
            # Confusion Matrix if Ground Truth Exists
            if y_true is not None:
                st.subheader("Evaluation on Uploaded Data")
                acc = accuracy_score(y_true, predictions)
                st.metric("Accuracy", f"{acc:.4f}")
                
                cm = confusion_matrix(y_true, predictions)
                fig, ax = plt.subplots()
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=["Malignant", "Benign"], yticklabels=["Malignant", "Benign"])
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)
                
                st.text("Classification Report:")
                st.text(classification_report(y_true, predictions, target_names=["Malignant", "Benign"]))
                
        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        st.info("Upload a CSV file to generate predictions. The file should contain 30 features matching the Breast Cancer dataset.")
        
        # Comparison Table
        st.markdown("---")
        st.header("📈 Model Comparison")
        if not metrics_df.empty:
            st.dataframe(metrics_df.style.highlight_max(axis=0, color='lightgreen'))

