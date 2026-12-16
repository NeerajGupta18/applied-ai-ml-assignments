<h1 align="center">🚘 Applied AI & ML Assignments — Automotive Track</h1>
<p align="center"><em>Ten end-to-end ML, deep learning and computer vision projects with an automotive and ADAS theme, from mileage regression to an MLOps pipeline.</em></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-Colab%20notebooks-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-CNN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-LSTM-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-HOG%20%2B%20SVM-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/SHAP-explainable%20AI-7C3AED?style=for-the-badge" />
  <img src="https://img.shields.io/badge/MLflow-MLOps-0194E2?style=for-the-badge&logo=mlflow&logoColor=white" />
  <img src="https://img.shields.io/badge/ASSIGNMENTS-10%2F10-2ea44f?style=for-the-badge" />
  <img src="https://img.shields.io/badge/STATUS-COMPLETE-2ea44f?style=for-the-badge" />
</p>

---

## 📌 Overview

Ten **end-to-end ML / DL / CV projects** completed as part of the Tata Technologies Applied AI & ML curriculum, each
with an **automotive or ADAS theme**: regression, genetic algorithms, data cleaning, ensembles, predictive
maintenance, CNNs, OpenCV detection, LSTM sentiment analysis, explainable AI and an MLOps pipeline.

Every assignment is a **self-contained notebook** that runs top to bottom in Google Colab. No manual dataset upload is
needed: data is either generated in code or downloaded automatically from a public source inside the notebook.

---

## ✅ What's built

| # | Assignment | Key methods & models | Primary tools | Notebook |
|---|------------|----------------------|---------------|----------|
| 1 | ⛽ **Car Mileage Estimation** | Linear regression, EDA, feature scaling | scikit-learn, Seaborn | [📓 Open](<Assignment 1/ML_Model_for_Car_Mileage_Estimation.ipynb>) |
| 2 | 🏎️ **Simulated Driving Agent Behaviour** | 2D track simulation, ray-cast sensors, genetic algorithm *(selection, crossover, mutation)* | NumPy, Matplotlib | [📓 Open](<Assignment 2/Simulated_Driving_Agent_Behavior.ipynb>) |
| 3 | 🧹 **Data Cleaning & Preprocessing** | Median / KNN imputation, IQR / Z-score outliers, scaler comparison pipeline | Pandas, scikit-learn | [📓 Open](<Assignment 3/Data_Cleaning_and_Preprocessing.ipynb>) |
| 4 | 💰 **Vehicle Price Prediction** | Multi-factor depreciation analytics, Random Forest, Gradient Boosting | scikit-learn, Pandas | [📓 Open](<Assignment 4/Vehicle_Price_Prediction.ipynb>) |
| 5 | 🔧 **Predictive Maintenance from Sensor Logs** | Sensor telemetry classification, class-balanced RF / GB, ROC-AUC | scikit-learn, Seaborn | [📓 Open](<Assignment 5/Predictive_Maintenance_from_Sensor_Logs.ipynb>) |
| 6 | 🛑 **Traffic Sign Classification (CNN)** | Deep CNN *(Conv2D, BatchNorm, MaxPool, Dropout)*, 43 GTSRB classes | PyTorch, TorchVision | [📓 Open](<Assignment 6/Traffic_Sign_Classification_using_CNN.ipynb>) |
| 7 | 🚶 **Pedestrian Detection (OpenCV)** | HOG + Dalal-Triggs linear SVM, multi-scale NMS | OpenCV, NumPy | [📓 Open](<Assignment 7/Pedestrian_Detection_using_OpenCV.ipynb>) |
| 8 | 💬 **Sentiment Analysis (LSTM)** | Bidirectional LSTM, word embeddings, vehicle feedback sentiment | TensorFlow / Keras | [📓 Open](<Assignment 8/Sentiment_Analysis_using_LSTM.ipynb>) |
| 9 | 📊 **Feature Importance Visualisation** | Explainable AI: impurity-based, permutation, SHAP, PDP | scikit-learn, SHAP | [📓 Open](<Assignment 9/Feature_Importance_Visualization.ipynb>) |
| 10 | ⚙️ **MLOps Workflow Simulation** | MLflow tracking, model-registry quality gates, Dockerfile and CI/CD | MLflow, Docker | [📓 Open](<Assignment 10/MLOps_Workflow_Simulation.ipynb>) |

---

## 1. Quick start

**In Colab (recommended):** open any notebook above in [Google Colab](https://colab.research.google.com/) and run all
cells top to bottom.

**Locally:**

```bash
git clone https://github.com/NeerajGupta18/applied-ai-ml-assignments.git
cd applied-ai-ml-assignments
pip install -r requirements.txt
jupyter notebook
```

---

## 📁 Project structure

```
applied-ai-ml-assignments/
├── Assignment 1/   → ML Model for Car Mileage Estimation
├── Assignment 2/   → Simulated Driving Agent Behavior
├── Assignment 3/   → Data Cleaning & Preprocessing Techniques
├── Assignment 4/   → Vehicle Price Prediction
├── Assignment 5/   → Predictive Maintenance from Sensor Logs
├── Assignment 6/   → Traffic Sign Classification using CNN
├── Assignment 7/   → Pedestrian Detection using OpenCV
├── Assignment 8/   → Sentiment Analysis using LSTM
├── Assignment 9/   → Feature Importance Visualization
├── Assignment 10/  → MLOps Workflow Simulation
├── requirements.txt
└── README.md
```

---

## 🛠️ Tech stack

| Area | Libraries |
|------|-----------|
| Data | Pandas · NumPy · SciPy |
| Visualisation | Matplotlib · Seaborn |
| Classical ML | scikit-learn |
| Deep learning | PyTorch · TorchVision · TensorFlow / Keras |
| Computer vision | OpenCV · imutils |
| Explainability | SHAP |
| MLOps | MLflow · Docker |

---

## 📍 Project status

- ✅ All 10 assignments complete, one notebook each

---

<p align="center">Built with ☕ and 🧠 by <a href="https://github.com/NeerajGupta18">Neeraj Sudesh Gupta</a></p>
