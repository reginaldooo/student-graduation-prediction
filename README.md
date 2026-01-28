# 🎓 Student Graduation Prediction (Early Warning System)

**Python | Scikit-learn | Google Colab**

This project develops a machine learning–based early warning system to predict student graduation timeliness at the Faculty of Computer Science, Universitas Brawijaya.  
The system assists academic management in identifying students who are at risk of delayed graduation at an early stage.

---

## 📌 Overview

On-time graduation is a key indicator of academic quality and institutional performance in higher education.  
This project applies **Educational Data Mining (EDM)** techniques to analyze historical student academic records and classify graduation outcomes into two categories:

- **On Time**
- **Delayed**

The predictive model supports **data-driven decision making** in the academic environment.

---

## 🚀 Key Results

Based on a comparative evaluation of three classification algorithms:

- Random Forest  
- Support Vector Machine (SVM)  
- K-Nearest Neighbors (KNN)  

the **Random Forest** model achieved the best overall performance:

- **Accuracy:** 73%  
- **AUC Score:** 0.79  
- **Precision (On Time):** 0.78  

---

## 🔍 Feature Importance Insight

Feature importance analysis indicates that **Grade Point Average (GPA / IPS) in Semester 3 (IPS 3)** is the most influential predictor of graduation timeliness.  
This finding highlights **mid-study academic performance** as a critical early warning signal.

---

## 🛠 Methodology

This study follows the **Knowledge Discovery in Databases (KDD)** framework:

- Data preprocessing (missing value imputation and feature scaling)
- Handling imbalanced data using **SMOTE**
- Stratified data splitting (70:30)
- Stratified K-Fold Cross-Validation (*k = 5*)
- Hyperparameter tuning using **GridSearchCV**

---

## 💻 Tech Stack

- **Language:** Python  
- **Libraries:** Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn  
- **Environment:** Google Colab / Jupyter Notebook  

---

## 📊 Visualizations

The project generates the following evaluation visualizations:

- **Confusion Matrix** (Random Forest)
- **ROC Curve Comparison** (Random Forest, SVM, KNN)
- **Feature Importance Plot**

All figures are automatically saved in the `results/` directory.

---

## 👤 Author

**Muhammad Farrel Reginaldo Ahnaf**  
Faculty of Computer Science, Universitas Brawijaya
