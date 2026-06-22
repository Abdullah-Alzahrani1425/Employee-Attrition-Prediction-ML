# 📊 Employee Attrition Prediction using Machine Learning
**Applied Machine Learning Project (CCDS 322) — University of Jeddah**

An end-to-end data mining pipeline to predict employee turnover and understand the primary drivers behind resignation using historical HR data. This project implements, evaluates, and compares multiple classification models to provide actionable insights for data-driven human resource management.

---

## 👥 Team Members
*   **Abdullah Al-Zahrani**
*   **Abdulelah Nasser**
*   **Tariq Al-Qahtani**
*   **Mohannad Al-Omari**

**Supervised by:** Dr. Omar Alghushairy

---

## 📌 Project Overview & Goal
High employee turnover induces substantial costs in recruitment, training, and lost productivity. The goal of this project is to develop a robust binary classification pipeline to identify employees at risk of leaving (*Attrition*). 

Additionally, we validate specific institutional hypotheses regarding the impact of compensation, overtime work, and job satisfaction on retention.

### 🔬 Research Hypotheses
*   **H1 (Overtime):** Employees working overtime are significantly more likely to leave.
*   **H2 (Satisfaction):** Lower job satisfaction and work-life balance scores correlate with higher attrition rates.
*   **H3 (Income):** Monthly income is a critical predictor; lower earners exit more frequently.

---

## 🛠️ Tech Stack & Tools
*   **Language:** Python 3.12
*   **Data Manipulation:** Pandas, NumPy
*   **Machine Learning:** Scikit-learn
*   **Visualization:** Matplotlib, Seaborn

---

## 📊 Dataset & Preprocessing
The model is trained on the **IBM HR Analytics Employee Attrition & Performance** dataset (`WA_Fn-UseC_-HR-Employee-Attrition.csv`), which consists of **1,470 employee records** and **35 attributes**.

### 🔧 Preprocessing Pipeline:
1.  **Dropping Constants:** Removed non-informative and unique/constant columns (`EmployeeCount`, `StandardHours`, `Over18`, `EmployeeNumber`).
2.  **Target Encoding:** Mapped the target variable `Attrition` from text (`Yes`/`No`) to binary numeric (`1`/`0`).
3.  **Categorical Features:** Multi-class categorical attributes were encoded using `LabelEncoder`.
4.  **Feature Scaling:** Standardized numerical columns using `StandardScaler` to ensure optimal performance for distance-based algorithms.
5.  **Imbalance Handling:** The dataset is highly imbalanced (**83.9% Stay | 16.1% Exit**). We addressed this by utilizing the `class_weight='balanced'` parameter in our linear and tree models.

<p align="center">
  <img src="attrition_dist.png" width="350" alt="Attrition Distribution">
</p>

---

## 🤖 Models & Evaluation
We trained and evaluated three major classification algorithms under a **80/20 train-test split strategy** with stratified sampling:

### 📈 Final Performance Summary

| Model | Accuracy | AUC-ROC | 5-Fold CV Acc | Strengths / Best For |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression** | 75.2% | **0.807** | 74.4% | **Best for Attrition Detection** (Highest Recall: 77%) |
| **K-Nearest Neighbors (KNN)** | **84.7%** | 0.710 | 84.5% | High baseline accuracy but completely biased by imbalance (9% Recall) |
| **Random Forest** | 83.7% | 0.757 | **85.5%** | **Best Overall Performance** & most stable generalizable deployment |

<p align="center">
  <img src="model_comparison.png" width="800" alt="Model Comparison Chart">
</p>

### 🔍 Key Experimental Findings
*   **The "HR Choice" Paradox:** While KNN shows the highest absolute accuracy, it fails drastically in production by missing **91%** of actual leavers. 
*   **Logistic Regression** successfully addresses class imbalance, capturing **36 out of 47 actual attrition cases** (77% Recall), making it the smartest model for proactive HR interventions.

<p align="center">
  <img src="confusion_matrices.png" width="900" alt="Confusion Matrices">
</p>

<p align="center">
  <img src="roc_curves.png" width="500" alt="ROC Curves Comparison">
</p>

---

## 💡 Feature Importance & Insights
Using the **Random Forest** ensemble architecture, we extracted the topmost structural features impacting employee retention:

1.  **Monthly Income** (Highest predictive weight)
2.  **Age**
3.  **Total Working Years**
4.  **Daily / Monthly Rate**

The empirical data directly validates **H3** and **H1**, proving that compensation equity, career maturity, and lifestyle stability are the dominant parameters driving institutional attrition.

<p align="center">
  <img src="feature_importance.png" width="600" alt="Random Forest Feature Importance">
</p>

---

## ⚖️ Ethical & Professional Responsibilities
*   **Data Privacy:** Real-world usage requires strict adherence to regulations like the **Saudi Personal Data Protection Law (PDPL)** and GDPR through absolute data anonymization.
*   **Transparency & Explainability:** Utilizing inherently explainable architectures ensures HR teams can transparently explain model decisions without black-box biases.
*   **Human-in-the-Loop:** Predictions are restricted to decision-support metrics; ultimate career-altering choices must strictly remain under qualified human oversight.

---

## 📁 Repository Structure
```text
├── WA_Fn-UseC_-HR-Employee-Attrition.csv   # Dataset
├── PROJECT_ML_FAINAL.ipynb                 # Interactive Notebook Pipeline
├── attrition_dist.png                     # Visual Output: Data balance
├── confusion_matrices.png                 # Visual Output: Evaluation metrics
├── feature_importance.png                 # Visual Output: Feature analysis
├── model_comparison.png                   # Visual Output: Comparison chart
├── roc_curves.png                         # Visual Output: Discriminative performance
└── README.md                              # Project Documentation
