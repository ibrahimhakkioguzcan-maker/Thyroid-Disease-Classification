# Thyroid Disease Classification

- **Course:** AI and Data Science for Innovation in Health Science / Term Project
- **Topic Code:** SE309-31
- **Author:** İbrahim Hakkı Oğuzcan
- **Student Number:** 220201066
- **GitHub:** ibrahimhakkioguzcan-maker

## Project Overview
This project explores machine learning methods for classifying thyroid disease using publicly available clinical and hormonal laboratory data from the UCI Machine Learning Repository (`thyroid0387.data`). The pipeline addresses real-world data challenges—including missing values, extreme hormonal outliers, and class imbalance—and compares multiple models against a **ZeroR baseline**. Model decisions are further explained using **SHAP** to highlight the most influential clinical features.

> **Disclaimer:** This project is strictly for academic and educational purposes. It is **not** intended for real-world clinical diagnosis, screening, or medical decision-making.

## Dataset
- **Source:** UCI Machine Learning Repository — Thyroid Disease Dataset (`id=102`, `thyroid0387.data`)
- **Link:** https://archive.ics.uci.edu/dataset/102/thyroid+disease
- **License / Terms:** Publicly released for research and educational use.
- **Target Formulation:** Binary classification (`0`: Healthy / Negative `-`, `1`: Thyroid Condition).

## Methodology
1. **Data Cleaning & Preprocessing:** Removed highly missing/redundant indicator columns (`TBG`, `*_measured`) and handled invalid age records (`age > 100` treated as missing). Applied a leak-free `ColumnTransformer` pipeline strictly fitted on the training set:
   - Numerical features: `SimpleImputer(strategy="median")` + `RobustScaler`
   - Categorical features: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
2. **Train/Test Split:** Stratified 80/20 split (`random_state=42`) to preserve original class ratios.
3. **Class Imbalance Handling:** Applied **SMOTE** exclusively to the training set.
4. **Models Evaluated:** ZeroR (`DummyClassifier`), Logistic Regression, Random Forest, XGBoost, and MLP (Neural Network).
5. **Explainability (XAI):** Used SHAP (`TreeExplainer`) on the best tree-based model (**XGBoost**) to visualize feature contributions.

## Final Model Comparison Results (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.9471** | **0.8869** | **0.9146** | **0.9005** | **0.9625** |
| Random Forest | 0.9422 | 0.8725 | 0.9125 | 0.8921 | 0.9550 |
| MLP (Neural Net) | 0.9063 | 0.7962 | 0.8625 | 0.8280 | 0.9079 |
| Logistic Regression | 0.7804 | 0.5649 | 0.6979 | 0.6244 | 0.6996 |
| ZeroR (Baseline) | 0.7384 | 0.0000 | 0.0000 | 0.0000 | 0.2616 |

### Key Findings
- **Why Accuracy Alone Fails:** The ZeroR baseline achieves **73.84% accuracy** simply by predicting the majority class, yet scores **0.0000** on Precision, Recall, and F1-Score—confirming the importance of imbalance-aware metrics.
- **Best Model:** **XGBoost** achieved the strongest overall performance (**F1-Score: 0.9005**, **PR-AUC: 0.9625**, **Recall: 0.9146**), outperforming linear and neural baselines on tabular clinical data.
- **Error Profile:** High Recall minimizes false negatives, which is critical in screening-style tasks where missing a positive case carries greater risk than a false alarm.

## Repository Structure
- `thyroid_disease_classification.ipynb` — Google Colab notebook containing EDA, preprocessing, modeling, evaluation plots, and SHAP analysis.
- `README.md` — Project documentation, methodology, results summary, and presentation link.

## How to Run
1. Open `thyroid_disease_classification.ipynb` in Google Colab.
2. Click `Runtime -> Run all`. All required packages and the official UCI dataset are loaded automatically.

## Member Contributions
- **İbrahim Hakkı Oğuzcan (Individual Project):** Completed all stages independently, including dataset selection, exploratory data analysis, preprocessing pipeline, SMOTE balancing, ZeroR baseline and model training, evaluation metrics and visualizations, SHAP explainability analysis, documentation, and presentation video.

## Presentation Video (English)
- **Video Link (Google Drive):** [Videoyu yükledikten sonra herkese açık Drive linkini buraya ekle]

## Tools & AI Disclosure
- **Libraries:** Python, NumPy, pandas, Matplotlib, Seaborn, scikit-learn, imbalanced-learn, XGBoost, SHAP.
- **AI Tools:** Used for project planning, debugging Colab/data-loading errors, and structuring README documentation.
