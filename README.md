# Student Exam Score Prediction (University Project)

Simple ML project: predict **Exam_Score** from student factors.

## Steps
1. `pip install -r requirements.txt`
2. Train models: `python src/train.py`
3. Run frontend: `streamlit run src/app.py`
4. Notebook: `jupyter notebook notebooks/ml_project.ipynb`

## Contents
- Data cleaning & preprocessing (impute missing, encode categoricals, scale)
- Feature selection (SelectKBest with f_regression)
- Models: Linear Regression + Random Forest Regressor
- Evaluation: R², MAE, RMSE
- Streamlit frontend for predictions
