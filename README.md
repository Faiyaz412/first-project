# Restaurant Tip Predictor

A small data science project: explore restaurant tips, store the data in
PostgreSQL, compare models, and serve predictions in a Streamlit web app.

## What I did
- Loaded the tips dataset with pandas and explored it with charts
- Saved the data in PostgreSQL and answered questions with SQL
- Compared Linear Regression and XGBoost with cross-validation
- Built a Streamlit app that predicts the tip from the bill and group size

## Key finding
On this small dataset (244 rows), a simple linear model beat XGBoost.
A stronger model is not always better, so always compare against a simple baseline.

## Run the app
    pip install -r requirements.txt
    streamlit run app.py

## Tools
Python, pandas, scikit-learn, XGBoost, PostgreSQL, SQL, Streamlit

