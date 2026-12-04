\# Bank Customer Term Deposit Subscription Prediction



\## Project Overview

This project uses Machine Learning to predict whether a bank customer is likely to subscribe to a term deposit.



The project includes data analysis, preprocessing, feature selection, feature engineering, model training, hyperparameter tuning, evaluation, and a Streamlit web application.



\## Problem Statement

Banks conduct marketing campaigns to encourage customers to subscribe to term deposits. Contacting every customer can be costly and inefficient.



This project develops a machine learning solution to help identify customers who may be more likely to subscribe.



\## Dataset

\- \*\*Source:\*\* UCI Machine Learning Repository

\- \*\*Dataset:\*\* Bank Marketing (Full Dataset)

\- \*\*Records:\*\* 45,211

\- \*\*Original Features:\*\* 16 input features and 1 target feature

\- \*\*Target:\*\* `y` (yes/no)



Dataset source: https://archive.ics.uci.edu/dataset/222/bank+marketing



\## Technologies Used

\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Seaborn

\- Joblib

\- Streamlit

\- Jupyter Notebook



\## Machine Learning Workflow

1\. Problem identification

2\. Dataset collection and understanding

3\. Exploratory Data Analysis (EDA)

4\. Data cleaning and preprocessing

5\. Feature extraction

6\. Feature selection

7\. Feature engineering

8\. Training five machine learning algorithms

9\. Hyperparameter tuning

10\. Model evaluation and comparison

11\. Final model selection

12\. Model saving and deployment



\## Models Implemented

\- Logistic Regression

\- Decision Tree

\- Random Forest

\- Gradient Boosting

\- Extra Trees



\## Final Model

The selected final model is \*\*Gradient Boosting\*\*.



Test performance:

\- Accuracy: 89.33%

\- Precision: 59.59%

\- Recall: 27.32%

\- F1 Score: 37.46%

\- ROC-AUC: 79.64%

\- PR-AUC: 44.36%



The final model was selected based on its F1 Score and ROC-AUC performance.



\## Project Files

\- `Bank\_Marketing\_ML\_Project.ipynb` — Complete machine learning notebook.

\- `app.py` — Streamlit web application.

\- `bank\_marketing\_final\_model.joblib` — Saved final model and preprocessing pipeline.

\- `requirements.txt` — Required Python libraries.



\## Installation and Setup



Clone the repository:



```bash

git clone https://github.com/MIAN0078/bank-marketing-prediction.git

cd bank-marketing-prediction

```



Install dependencies:



```bash

pip install -r requirements.txt

```



Run the Streamlit application:



```bash

streamlit run app.py

```



Open the local URL displayed in the terminal.



\## Application Features

\- Project overview

\- Model performance comparison

\- Customer information input form

\- Term deposit subscription prediction

\- Prediction probabilities

\- Model limitations and explanations



\## Limitations

\- Predictions are based on historical bank marketing data.

\- Model predictions are not guaranteed outcomes.

\- The model should support, not replace, business decisions.

\- Call duration was excluded to avoid data leakage.

\- Model performance may vary on new customer populations.



\## Deployment

The application is deployed using Streamlit Community Cloud.



Live Application: https://bank-marketing-prediction-mian.streamlit.app/



\## Author

GitHub: https://github.com/MIAN0078



\## License

This project is developed for educational and individual data science project purposes.



