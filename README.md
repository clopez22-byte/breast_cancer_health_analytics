# Breast Cancer Classification and Health Analytics Dashboard

A Streamlit-based Capstone 1 research prototype using the Breast Cancer Wisconsin (Diagnostic) dataset (569 records, 30 predictors).

## Dashboard modules

1. Dashboard Overview
2. Dataset Explorer
3. Classification Analysis
4. Cell-Nuclei Measurement Analysis
5. Feature Importance
6. Model Comparison
7. Classification Demonstration
8. Analytical Interpretation
9. Recommendation Center
10. Model Evaluation

## Machine learning models

- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- Logistic Regression

## Dataset source

The application loads the Wisconsin Diagnostic breast cancer dataset through scikit-learn's bundled copy of the UCI dataset.

- UCI dataset page: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- DOI: https://doi.org/10.24432/C5DW2B

The app includes a CSV download button so the dataset can be exported from the Dataset Explorer page.

## Run locally

1. Install Python 3.10 or newer.
2. Extract this project folder.
3. Open a terminal in the project folder.
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Run:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually http://localhost:8501).

## Deploy with GitHub and Streamlit Community Cloud

1. Create a GitHub repository, for example `breast-cancer-health-analytics`.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Visit https://share.streamlit.io/ and sign in using GitHub.
4. Select **Create app**.
5. Choose your repository, branch (usually `main`), and main file path `app.py`.
6. Deploy the app.
7. Streamlit Community Cloud will install packages from `requirements.txt`.

## Important research and safety notice

This is an educational and research prototype. It is not a medical device, screening service, or diagnostic system. The classification demonstration uses synthetic feature values based on the public dataset's ranges. Do not enter patient data. Model outputs must not be used to diagnose a person or guide treatment. Clinical decisions must be made by qualified healthcare professionals.

The dataset is historical and relatively small. Performance on this dataset does not establish clinical validity or generalizability to other hospitals or populations.
