# Spam SMS Detection

Task 01 of the SAM AI Internship. Classifies SMS messages as spam or ham.

## Dataset
UCI SMS Spam Collection (Almeida and Hidalgo), a tab-separated file at `data/SMSSpamCollection`.
See `data/readme` for the dataset's own terms and citation. The MIT License covers the code only.

## Method
1. **Preprocessing:** drop missing and duplicate rows, map ham/spam to 0/1.
2. **EDA:** class balance, message lengths, frequent words.
3. **Features:** lowercase, URL and number placeholders, TF-IDF with unigrams and bigrams.
4. **Models:** Naive Bayes, Logistic Regression, Linear SVM, Random Forest.
5. **Selection:** best mean 5-fold cross-validation F1 on the 80% training split.
6. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC and confusion matrix on the 20% test split.

## Setup (Windows PowerShell, Python 3.11)
```powershell
cd "D:\SAM_AI_ML_Internship\Task_01_Spam_SMS_Detection"
py -3.11 -m pytest
py -3.11 -m src.eda
py -3.11 -m src.train
py -3.11 -m streamlit run app/streamlit_app.py
```
To install dependencies: `py -3.11 -m pip install -r requirements.txt`

## Results
Run training, then copy the table from `reports/model_comparison.csv` here.

## Structure
```
app/      Streamlit app
data/     dataset
models/   saved model (generated)
reports/  figures and tables (generated)
src/      preprocessing, EDA, features, training, prediction
tests/    pytest tests
```

## Limitations
The data is English and dated, so newer scam styles or other languages may be missed.

## License
MIT. See `LICENSE`.
