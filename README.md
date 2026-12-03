# Loan Prediction App

A Streamlit web app that predicts whether a loan request will be approved, using a random forest trained on the loan prediction data set. Built for INFS 784 (AI Applications) at Dakota State University. For learning purposes only.

## Files

| File | Purpose |
|---|---|
| `streamlit_app.py` | The app script (Home page and Prediction page) |
| `RF.sav` | The trained random forest model |
| `train_model.py` | Trains the model on `train.csv` and saves `RF.sav` |
| `MY PROJECT.ipynb` | The notebook that walks through the data and the model |
| `train.csv`, `test.csv` | The loan data set |
| `informations.csv` | Description of each input, shown on the Prediction page |
| `loan_image.jpg`, `6m-rain.gif`, `green-cola-no.gif` | Images used by the app |
| `requirements.txt` | Python packages the app needs |

## Run it locally

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Retrain the model

```
python train_model.py
```

`RF.sav` has to be saved with the same scikit-learn version listed in `requirements.txt`.
