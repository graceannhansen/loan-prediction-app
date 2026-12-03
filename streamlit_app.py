import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Prediction", page_icon="💰")


@st.cache_resource
def load_model():
    """Load the trained random forest once and reuse it across reruns."""
    with open("RF.sav", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


app_mode = st.sidebar.selectbox("Select Page", ["Home", "Prediction"])

if app_mode == "Home":
    st.title("LOAN PREDICTION :")
    st.image("loan_image.jpg")
    st.write("@DSU for learning purposes only")

elif app_mode == "Prediction":
    st.title("Loan Prediction")
    st.write(load_csv("informations.csv"))

    st.subheader(
        "Fill in the client's information in the sidebar, then click Predict "
        "to get a reply to the loan request."
    )

    st.sidebar.header("Information about the client :")
    Gender = st.sidebar.radio("Gender", ("Male", "Female"))
    Married = st.sidebar.radio("Married", ("No", "Yes"))
    Self_Employed = st.sidebar.radio("Self Employed", ("No", "Yes"))
    Dependents = st.sidebar.radio("Dependents", options=["0", "1", "2", "3+"])
    Education = st.sidebar.radio("Education", ("Graduate", "Not Graduate"))
    ApplicantIncome = st.sidebar.slider("ApplicantIncome", 0, 10000, 0)
    CoapplicantIncome = st.sidebar.slider("CoapplicantIncome", 0, 10000, 0)
    LoanAmount = st.sidebar.slider("LoanAmount in K$", 9.0, 700.0, 200.0)
    Loan_Amount_Term = st.sidebar.selectbox(
        "Loan_Amount_Term",
        (12.0, 36.0, 60.0, 84.0, 120.0, 180.0, 240.0, 300.0, 360.0, 480.0),
        index=8,
    )
    Credit_History = st.sidebar.radio("Credit_History", (0.0, 1.0))
    Property_Area = st.sidebar.radio("Property_Area", ("Rural", "Urban", "Semiurban"))

    # One row, encoded the same way the model was trained (see train_model.py)
    sample = {
        "ApplicantIncome": ApplicantIncome,
        "CoapplicantIncome": CoapplicantIncome,
        "LoanAmount": LoanAmount,
        "Loan_Amount_Term": Loan_Amount_Term,
        "Credit_History": Credit_History,
        "Male": int(Gender == "Male"),
        "Married_yes": int(Married == "Yes"),
        "Dependents_0": int(Dependents == "0"),
        "Dependents_1": int(Dependents == "1"),
        "Dependents_2": int(Dependents == "2"),
        "Dependents_3+": int(Dependents == "3+"),
        "Graduate": int(Education == "Graduate"),
        "Self_Employed_yes": int(Self_Employed == "Yes"),
        "Rural": int(Property_Area == "Rural"),
        "Semiurban": int(Property_Area == "Semiurban"),
        "Urban": int(Property_Area == "Urban"),
    }

    if st.button("Predict"):
        model = load_model()
        # Put the columns in the exact order the model saw during training
        single_sample = pd.DataFrame([sample])[list(model.feature_names_in_)]
        prediction = model.predict(single_sample)
        probability = model.predict_proba(single_sample)[0][1]

        if prediction[0] == 0:
            st.error("According to our calculations, you will not get the loan from the bank.")
            st.image("green-cola-no.gif")
        elif prediction[0] == 1:
            st.success("Congratulations!! You will get the loan from the bank.")
            st.image("6m-rain.gif")
        st.caption(f"Estimated probability of approval: {probability:.0%}")
