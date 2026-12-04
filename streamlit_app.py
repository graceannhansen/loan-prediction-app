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


# Credit score bands (FICO scale, 300 to 850), lowest score in each band.
CREDIT_SCORE_BANDS = [
    (800, "Exceptional"),
    (740, "Very good"),
    (670, "Good"),
    (580, "Fair"),
    (300, "Poor"),
]
# The model was trained on a yes/no "credit history meets guidelines" field,
# so a score at or above this cutoff counts as meeting the guidelines.
CREDIT_SCORE_CUTOFF = 670


def evaluate_credit_score(score):
    """Rate a credit score and decide whether it meets the lending guidelines.

    Returns (rating, meets_guidelines), e.g. ("Good", True) for 700.
    """
    rating = next(name for floor, name in CREDIT_SCORE_BANDS if score >= floor)
    return rating, score >= CREDIT_SCORE_CUTOFF


def go_to_prediction():
    """Switch the page menu to the Prediction form."""
    st.session_state.page = "Prediction"


app_mode = st.sidebar.selectbox("Select Page", ["Home", "Prediction"], key="page")
st.sidebar.caption("Home introduces the app. Prediction checks a loan request.")

if app_mode == "Home":
    st.title("LOAN PREDICTION :")
    st.write(
        "Find out whether a loan request is likely to be approved. "
        "Fill in a short form and click **Predict**."
    )
    st.button("Check a loan request", type="primary", on_click=go_to_prediction)
    st.image("loan_image.jpg", width=320)
    st.write("@DSU for learning purposes only")

elif app_mode == "Prediction":
    st.title("Loan Prediction")
    st.write(
        "Fill in the form and click **Predict**. "
        "Type each number directly or use the + and - buttons."
    )

    with st.form("loan_form"):
        st.subheader("About the applicant")
        col1, col2 = st.columns(2)
        with col1:
            Gender = st.radio("Gender", ("Male", "Female"), horizontal=True)
            Married = st.radio("Married", ("No", "Yes"), horizontal=True)
            Self_Employed = st.radio("Self-employed", ("No", "Yes"), horizontal=True)
        with col2:
            Education = st.radio("Education", ("Graduate", "Not Graduate"), horizontal=True)
            Dependents = st.radio(
                "Number of dependents", ("0", "1", "2", "3+"), horizontal=True
            )
            credit_score = st.number_input(
                "Credit score",
                min_value=300, max_value=850, value=700, step=1,
                help=(
                    "The applicant's credit score, from 300 to 850. "
                    f"A score of {CREDIT_SCORE_CUTOFF} or higher meets the lending guidelines."
                ),
            )

        st.subheader("Income")
        col3, col4 = st.columns(2)
        with col3:
            ApplicantIncome = st.number_input(
                "Applicant's monthly income ($)",
                min_value=0, value=5000, step=100,
                help="Income before taxes, per month. Example: 5000",
            )
        with col4:
            CoapplicantIncome = st.number_input(
                "Co-applicant's monthly income ($)",
                min_value=0, value=0, step=100,
                help="Enter 0 if there is no co-applicant.",
            )

        st.subheader("About the loan")
        col5, col6 = st.columns(2)
        with col5:
            loan_dollars = st.number_input(
                "Loan amount ($)",
                min_value=1000, max_value=1000000, value=130000, step=1000,
                help="The full amount requested, in dollars. Example: 130000",
            )
            Property_Area = st.selectbox(
                "Property area", ("Urban", "Semiurban", "Rural")
            )
        with col6:
            Loan_Amount_Term = st.number_input(
                "Loan term (months)",
                min_value=12, max_value=480, value=360, step=12,
                help="360 months is a 30-year loan; 180 months is 15 years.",
            )

        submitted = st.form_submit_button("Predict", type="primary")

    with st.expander("What do these fields mean?"):
        st.dataframe(load_csv("informations.csv"), hide_index=True)

    if submitted:
        credit_rating, meets_guidelines = evaluate_credit_score(credit_score)
        # One row, encoded the same way the model was trained (see train_model.py).
        # The model was trained with the loan amount in thousands of dollars.
        sample = {
            "ApplicantIncome": ApplicantIncome,
            "CoapplicantIncome": CoapplicantIncome,
            "LoanAmount": loan_dollars / 1000,
            "Loan_Amount_Term": float(Loan_Amount_Term),
            "Credit_History": 1.0 if meets_guidelines else 0.0,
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

        model = load_model()
        # Put the columns in the exact order the model saw during training
        single_sample = pd.DataFrame([sample])[list(model.feature_names_in_)]
        prediction = model.predict(single_sample)
        probability = model.predict_proba(single_sample)[0][1]

        st.divider()
        if prediction[0] == 1:
            st.success("Congratulations!! You will get the loan from the bank.")
        else:
            st.error("According to our calculations, you will not get the loan from the bank.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Chance of approval", f"{probability:.0%}")
        m2.metric("Credit score", f"{credit_score}", credit_rating, delta_color="off")
        m3.metric("Loan amount", f"${loan_dollars:,.0f}")
        m4.metric("Monthly income", f"${ApplicantIncome + CoapplicantIncome:,.0f}")

        if meets_guidelines:
            st.caption(
                f"A credit score of {credit_score} is rated {credit_rating} and meets "
                f"the lending guidelines ({CREDIT_SCORE_CUTOFF} or higher)."
            )
        else:
            st.caption(
                f"A credit score of {credit_score} is rated {credit_rating}, which is below "
                f"the {CREDIT_SCORE_CUTOFF} needed to meet the lending guidelines."
            )

        st.image("6m-rain.gif" if prediction[0] == 1 else "green-cola-no.gif")
