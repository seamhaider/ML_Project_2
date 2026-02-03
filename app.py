import numpy as np
import pandas as pd
import gradio as gr
import pickle

# load trained model
with open("final_pred.pkl", "rb") as file:
    model = pickle.load(file)


def loan_prediction(
    Gender, Married, Dependents, Education, Self_Employed,
    ApplicantIncome, CoapplicantIncome, LoanAmount,
    Loan_Amount_Term, Credit_History, Property_Area):

    
    if ApplicantIncome <= 0:
        return "আপনার আয় 0 হতে পারে না ❌"

    if Loan_Amount_Term <= 5:
        return "ঋণ পরিশোধের মেয়াদ অবশ্যই ৬ মাস বা তার বেশি হতে হবে।"

    total_income=ApplicantIncome+CoapplicantIncome
    kisti= LoanAmount/Loan_Amount_Term

    if kisti > 0.4 * total_income:
        return "আপনার আয়ের তুলনায় কিস্তি বেশি ❌"

    # if kisti > total_income:
    #     return "❌ আপনার আয় কিস্তি দেওয়ার জন্য যথেষ্ট না"

    LoanAmount = LoanAmount / 1000

    input_df = pd.DataFrame(
        [[
            Gender, Married, Dependents, Education, Self_Employed,
            ApplicantIncome, CoapplicantIncome, LoanAmount,
            Loan_Amount_Term, Credit_History, Property_Area
        ]],
        columns=[
            "Gender", "Married", "Dependents", "Education", "Self_Employed",
            "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
            "Loan_Amount_Term", "Credit_History", "Property_Area"
        ]
    )

    pred = model.predict(input_df)[0]
    return "Loan Approved ✅" if pred == "Y" else "Loan Rejected ❌"
    



# Gradio Inputs (simple + Bangla-English mixed)
ginputs = [
    gr.Radio(["Male", "Female"], label="Gender (লিঙ্গ)"),
    gr.Radio(["Yes", "No"], label="Married? (বিবাহিত)"),
    gr.Dropdown(["0", "1", "2", "3+"], label="Dependents (নির্ভরশীল)"),
    gr.Radio(["Graduate", "Not Graduate"], label="Education (শিক্ষা)"),
    gr.Radio(["Yes", "No"], label="Self Employed? (নিজের ব্যবসা)"),
    gr.Number(label="Applicant Income (আপনার আয়)"),
    gr.Number(label="Co-applicant Income (পরিবারের আয়)"),
    gr.Number(label="Loan Amount (লোনের পরিমাণ)"),
    gr.Number(label="Loan Term in Months (মাস)"),
    gr.Radio(
    [1.0, 0.0],
    label="Credit History {1.0 = YES : 0.0 = NO} (আগে লোন ঠিকমতো শোধ করেছেন?)"),
    gr.Dropdown(["Semiurban", "Urban", "Rural"], label="Property Area (বাড়ির এলাকা)")
]

# Launch app (same Interface style)
app = gr.Interface(
    fn=loan_prediction,
    inputs=ginputs,
    outputs=gr.Textbox(label="Prediction Result"),
    title="Loan Status Prediction App"
)

app.launch()
# app.launch(share=True)