import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader

THRESHOLD = 0.70

def read_text(file):
    if file.name.lower().endswith(".pdf"):
        text = " ".join(page.extract_text() or "" for page in PdfReader(file).pages)
    else:
        text = file.getvalue().decode("utf-8-sig", errors="replace")
    return re.sub(r"\s+", " ", text).strip()

def classify(model, text):
    tfidf, clf = model[0], model[1]
    vector = tfidf.transform([text])
    probs = clf.predict_proba(vector)[0]
    best = int(probs.argmax())
    weights = vector.toarray()[0] * clf.coef_[best]
    words = tfidf.get_feature_names_out()
    terms = [words[i] for i in np.argsort(weights)[::-1][:5] if weights[i] > 0]
    return clf.classes_[best], float(probs[best]), ", ".join(terms)

st.title("AI Document Risk & Compliance Classifier")
model = joblib.load("risk_model.joblib")
files = st.file_uploader("Upload documents (PDF or TXT)", type=["pdf", "txt"], accept_multiple_files=True)

if files:
    rows = []
    for file in files:
        text = read_text(file)
        if not text:
            rows.append({"File": file.name, "Risk": "unknown", "Confidence": 0.0,
                         "Important terms": "", "Action": "Manual review (no text found)"})
            continue
        risk, conf, terms = classify(model, text)
        action = "Manual review" if conf < THRESHOLD else ("Flagged" if risk == "high" else "OK")
        rows.append({"File": file.name, "Risk": risk, "Confidence": round(conf, 2),
                     "Important terms": terms, "Action": action})
    df = pd.DataFrame(rows)
    a, b, c = st.columns(3)
    a.metric("Documents", len(df))
    b.metric("High risk", int((df.Risk == "high").sum()))
    c.metric("Manual review", int(df.Action.str.startswith("Manual").sum()))
    st.bar_chart(df.Risk.value_counts())
    st.dataframe(df, hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False), "risk_report.csv")
