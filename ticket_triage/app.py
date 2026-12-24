import csv
from datetime import datetime
import joblib
import streamlit as st

THRESHOLD = 0.60
QUEUES = {"billing": "Finance Team", "technical": "Tech Support",
          "account": "Account Security", "product": "Product Team"}

@st.cache_resource
def load():
    return joblib.load("category_model.joblib"), joblib.load("priority_model.joblib")

def predict(model, text):
    probs = model.predict_proba([text])[0]
    best = probs.argmax()
    return model.classes_[best], float(probs[best])

st.title("AI Support Ticket Triage")
category_model, priority_model = load()
text = st.text_area("Paste the support ticket (English)")

if st.button("Analyse"):
    if not text.strip():
        st.warning("Please type a ticket first.")
    else:
        category, c_conf = predict(category_model, text)
        priority, p_conf = predict(priority_model, text)
        a, b = st.columns(2)
        a.metric("Category", category.title(), f"{c_conf:.0%} confidence", delta_color="off")
        b.metric("Urgency", priority.title(), f"{p_conf:.0%} confidence", delta_color="off")

        if min(c_conf, p_conf) < THRESHOLD:
            st.warning("Low confidence: sent to Human Review")
            with open("review_log.csv", "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"),
                                        text, category, c_conf, priority, p_conf])
        else:
            st.success(f"Routed to: {QUEUES[category]}")
