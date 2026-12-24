# AI Customer Support Ticket Triage
Predicts a ticket's category and urgency, routes it to a queue, and logs low-confidence cases for human review.

## Run
    pip install -r requirements.txt
    python generate_data.py
    python train.py
    streamlit run app.py

## Method
TF-IDF (word and character n-grams) + Logistic Regression, one model each for category and urgency.
Evaluation uses held-out sentences, with F1-score, precision, recall and confusion matrix.

## Limitations
The data is synthetic (template-generated) and English only. It has no resolution history.
Scores do not represent real-world performance.
