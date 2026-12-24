# AI Document Risk & Compliance Classifier
Classifies PDF/TXT documents as low, medium or high risk and flags uncertain ones for manual review.

## Run
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Method
TF-IDF + Logistic Regression. The top weighted terms explain each prediction.
Confidence below 0.70 goes to manual review.

## Limitations
Training data is synthetic and English only, so scores do not reflect real documents.
Scanned PDFs without text are sent to manual review.

## Results (unseen sentences)
Accuracy 47%, macro F1 0.38. Low-risk documents with new wording are classified as medium. The model needs more varied data.
