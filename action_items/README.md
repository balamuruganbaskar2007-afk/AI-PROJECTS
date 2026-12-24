# AI Meeting Action-Item Extractor
Turns a meeting transcript into task, owner, deadline, confidence and status.

## Run
    pip install streamlit scikit-learn pandas joblib
    python train.py
    python evaluate.py
    streamlit run app.py

## Method
Sentences are split by speaker. TF-IDF + Logistic Regression detects action sentences.
Rules find the owner and deadline. Validation flags missing fields and low confidence, and removes duplicates.

## Limitations
Training data is synthetic. The test set is one small hand-written transcript.
English only. No LLM or transformer is used.
