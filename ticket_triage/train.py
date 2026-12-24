import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline, make_union

df = pd.read_csv("tickets.csv")

def train(target, group):
    # Test on sentences the model never saw during training (2 per class)
    held = []
    for _, part in df.groupby(target):
        held += sorted(part[group].unique())[::3][:2]
    test_mask = df[group].isin(held)
    train_df, test_df = df[~test_mask], df[test_mask]

    model = make_pipeline(make_union(
                              TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                              TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
                          LogisticRegression(max_iter=1000, C=5))
    model.fit(train_df.text, train_df[target])
    pred = model.predict(test_df.text)

    print(f"\n===== {target.upper()} =====")
    print(classification_report(test_df[target], pred, zero_division=0))
    print("Confusion matrix", list(model.classes_))
    print(confusion_matrix(test_df[target], pred, labels=model.classes_))

    model.fit(df.text, df[target])  # final model uses all data
    joblib.dump(model, f"{target}_model.joblib")

train("category", "issue")
train("priority", "phrase")
