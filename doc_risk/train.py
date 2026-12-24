import random
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

CLAUSES = {
 "high": ["Customer data was leaked online", "Sensitive records are kept without encryption", "The company faces a lawsuit and a large penalty", "An employee stole confidential information", "Fake invoices were used to claim money", "The business is operating without a valid license", "A security breach was not reported to the regulator", "Consent was not taken before collecting personal data", 
  "Customer passwords are stored in plain text", "Personal data was shared with a third party without consent",
  "The vendor accepts unlimited liability for all losses", "A data breach exposed customer records",
  "Payments were made without any approval or invoice", "The company has no license to use this software",
  "Safety inspections were skipped and records were falsified", "Confidential files were sent to a personal email",
  "The contract allows termination without notice and a heavy penalty", "Tax returns were not filed and a legal notice was received",
  "Cash gifts were given to a government official", "Admin access is shared among all employees"],
 "medium": ["The security review is still pending", "A few records are missing from the report", "The certificate will expire soon", "Some approvals were delayed this quarter", "The policy has not been updated recently", "Minor errors were found in two entries", "The vendor has not submitted the compliance form", "Training for new staff is incomplete", 
  "The vendor contract renews automatically every year", "Payment is delayed beyond the agreed period",
  "Some employees have not completed security training", "The privacy policy was last updated three years ago",
  "Backups are taken but restore testing is pending", "Two invoices are missing a purchase order number",
  "The audit found minor gaps in access reviews", "A software license will expire next month",
  "The supplier has changed the delivery terms", "Password rotation is not enforced for some accounts",
  "Documentation for the process is incomplete", "A late fee applies if the report is submitted late"],
 "low": ["All records were reviewed and approved", "The report was submitted on time", "No issues were found during the review", "The certificate is valid and up to date", "All staff completed the compliance form", "The team lunch was enjoyable", "Security checks passed successfully", "The new office furniture has arrived", 
  "The team meeting is scheduled every Monday", "The office will be closed for the public holiday",
  "All employees completed the training on time", "The monthly newsletter has been published",
  "Invoices were approved and paid on time", "Data is encrypted and access is reviewed quarterly",
  "The new cafeteria menu starts next week", "The audit was completed with no findings",
  "Laptops were distributed to new joiners", "The annual day event was a success",
  "Backups were restored and verified successfully", "The policy was reviewed and approved this year"],
}

def make_docs(clauses, n):
    docs, labels = [], []
    for _ in range(n):
        for label in clauses:
            body = random.sample(clauses[label], 2)
            body += random.sample(clauses["low"], 2)  # real documents also have normal lines
            random.shuffle(body)
            docs.append(". ".join(body) + ".")
            labels.append(label)
    return docs, labels

def new_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words=None, sublinear_tf=True),
                         LogisticRegression(max_iter=1000, C=5))

if __name__ == "__main__":
    random.seed(42)
    # last 3 clauses of each class are never used in training
    train_x, train_y = make_docs({k: v[:-3] for k, v in CLAUSES.items()}, 150)
    test_x, test_y = make_docs({k: v[-3:] for k, v in CLAUSES.items()}, 40)
    model = new_model().fit(train_x, train_y)
    pred = model.predict(test_x)
    print(classification_report(test_y, pred, zero_division=0))
    print("Confusion matrix", list(model.classes_))
    print(confusion_matrix(test_y, pred, labels=model.classes_))
    model = new_model().fit(*make_docs(CLAUSES, 200))
    joblib.dump(model, "risk_model.joblib")
    print("Model saved: risk_model.joblib")
