import itertools, random
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

random.seed(42)
TASKS = ["send the report", "update the website", "fix the login bug", "prepare the slides", "call the client",
         "test the payment page", "share the budget sheet", "book the meeting room", "write the user guide",
         "review the design", "collect feedback", "deploy the new version"]
ACTIONS = ["I will {t}", "I'll {t} by Friday", "Ravi, can you {t}", "Priya will {t} tomorrow", "Please {t}",
           "We need to {t}", "Arun, please {t} by next week", "Let me {t}", "You should {t} today",
           "Could you {t} before Monday", "Divya has to {t}", "Make sure to {t}"]
OTHERS = ["Good morning everyone", "I think the meeting went well", "The client liked the demo",
          "We finished that last week", "Can you hear me", "Yes, that sounds good", "Thanks for joining",
          "The sales were higher this month", "I agree with that point", "Let's start the meeting",
          "The server was down yesterday", "That is all for today", "How was your weekend",
          "The design looks nice", "Ravi already sent the report", "Priya updated the website yesterday",
          "I fixed the bug last night", "We discussed the budget before", "Nothing else from my side",
          "The payment page works fine now", "I am not sure about that", "Okay, understood",
          "Feedback from users was positive", "The room was booked earlier", "Sorry, I was on mute"]

actions = [a.format(t=t) for a, t in itertools.product(ACTIONS, TASKS)]
others = OTHERS * (len(actions) // len(OTHERS))
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=5, class_weight="balanced"))
model.fit(actions + others, [1] * len(actions) + [0] * len(others))
joblib.dump(model, "action_model.joblib")
print("Model saved: action_model.joblib")
