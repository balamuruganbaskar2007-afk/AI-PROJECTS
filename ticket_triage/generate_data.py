import itertools, random
import pandas as pd

random.seed(42)

ISSUES = {
 "billing": ["I was charged twice this month", "my refund has not arrived", "the invoice amount is wrong",
   "payment failed but money was deducted", "I want to cancel my subscription and get my money back",
   "there is an unknown charge on my card", "the discount was not applied to my bill", "I need a GST invoice for my payment"],
 "technical": ["the app crashes when I open it", "the website shows a server error", "file upload is not working",
   "the dashboard loads very slowly", "I get an error while saving data", "the app freezes on my phone",
   "notifications are not coming", "the export button does nothing"],
 "account": ["I cannot log in to my account", "password reset email is not received", "my account is locked",
   "I want to change my registered email", "someone else accessed my account", "OTP is not coming during sign in",
   "I want to delete my account", "my profile details are not updating"],
 "product": ["does the premium plan support team members", "I would like a dark mode feature",
   "how do I use the report option", "is there a mobile version of the product", "can you add Tamil language support",
   "what is the difference between the plans", "do you offer a free trial", "can the product integrate with Google Sheets"],
}
URGENCY = {
 "high": ["this is urgent", "please fix immediately", "our whole team is blocked", "I need this today",
          "this is very serious", "we are losing customers because of this", "urgent help needed", "fix this immediately", "we are blocked and cannot work", "I need this resolved today", "this is a serious problem", "please act now, it is critical", "emergency, respond immediately", "it is critical for us today"],
 "medium": ["please check soon", "kindly resolve this in a few days", "this is affecting my work a bit",
            "please look into it", "I have been waiting since yesterday", "let me know the status this week", "please check this in a few days", "kindly look into it soon", "please resolve it this week", "it is affecting my work", "please update me on the status", "I am waiting for your reply", "kindly check and let me know", "soon would be helpful"],
 "low": ["no rush", "whenever you have time", "just curious", "it is not a big problem",
         "this is only a suggestion", "take your time", "there is no rush at all", "reply whenever you have time", "not a big problem for now", "just a small suggestion", "I am only curious", "take your time with this", "no hurry", "it can wait"],
}
OPENERS = ["Hi,", "Hello team,", "Dear support,", ""]

rows = []
for category, issues in ISSUES.items():
    for issue, (priority, phrases) in itertools.product(issues, URGENCY.items()):
        for phrase in phrases:
            text = f"{random.choice(OPENERS)} {issue}. {phrase}.".strip()
            rows.append({"text": text, "category": category, "priority": priority,
                         "issue": issue, "phrase": phrase})

pd.DataFrame(rows).sample(frac=1, random_state=42).to_csv("tickets.csv", index=False)
print(len(rows), "tickets saved to tickets.csv")
