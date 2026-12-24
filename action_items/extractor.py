import calendar, re
from datetime import date, timedelta
from difflib import SequenceMatcher
import joblib

DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = [m.lower() for m in calendar.month_name[1:]]
model = joblib.load("action_model.joblib")

def find_date(text, today):
    t = text.lower()
    if "tomorrow" in t: return today + timedelta(1)
    if re.search(r"\b(today|tonight)\b", t): return today
    if "next week" in t: return today + timedelta(7)
    if "end of the month" in t or "month end" in t:
        return today.replace(day=calendar.monthrange(today.year, today.month)[1])
    for i, day in enumerate(DAYS):
        if day in t: return today + timedelta((i - today.weekday()) % 7 or 7)
    m = re.search(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2})", t)
    if m:
        month, day = MONTHS.index(m[1]) + 1, int(m[2])
        try:
            d = date(today.year, month, day)
            return d if d >= today else date(today.year + 1, month, day)
        except ValueError:
            return None
    return None

def find_owner(sentence, speaker, names):
    for name in names:
        if re.search(rf"\b{name}\b(,| will| can| should| has to| needs to)", sentence, re.I) or \
           re.search(rf"(can|could) {name}\b", sentence, re.I):
            return name
    if re.search(r"\b(I will|I'll|I’ll|let me|I can|I have to|I need to)\b", sentence, re.I):
        return speaker
    return ""

def extract(transcript, today, threshold=0.5, review_below=0.7):
    lines = [l.split(":", 1) for l in transcript.splitlines() if ":" in l]
    names = sorted({s.strip() for s, _ in lines})
    items = []
    for speaker, speech in lines:
        for sentence in re.split(r"(?<=[.?!])\s+", speech.strip()):
            if not sentence: continue
            conf = float(model.predict_proba([sentence])[0][1])
            if conf < threshold: continue
            if any(SequenceMatcher(None, sentence.lower(), x["Task"].lower()).ratio() > 0.8 for x in items):
                continue  # duplicate task
            owner = find_owner(sentence, speaker.strip(), names)
            due = find_date(sentence, today)
            issues = []
            if not owner: issues.append("missing owner")
            if not due: issues.append("missing deadline")
            if conf < review_below: issues.append("low confidence")
            items.append({"Task": sentence.rstrip(".?!"), "Owner": owner, "Deadline": due.isoformat() if due else "",
                          "Confidence": round(conf, 2), "Status": "Review: " + ", ".join(issues) if issues else "Ready"})
    return items
