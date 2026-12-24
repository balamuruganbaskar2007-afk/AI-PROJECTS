from datetime import date
from extractor import extract

TODAY = date(2027, 1, 4)  # Monday
# (speaker, sentence, expected) where expected is None or (owner, deadline)
DATA = [
 ("Meena", "Hello all, shall we begin.", None),
 ("Meena", "Karthik, can you email the invoice by Wednesday?", ("Karthik", "2027-01-06")),
 ("Karthik", "Sure, no problem.", None),
 ("Karthik", "I will also clean the database tomorrow.", ("Karthik", "2027-01-05")),
 ("Sana", "The release went smoothly last Friday.", None),
 ("Sana", "I'll draft the test plan by next week.", ("Sana", "2027-01-11")),
 ("Meena", "Sana has to renew the domain before January 20.", ("Sana", "2027-01-20")),
 ("Meena", "We need to improve the search page.", ("", "")),
 ("Karthik", "Customers were happy with the support.", None),
 ("Meena", "Someone should check the backup today.", ("", "2027-01-04")),
 ("Sana", "That was a good discussion.", None),
 ("Karthik", "Let me set up the demo laptop by Friday.", ("Karthik", "2027-01-08")),
]
found = extract("\n".join(f"{s}: {t}" for s, t, _ in DATA), TODAY)
by_task = {x["Task"]: x for x in found}
gold = [(t.rstrip(".?!"), e) for _, t, e in DATA if e]
hits = [(by_task[t], e) for t, e in gold if t in by_task]
p, r = len(hits) / max(len(found), 1), len(hits) / len(gold)
print(f"Task detection: precision {p:.2f}, recall {r:.2f}, F1 {2*p*r/max(p+r, 1e-9):.2f}")
print(f"Owner accuracy: {sum(x['Owner'] == e[0] for x, e in hits)}/{len(hits)}")
print(f"Deadline accuracy: {sum(x['Deadline'] == e[1] for x, e in hits)}/{len(hits)}")
