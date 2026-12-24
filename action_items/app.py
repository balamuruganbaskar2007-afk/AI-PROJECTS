from datetime import date
import pandas as pd
import streamlit as st
from extractor import extract

st.title("AI Meeting Action-Item Extractor")
file = st.file_uploader("Upload transcript (.txt, one 'Name: sentence' per line)", type="txt")
text = st.text_area("Or paste it here", height=200)
meeting_date = st.date_input("Meeting date", date.today())

if st.button("Extract"):
    transcript = file.getvalue().decode("utf-8-sig", errors="replace") if file else text
    items = extract(transcript, meeting_date)
    if not items:
        st.warning("No action items found. Check the 'Name: sentence' format.")
    else:
        df = pd.DataFrame(items)
        st.dataframe(df, hide_index=True)
        st.download_button("Download CSV", df.to_csv(index=False), "action_items.csv")
