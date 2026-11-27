import streamlit as st

st.set_page_config(page_title="Churn risk", layout="wide")

pages = st.navigation(
    [
        st.Page("views/accounts_at_risk.py", title="Accounts at risk", icon=":material/format_list_numbered:", default=True),
        st.Page("views/customer_360.py", title="Customer 360", icon=":material/person_search:"),
    ]
)
pages.run()
