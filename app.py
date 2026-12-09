import streamlit as st
import pandas as pd
#title


#form
with st.form('email',clear_on_submit=False):
    st.write("Please input email here")
    emailUser=st.text_area('email input')

    # Every form must have a submit button.
    submitted = st.form_submit_button("Submit")
    if submitted:
        st.write("emailUser")
        st.write(emailUser)


#textbox

#button

#results
