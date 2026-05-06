import streamlit as st

st.set_page_config(page_title="Test", layout="wide")

st.title("Test Dashboard")
st.write("This is a test to see if Streamlit is working")

if st.button("Click me"):
    st.write("Button clicked!")
