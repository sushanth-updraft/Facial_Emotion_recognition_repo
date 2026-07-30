import streamlit as st

st.set_page_config(page_title="Test", layout="wide")

st.title("🎵 Emotion Aware Music System")
st.write("Basic app working!")

col1, col2 = st.columns([7, 3])

with col1:
    st.write("Webcam column")

with col2:
    st.write("Chat column")