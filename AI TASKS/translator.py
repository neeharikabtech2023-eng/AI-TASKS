import streamlit as st
from googletrans import Translator

translator = Translator()

st.title("Language Translation Tool")

text = st.text_area("Enter Text")

languages = {
    "English": "en",
    "Telugu": "te",
    "Hindi": "hi"
}

source = st.selectbox("Source", languages.keys())
target = st.selectbox("Target", languages.keys())

if st.button("Translate"):
    translated = translator.translate(
        text,
        src=languages[source],
        dest=languages[target]
    )

    st.success(translated.text)