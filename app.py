import streamlit as st
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ---------------- ENV ----------------

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
import os
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_ENDPOINT"] = ""


# ---------------- MODEL ----------------

model = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=groq_api_key,
    streaming=True
)


# ---------------- PROMPTS ----------------

translator_prompt = """
You are a multilingual translation assistant.

Translate the sentence into {language}.

Return:
1. Native script
2. Roman pronunciation in English letters inside brackets.

Example:
Hello → नमस्ते (Namaste)
Hello → হ্যালো (Hello)

Return ONLY in this format:
Translated sentence (Roman pronunciation)
"""

benglish_prompt = benglish_prompt = """
The user will provide Benglish text
(Bengali written using English letters).

Convert it into correct Bengali script.

Also provide the English meaning in brackets.

Example:

Input: ami jabo na
Output: আমি যাবো না (I will not go)

Input: ami kal office jabo
Output: আমি কাল অফিস যাব (I will go to the office tomorrow)

Return ONLY in this format:
Bengali sentence (English meaning)
"""


# ---------------- PROMPT TEMPLATES ----------------

translator_template = ChatPromptTemplate.from_messages(
    [
        ("system", translator_prompt),
        ("user", "{text}")
    ]
)

benglish_template = ChatPromptTemplate.from_messages(
    [
        ("system", benglish_prompt),
        ("user", "{text}")
    ]
)

parser = StrOutputParser()

translator_chain = translator_template | model | parser
benglish_chain = benglish_template | model | parser


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="BharatLingo AI",
    page_icon="🇮🇳",
    layout="wide"
)

st.title("BharatLingo AI")
st.caption("Multilingual Indian Translator + Benglish Converter")

st.divider()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.header("⚙ Settings")

    mode = st.selectbox(
        "Select Mode",
        [
            "English → Indian Languages",
            "Benglish → Bengali (with English Meaning)"
        ]
    )

    languages = [
        "Hindi",
        "Bengali",
        "Tamil",
        "Telugu",
        "Kannada",
        "Malayalam",
        "Marathi",
        "Gujarati",
        "Punjabi",
        "Odia"
    ]

    if mode == "English → Indian Languages":
        language = st.selectbox(
            "Target Language",
            languages
        )

    st.caption("Powered by Groq + LangChain")


# ---------------- MAIN LAYOUT ----------------

col1, col2 = st.columns(2)


# ---------------- INPUT PANEL ----------------

with col1:

    st.subheader("Input")

    if mode == "English → Indian Languages":
        text = st.text_area("Enter English text")

    else:
        text = st.text_area("Enter Benglish text")

    generate = st.button("🚀 Generate")


# ---------------- RESULT PANEL ----------------

with col2:

    st.subheader("Result")

    if generate:

        if text.strip() == "":
            st.warning("Please enter some text")

        else:

            response_placeholder = st.empty()
            full_response = ""

            if mode == "English → Indian Languages":

                result = translator_chain.invoke(
                    {
                        "language": language,
                        "text": text
                    }
                )

                response_placeholder.markdown(f"### 🌍 Translation\n\n{result}")

            else:

                result = benglish_chain.invoke(
                    {
                        "text": text
                    }
                )

                response_placeholder.markdown(f"### 🔄 Conversion\n\n{result}")