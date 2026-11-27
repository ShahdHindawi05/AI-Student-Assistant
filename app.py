
import streamlit as st
import csv
import os
from datetime import datetime

from knowledge import search_knowledge
from llm import generate_answer

st.set_page_config(
    page_title="AI Student Assistant",
    page_icon="🤖"
)

st.title("🤖 AI Student Assistant")

st.write(
    "Welcome! I am your AI Student Assistant. "
    "Ask me about Artificial Intelligence, Machine Learning, "
    "Python, Robotics, Sensors, and Computer Vision."
)

LOG_FILE = "conversation_logs.csv"


def save_conversation(question, answer):
    file_exists = os.path.exists(LOG_FILE)

    with open(LOG_FILE, "a", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["Date", "Question", "Answer"])

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            question,
            answer
        ])


if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Ask me a question...")

if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            result = search_knowledge(user_input)

            context = ""
            source = None

            if isinstance(result, tuple):
                context, source = result

            response, source_type = generate_answer(
                user_input,
                context
            )
            if source_type == "OUT_OF_SCOPE":
                pass

            elif source_type == "KNOWLEDGE_BASE" and source:
                response += f"\n\n**Source:** {source}"

            else:
                response += "\n\n**Source:** General AI Knowledge"
            st.markdown(response)
    st.session_state.messages.append(
        {"role": "assistant", "content": response}
    )

    save_conversation(user_input, response)
