import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

# Initialize the prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are an intelligent information extraction assistant.

Extract useful information from the paragraph provided by the user.

Present the information clearly using headings:

Movie Name:
Release Date:
Director:
Main Cast:
Music Composer:
Setting / Background:
Main Plot:
Scientific Concepts:
Key Themes:
Short Summary (2-3 lines):

Only extract information present in the text.
Do not invent information.
Keep the answer clean and structured.
"""),
    ("human", """
Extract the information from the following text:

{paragraph}
""")
])

# Initialize the model
model = ChatOllama(
    model="gemma3:270m",
    temperature=0.6
)

# Streamlit app title
st.title("GenAI Movie Info Extractor")

# Session chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display previous messages
for msg in st.session_state.chat_history:
    role = "user" if msg["role"] == "human" else "assistant"
    st.chat_message(role).write(msg["content"])

# Input box
user_input = st.chat_input("Enter your paragraph...")

if user_input:
    # Show user message
    st.chat_message("user").write(user_input)
    st.session_state.chat_history.append({"role": "human", "content": user_input})

    # Format the prompt with user input
    final_prompt = prompt.invoke({"paragraph": user_input})

    # Get response from the model
    response = model.invoke(final_prompt)

    # Show model response
    st.chat_message("assistant").write(response.content)
    st.session_state.chat_history.append({"role": "assistant", "content": response.content})