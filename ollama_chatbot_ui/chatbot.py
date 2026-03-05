import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Initialize model
chat_model = ChatOllama(
    model="gemma3:270m",
    temperature=0
)

# Initialize session chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        SystemMessage(content="You are a funny ai agent")
    ]

st.title("GenAI Chatbot")

# Show previous messages
for message in st.session_state.chat_history:
    if isinstance(message, HumanMessage):
        st.chat_message("user").write(message.content)
    elif isinstance(message, AIMessage):
        st.chat_message("assistant").write(message.content)

# User input
user_input = st.chat_input("Type your message...")

if user_input:
    st.chat_message("user").write(user_input)

    st.session_state.chat_history.append(
        HumanMessage(content=user_input)
    )

    response = chat_model.invoke(st.session_state.chat_history)

    st.session_state.chat_history.append(
        AIMessage(content=response.content)
    )

    st.chat_message("assistant").write(response.content)