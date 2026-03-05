from dotenv import load_dotenv
import os
from langchain.chat_models import init_chat_model
from langchain_core.messages import ChatMessage,AIMessage,HumanMessage,SystemMessage

load_dotenv()  # Load environment variables from .env file

model= init_chat_model("google_genai:gemini-2.5-flash-lite", temperature=0.7,max_tokens=20)  # Initialize the chat model with specified parameters

chat_history = [
    SystemMessage(content="You are a funny ai agent")
]  # Initialize an empty list to store chat history
print('---------------------Welcome to the GenAI Chatbot!---------------------')
print('---Type "exit" or "quit" to end the conversation.---')



while True:
   

    user_input = input("You: ")

    chat_history.append(HumanMessage(content=user_input))  # Add user input to chat history

    if user_input.lower() in ["exit", "quit"]:
        break

    response = model.invoke(chat_history)

    chat_history.append(AIMessage(content=response.content))  # Add model response to chat history
    print(f"Chatbot: {response.content}")