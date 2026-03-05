from langchain_ollama import ChatOllama
from langchain_core.messages import ChatMessage,AIMessage,HumanMessage,SystemMessage

chat_model = ChatOllama(
    model="gemma3:270m",
    temperature=0
)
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

    response = chat_model.invoke(chat_history)

    chat_history.append(AIMessage(content=response.content))  # Add model response to chat history
    print(f"Chatbot: {response.content}")






response = chat_model.invoke("What is the capital of France?")
print(response.content)