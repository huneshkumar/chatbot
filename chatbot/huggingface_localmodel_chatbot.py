from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        max_new_tokens=512,
        max_length=None,   # 👈 Add this
        do_sample=False,
        repetition_penalty=1.03,
    ),
)


chat_history = []  # Initialize an empty list to store chat history
print('---------------------Welcome to the GenAI Chatbot!---------------------')
print('---Type "exit" or "quit" to end the conversation.---')
chat_model = ChatHuggingFace(llm=llm)
while True:
    user_input = input("You: ")

    # chat_history.append({"role": "user", "content": user_input})  # Add user input to chat history

    if user_input.lower() in ["exit", "quit"]:
        break   

    response = chat_model.invoke(user_input)
    print(f"Chatbot: {response.content}")