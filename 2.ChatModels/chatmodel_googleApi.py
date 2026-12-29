from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
#It is used to load gemani api key from .env file
# Create an instance of the Google Generative AI Chat LLM
chat_llm = ChatGoogleGenerativeAI(model_name="models/chat-bison-001", temperature=0.7,max_completion_tokens=10)
# Invoke the Chat LLM with a prompt and get the response
result = chat_llm.invoke("what is the capital of india?")   
print(result.content)   