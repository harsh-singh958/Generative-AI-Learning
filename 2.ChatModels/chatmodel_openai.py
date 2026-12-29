from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()
# Create an instance of the OpenAI Chat LLM
chat_llm = ChatOpenAI(model_name="gpt-4", temperature=0.7,max_completion_tokens=10)
# Invoke the Chat LLM with a prompt and get the response
result = chat_llm.invoke("what is the capital of india?")
print(result)   