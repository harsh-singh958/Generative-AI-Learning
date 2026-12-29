from langchain_openai import OpenAI
from dotenv import load_dotenv
# Load environment variables(openai key) from .env file
load_dotenv()
# Create an instance of the OpenAI LLM
#llm = OpenAI(model_name="text-davinci-003", temperature=0.7)
llm = OpenAI(model_name="gpt-4", temperature=0.7)
result = llm.invoke("what is the capital of india?")
# invoke the LLM with a prompt and get the response
print(result)   
