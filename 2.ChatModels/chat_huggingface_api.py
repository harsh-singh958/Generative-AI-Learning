from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv
load_dotenv()
# Create an instance of the Hugging Face Chat LLM
# Create Hugging Face LLM
llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    temperature=0.7,
    max_new_tokens=100
)
chat_llm = ChatHuggingFace(llm=llm)
 #Invoke the Chat LLM with a prompt and get the response
result = chat_llm.invoke("what is the capital of india?")
print(result.content) 
  
