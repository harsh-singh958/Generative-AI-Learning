from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
load_dotenv()
# Create an instance of the Anthropic Chat LLM
chat_llm = ChatAnthropic(model_name="claude-v1", temperature=0.7,max_completion_tokens=10)
# Invoke the Chat LLM with a prompt and get the response
result = chat_llm.invoke("what is the capital of india?")
print(result.content)