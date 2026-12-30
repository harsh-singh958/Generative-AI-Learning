#Part 2 ---->
# Using the above code ,model feel difficulty to read the chat history because in the chat history
#is not given which message is sended by user and which message is sended by AI.
# So I use langchain to solve this problem because langchain has some features-->
# System message,Human message,AI message  which display the message with id.
#system message : message is sended by the user
# Human message : message is sended by the human
#system message : message is sended in the starting(top) of the conversation Ex: you are a good doctor tell me about this ___ medicine.
#messages  --> chat history 


# Our goal is-->Making a chatbot that can answer questions about a specific topic using LangChain prompts.
#console:
#you:___________
#AI:_____________
#you:___________
#AI:_____________
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
# I am creating llm using Huggingface model TinyLlama/TinyLlama-1.1B-Chat-v1.0 
llm=HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(temperature=0.7,
                   max_new_tokens=100)
)
# finally creating the model using ChatHuggingFace class
model=ChatHuggingFace(llm=llm)
# create chat history using messages
messages=[
    SystemMessage(content='you are a helpful assistant'),
    HumanMessage(content='Tell me about langchain')
]
#Invoke the model
result= model.invoke(messages)
# I am appending the AI generated response
messages.append(AIMessage(content=result.content))
print(messages)
#now I  will  integrate message.py file with chatbot.py file