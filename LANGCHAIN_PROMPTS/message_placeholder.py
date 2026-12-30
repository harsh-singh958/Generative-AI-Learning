from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_core.messages import AIMessage
# I am creating llm using Huggingface model TinyLlama/TinyLlama-1.1B-Chat-v1.0 
llm=HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(temperature=0.7,
                   max_new_tokens=100)
)
# finally creating the model using ChatHuggingFace class
model=ChatHuggingFace(llm=llm)
# chat template
chat_template= ChatPromptTemplate([
    ('system','you are a helpful customer support agent'),
# I am creating a placeholder that has the all previous chat record  when user send the query then our chatboat give the appropriate answer.
    MessagesPlaceholder(variable_name='chat_history'),
    ('human','{query}')
])
chat_history =[]
# load chat history
with open('LANGCHAIN_PROMPTS/chat_history.txt') as f:
    #read placeholder chathistory line by line and also are appending line by line into the chat_history list
    chat_history.extend(f.readlines())
#print(chat_history)

# create prompt
#now i am invoking the chat_template and full fill it by sending the required data{placeholder name:chat_history(where we are appending the reading data),provide required query}
#prompt=chat_template.invoke({'chat_history':chat_history,'query':input('You can ask about previous history If available')})
#print(prompt)
while True:
    prompt=chat_template.invoke({'chat_history':chat_history,'query':input('You can ask about previous history If available and can ask about other topic :')})
    result=model.invoke(prompt)
    chat_history.append(AIMessage(content=result.content))
    print(result.content)   
    #I am checking if user wants to exit the chatbot
    want_exit=input('If you want to exit then write exit: ')
    if want_exit.lower() in ["exit","quit","bye"]:
        #user input-(enter)-->quit-->trigger in the list-->AI:print Goodbye!-->break the loop
        print("AI: Goodbye!")
        break
