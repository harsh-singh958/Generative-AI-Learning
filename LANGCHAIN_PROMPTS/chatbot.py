# Our goal is-->Making a chatbot that can answer questions about a specific topic using LangChain prompts.
#console:
#you:___________
#AI:_____________
#you:___________
#AI:_____________
#List of messages(multi-turn conversation)-->Static Message(System Message,Human Message,AI Message)
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
# I am creating llm using Huggingface model TinyLlama/TinyLlama-1.1B-Chat-v1.0 
llm=HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(temperature=0.7,
                   max_new_tokens=100)
)
# finally creating the model using ChatHuggingFace class
model=ChatHuggingFace(llm=llm)
# I am making chathistory whom chatbot will remeber the previous chat
#chat_history = []
# Improvement:this concept is used to connect meesage.py file
chat_history = [
    SystemMessage(content='You are a helpful AI assistant')
]


#Part 1 ---->
#I run infinite loop to keep the chatbot running until user wants to exit
while True:
    #I am taking input from user using input method
    user_input=input("You: ")
    #I am apending the current user_input in the  chat history then current chat will also include in the previous chat that helps in the next chat.
    #chat_history.append(user_input)
    #Improvement: using Human Message
    chat_history.append(HumanMessage(content=user_input))
    #I am checking if user wants to exit the chatbot
    if user_input.lower() in ["exit","quit","bye"]:
        #user input-(enter)-->quit-->trigger in the list-->AI:print Goodbye!-->break the loop
        print("AI: Goodbye!")
        break
    #now  I am creating a static prompt to generate response from the model based on user input. You can change it as per your requirement.
    #result=model.invoke(user_input)
    #I am sending the history to the model here current user input is also include in the last
    result= model.invoke(chat_history)
    #Invoke the model--> send the chat history to the model -->model generate the respond--> store the output in the result
    # I am apending the current response into the chat history
    #chat_history.append(result.content)
    #Improvement: I am converting the result into AI message using AIMessage()
    chat_history.append(AIMessage(content=result.content))
    print("AI:",result.content)
    #print the result content
#I am printing the entire chat history when i exit the loop.
print("chat_history:",chat_history)

#Part 2 ---->
# Using the above code ,model feel difficulty to read the chat history because in the chat history
#is not given which message is sended by user and which message is sended by AI.
# So I use langchain to solve this problem because langchain has some features-->
# System message,Human message,AI message  which display the message with id. I will discuss in message.py

#Part 3--->
    # It is used for the dynamic prompt concept. Here I am creating a prompt template to generate response from the model based on user input. You can change it as per your requirement.
    #I am creating a prompt template to generate response from the model based on user input
    #template=PromptTemplate(template = """
    #You are a helpful AI assistant. Answer the following question based on your knowledge and provide relevant information.
    
    #Question: {user_input}
    
    #If you don't know the answer, respond with "I'm not sure about that."
    #""",
   # input_variables=["user_input"],validate_template=True
    #)
    #I will fill the placeholder values in the prompt template using the input variables provided by the user. The model will then generate a response based on the filled prompt template.
    #prompt = template.invoke({'user_input': user_input})
    #I am invoking the model using model.invoke method and passing filled prompt as argument
    #result=model.invoke(prompt)
    #finally displaying the output using print method
    #print("AI:",result.content)