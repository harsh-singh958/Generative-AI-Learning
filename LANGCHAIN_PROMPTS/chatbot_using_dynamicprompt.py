# Our goal is-->Making a chatbot that can answer questions about a specific topic using LangChain prompts.
#console:
#you:___________
#AI:_____________
#you:___________
#AI:_____________
#invoke-->List of messages(multi-turn conversation)-->Dyanmic Message(ChatPromptTemplate)
# system Message->dynamic->you are a helpful{domain} expert
# Human Message--> dynamic-->explain about {topic}
#from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
chat_template = ChatPromptTemplate([
    #we donot use like this messages because it donot full fill the value of domain and topic
   # SystemMessage(content='you are a healpful {domain} expert'),
    #HumanMessage(content='Explain in simple terms, what is {topic}')
    # we define like this prompt template
    ('system','you are a helpful {domain} expert'),
    ('human','Explain in simple terms, what is {topic}')
])
prompt= chat_template.invoke({'domain':'cricket','topic':'Dusara'})
print(prompt)
# Now I will use placeholder-> placeholder:here we store entire chat history like a database when we have need then i can retrieve the content recording to the needed topic
