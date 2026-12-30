
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_core.messages import AIMessage, HumanMessage
import streamlit as st

# I am creating llm using Huggingface model TinyLlama/TinyLlama-1.1B-Chat-v1.0

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(
        temperature=0.7,
        max_new_tokens=100
    )
)

# Finally creating the model using ChatHuggingFace class
model = ChatHuggingFace(llm=llm)

# Chat template
chat_template = ChatPromptTemplate([
    ('system', 'you are a helpful customer support agent'),

    # Placeholder for all previous chat records
    MessagesPlaceholder(variable_name='chat_history'),

    ('human', '{query}')
])

chat_history = []

# Load chat history
with open('LANGCHAIN_PROMPTS/chat_history.txt', encoding='utf-8') as f:

    # Reading chat history line by line
    for line in f.readlines():

        if line.startswith("Human:"):
            chat_history.append(
                HumanMessage(content=line.replace("Human:", "").strip())
            )

        elif line.startswith("AI:"):
            chat_history.append(
                AIMessage(content=line.replace("AI:", "").strip())
            )


# Take user input
query = st.chat_input(
    'You can ask about previous history or any other topic:'
)

if query:

    # Checking if user wants to exit
    if query.lower() in ["exit", "quit", "bye"]:

        st.write("AI: Goodbye!")

    else:
        # chain method-->I am using only one call
        prompt=chat_template | model
        result=prompt.invoke({'chat_history':chat_history,'query':query})

        # Create prompt
        #prompt = chat_template.invoke({
            #'chat_history': chat_history,
            #'query': query
        #})

        # Invoke the model
        #result = model.invoke(prompt)

        # Append user and AI messages to chat history
        chat_history.append(HumanMessage(content=query))
        chat_history.append(AIMessage(content=result.content))

        # Display AI response
        st.write(result.content)

        # Save chat history
        with open('LANGCHAIN_PROMPTS/chat_history.txt', 'a', encoding='utf-8') as f:

            f.write(f"Human: {query}\n")
            f.write(f"AI: {result.content}\n")
