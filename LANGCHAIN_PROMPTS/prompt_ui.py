#prompt(summry)->fetch->send to LLM->display the output
from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
import streamlit as st
from langchain_core.prompts import PromptTemplate
# I am making a simple UI for the LLM model using streamlit
# I am creating llm using Huggingface model TinyLlama/TinyLlama-1.1B-Chat-v1.0 
llm=HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    pipeline_kwargs=dict(temperature=0.7,
                   max_new_tokens=100)
)
# finally creating the model using ChatHuggingFace class
model=ChatHuggingFace(llm=llm)
# I am adding Research Tool header using st.header method
##st.header("Research Tool")
#Now i am creating text input using st.text_input method to take input from user
##user_input=st.text_input("Enter your prompt:")
#Now i am creating a button using st.button method to trigger the model when clicked
#if st.button("Submit"):
    # when button is clicked, I am invoking the model using model.invoke method and passing user_input as argument
    #result=model.invoke(user_input)
    # finally displaying the output using st.write method
    #st.write(result.content)
    #-------> static prompt concept using streamlit
##if st.button('summarize'):
    #Here I am using static prompt to summarize the input text. You can change it as per your requirement.
    ##result=model.invoke(user_input)
    ##st.write(result.content)

#------> Now I am using dynamic prompt concept
# Here i am creating a selectbox using st.selectbox method to take input from user for different tasks like summarize, translate, etc.
# now i am creating header using st.header method to display the output of the model
st.header('Research Tool')
#now  i am creating dropdown and i am giving some research paper options to the user to select from. You can change it as per your requirement.
paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )
#I am asking here Explanation Style and Explanation Length from the user using selectbox method. You can change it as per your requirement.
style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 
#I am asking here Explanation Length from the user using selectbox method. You can change it as per your requirement.
length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )
#template
template=PromptTemplate(template = """
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {style_input}
Explanation Length: {length_input}

1. Mathematical Details:
    - Include relevant mathematical equations if present in the paper.
    - Explain the mathematical concepts using simple, intuitive code snippets where
      applicable.

2. Analogies:
    - Use relatable analogies to simplify complex ideas.

If certain information is not available in the paper, respond with: "Insufficient
information available" instead of guessing.

Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",
input_variables=["paper_input", "style_input", "length_input"],validate_template=True
) 
#why am I using validate_template=True? Because it ensures that the template is correctly formatted and all required input variables are provided. If there are any issues with the template, it will raise an error during initialization, allowing me to catch and fix them early in the development process.
#I will fill the placeholder values in the prompt template using the input variables provided by the user. The model will then generate a summary based on the filled prompt template.
prompt = template.invoke({'paper_input': paper_input,
                           'style_input': style_input, 
                           'length_input': length_input}
                           )
#Now I am designing a prompt template using load_prompt method and passing the prompt template file name as argument. You can change it as per your requirement.
#template1 = load_prompt('template.json')
if st.button('Summarize'):
    #chain = template | model
    #result = chain.invoke({
        #'paper_input':paper_input,
        #'style_input':style_input,
        #'length_input':length_input
    #})
    #st.write(result.content)
    result = model.invoke(prompt)
    st.write(result.content)
    #I am taking three things from the user-->create a prompt template-->fill the prompt template-->invoke the model using the filled prompt template ---> send to the llm as input--->and finally display the output .