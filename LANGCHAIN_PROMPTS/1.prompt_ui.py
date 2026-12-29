from langchain_huggingface import ChatHuggingFace,HuggingFacePipeline
import streamlit as st
from langchain_core.prompts import PromptTemplate,load_prompt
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
st.header('Research Tool')
#now  i am creating dropdown and i am giving some research paper options to the user to select from. You can change it as per your requirement.
paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )
#I am asking here Explanation Style and Explanation Length from the user using selectbox method. You can change it as per your requirement.
style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 
#I am asking here Explanation Length from the user using selectbox method. You can change it as per your requirement.
length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )
#I am loading the prompt template from the JSON file
template = load_prompt('template.json')
# I will fill the placeholder values in the prompt template using the input variables provided by the user. The model will then generate a summary based on the filled prompt template.
prompt = template.invoke({'paper_input': paper_input,
                            'style_input': style_input, 
                            'length_input': length_input})
if st.button('Summarize'):
    #Here I am using the filled prompt to summarize the input text. You can change it as per your requirement.
    result=model.invoke(prompt)
    st.write(result.content)

# work flow of the entire process is as follows:
#prompt template-(convert )-->json file(template.save('template.json')) -->user give required input-->fill the placeholder values in the prompt template using the input variables provided by the user --->call the model--->send the promt-->model will generate a summary based on the filled prompt template. 
   