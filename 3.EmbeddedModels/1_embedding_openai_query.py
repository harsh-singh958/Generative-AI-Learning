from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)
result = embedding.embed_query("Delhi is the capital of India")
#It will return a list of 32 floating point numbers representing the embedding vector for the input text.
print(str(result))
# It will [0.1, 0.2, ..., 0.32]print a list of 32 floating point numbers representing the embedding vector for the input text.
