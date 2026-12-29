# Embedding Documents with OpenAI -> It gives embedding vector of the document. It is useful for semantic search, clustering, and other NLP tasks.
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)
documents=["Delhi is the capital of India", "Mumbai is the financial capital of India", "Bangalore is the IT hub of India"]
result = embedding.embed_documents(documents)
#It will return a 2-D list and each row contains 32 floating point numbers representing the embedding vector for the input text.
print(str(result))
# It will print a 2-D list and each row contains 32 floating point numbers representing the embedding vector for the input text.
