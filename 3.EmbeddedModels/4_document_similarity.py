from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
load_dotenv()
embedding= OpenAIEmbeddings(model='text-embedding-3-large', dimensions=300)
#It will return a list of 300 floating point numbers representing the embedding vector for the input
documents=["Delhi is the capital of India", "Mumbai is the financial capital of India", "Bangalore is the IT hub of India", "Kolkata is the cultural capital of India", "Chennai is the automobile hub of India"    
           , "Hyderabad is the IT hub of India", "Pune is the education hub of India", "Ahmedabad is the textile hub of India", "Jaipur is the tourism hub of India", "Lucknow is the historical capital of India"]
query="tell me about the IT hub of India"
doc_embeddings=embedding.embed_documents(documents)
query_embedding=embedding.embed_query(query)
#Compute cosine similarity between the query embedding and document embeddings
similarities=cosine_similarity([query_embedding], doc_embeddings)[0]
index,score=sorted(list(enumerate(similarities)), key=lambda x: x[1])[-1]       
#enumerate(similarities) will give the index and similarity score of each document with respect to the query.And then we sort the list based on the similarity score and get the last element which will be the most similar document to the query.x[1] will give the similarity score and we sort on the basis of it. and x[0] will give the index of the document in the original documents list.
print(query)
print (documents[index])
print("similarity score is :",score)
# note : good way to store the embeddings vector into the database and then retrieve it when needed for similarity search.That is called retrieval process.
