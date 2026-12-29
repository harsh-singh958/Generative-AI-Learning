from langchain_huggingface import HuggingFaceEmbeddings
embedding= HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
#text= "Delhi is the capital of India"
#result= embedding.embed_query(text)
#It will return a list of 384 floating point numbers representing the embedding vector for the input text.
documents=["Delhi is the capital of India", "Mumbai is the financial capital of India", "Bangalore is the IT hub of India"]
result= embedding.embed_documents(documents)    
print(str(result))  