from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=300)

document = [
    "Surya has passed his college and doing his job in Delhi",
    "Krish is still studying in 9th class, He is an intelligent boy.",
    "Might Guy is one of Gill's favourite character."
]

query = "Tell me about Gill"

doc_embeddings = embedding.embed_documents(document)
query_embeddings = embedding.embed_query(query)

scores = cosine_similarity([query_embeddings], doc_embeddings)[0]

index, score = sorted(list(enumerate(scores)), key=lambda x:x[1])[-1]

print(document[index])
print(score)



