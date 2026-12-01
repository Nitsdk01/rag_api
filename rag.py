import os
import math
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


load_dotenv()
client=Groq(api_key=os.getenv("GROQ_API_KEY"))

embedder= SentenceTransformer("all-MiniLM-L6-v2")

records=[
    {"chunk_id":1, "source":"invoice_policy.txt",
     "text":"The agent detects mismatches between invoice amounts and purchase orders."},
    {"chunk_id":2,"source":"weather_report.txt",
     "text":"Heavy rain is expected across Bengaluru this weekend."},
    {"chunk_id":3, "source":"sports_news.txt",
     "text":"India won the cricket match by five wickets"},
     {"chunk_id":4, "source":"rag_notes.txt",
      "text":"RAG retrieves relevant documents before the LLM generates an answer."}
]

for record in records:
    record["vector"]=embedder.encode(record["text"])

def dot_product(a,b):
    total=0
    for i in range(len(a)):
        total+=a[i]*b[i]
    return total

def magnitude(v):
    return math.sqrt(dot_product(v,v))

def cosine_similarity(a,b):
    return dot_product(a,b)/(magnitude(a)*magnitude(b))

def find_top_k(query_vector, records, k, min_score=0.3):
    results=[]
    for record in records:
        score=cosine_similarity(query_vector, record["vector"])
        if score>=min_score:
            results.append((score,record))
            print("RESULTS:", results)
    results.sort(key=lambda pair:pair[0], reverse=True)
    return results[:k]

def rag_answer_with_sources(question):
    quest_vector=embedder.encode(question)
    top=find_top_k(quest_vector, records, 3)

    if len(top)==0:
        return {"answer": "I dont have info on that","sources":[]}

    context="\n".join(record["text"] for score, record in top)

    response=client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role":"system", "content": "Answer ONLY using the context below. If the answer is not in the context, say you dont know"},
            {"role":"system", "content": f"Context:\n{context}\n\nQuestion:{question}"}
        ],
        temperature=0
    )
    answer =response.choices[0].message.content 
    sources=[f'{record["source"]} (chunk{record["chunk_id"]})' for score, record in top]

    if "dont know" in answer.lower().replace("'", ""):
        sources=[]
    return {"answer":answer, "sources": sources}

if __name__=="__main__":
    print(rag_answer_with_sources("How are billing problems detected"))
    print(rag_answer_with_sources("Best biryani in hyderabad?"))
