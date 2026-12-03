import os
import math
from dotenv import load_dotenv
from groq import Groq
from fastembed import TextEmbedding

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

load_dotenv(os.path.join(BASE_DIR,".env"))
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Same MiniLM model, run with ONNX instead of torch
embedder = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2", cache_dir=os.path.join(BASE_DIR,"models"))


def embed(text):
    # embed() takes a list and returns a generator, so take the first vector
    return list(embedder.embed([text]))[0]


records = [
    {"chunk_id": 1, "source": "invoice_policy.txt",
     "text": "The agent detects mismatches between invoice amounts and purchase orders."},
    {"chunk_id": 2, "source": "weather_report.txt",
     "text": "Heavy rain is expected across Bengaluru this weekend."},
    {"chunk_id": 3, "source": "sports_news.txt",
     "text": "India won the cricket match by five wickets."},
    {"chunk_id": 4, "source": "rag_notes.txt",
     "text": "RAG retrieves relevant documents before the LLM generates an answer."}
]

for record in records:
    record["vector"] = embed(record["text"])


def dot_product(a, b):
    total = 0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total

def magnitude(v):
    return math.sqrt(dot_product(v, v))


def cosine_similarity(a, b):
    return dot_product(a, b) / (magnitude(a) * magnitude(b))


def find_top_k(query_vector, records, k, min_score=0.3):
    results = []
    for record in records:
        score = cosine_similarity(query_vector, record["vector"])
        if score >= min_score:
            results.append((score, record))
    results.sort(key=lambda pair: pair[0], reverse=True)
    return results[:k]


def rag_answer_with_sources(question):
    quest_vector = embed(question)
    top = find_top_k(quest_vector, records, 3)

    if len(top) == 0:
        return {"answer": "I don't have info on that", "sources": []}

    context = "\n".join(record["text"] for score, record in top)

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "Answer ONLY using the context below. If the answer is not in the context, say you don't know."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
        ],
        temperature=0
    )

    answer = response.choices[0].message.content
    sources = [f'{record["source"]} (chunk {record["chunk_id"]})' for score, record in top]

    if "don't know" in answer.lower().replace("\u2019", "'"):
        sources = []

    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    print(rag_answer_with_sources("How are billing problems detected?"))
    print(rag_answer_with_sources("Best biryani in Hyderabad?"))
