
from sentence_transformers import CrossEncoder

# Load the reranking model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# User question
question = "What Python skills are required for the job?"

# Retrieved document chunks
documents = [
    "PwC provides risk consulting services to clients.",
    "Candidates should have hands-on proficiency in Python and SQL.",
    "Candidates should have completed their graduation in 2025 or 2026.",
    "Knowledge of AI, Machine Learning and Generative AI is preferred."
]

# Create question-document pairs
pairs = [
    (question, document)
    for document in documents
]

# Calculate relevance scores
scores = reranker.predict(pairs)

# Combine documents and scores
results = list(zip(documents, scores))

# Sort by relevance score (highest first)
results.sort(
    key=lambda item: item[1],
    reverse=True
)

print("\nRERANKING RESULTS")

for document, score in results:
    print("\nScore:", round(float(score), 4))
    print("Document:", document)
