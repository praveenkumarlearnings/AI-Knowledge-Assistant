
from pathlib import Path

from agent import (
    create_multi_pdf_agent,
    chat_with_pdf,
    get_last_retrieved_context
)


# -------------------------------------------------
# 1. LOCAL PDF UPLOAD WRAPPER
# -------------------------------------------------

class LocalPDF:

    def __init__(self, path):

        self.path = Path(path)
        self.name = self.path.name

    def getvalue(self):

        return self.path.read_bytes()


# -------------------------------------------------
# 2. LOAD PDF FILES
# -------------------------------------------------

pdf_files = [
    LocalPDF(
        r"C:\Users\PRAVEEN\Downloads\pwc.pdf"
    ),
    LocalPDF(
        r"C:\Users\PRAVEEN\Downloads\PwC_Specialist_RC_Job_Description.pdf"
    )
]


# -------------------------------------------------
# 3. INITIALIZE RAG AGENT
# -------------------------------------------------

print("\nInitializing RAG agent...")

agent, total_chunks, document_names = (
    create_multi_pdf_agent(pdf_files)
)

print("\nTotal indexed chunks:", total_chunks)
print("Indexed documents:", document_names)


# -------------------------------------------------
# 4. ASK ONE QUESTION
# -------------------------------------------------

question = "What is the candidate's current job title?"

print("\nQuestion:", question)

answer = chat_with_pdf(
    agent,
    question
)


# -------------------------------------------------
# 5. GET RETRIEVED CONTEXT
# -------------------------------------------------

context = get_last_retrieved_context()


# -------------------------------------------------
# 6. DISPLAY RESULTS
# -------------------------------------------------

print("\n" + "=" * 60)
print("GENERATED ANSWER")
print("=" * 60)

print(answer)

print("\n" + "=" * 60)
print("RETRIEVED CONTEXT")
print("=" * 60)

if context:

    print(context[:3000])

else:

    print("WARNING: No retrieved context was captured.")

print("\n" + "=" * 60)
print("CONTEXT CAPTURE STATUS")
print("=" * 60)

print("Context captured:", bool(context))
print("Context characters:", len(context))
