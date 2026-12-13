
import os
import json
import csv
import re

from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from agent import (
    create_multi_pdf_agent,
    chat_with_pdf,
    get_last_retrieved_context
)

from unanswerable_questions import UNANSWERABLE_QUESTIONS


PDF_PATHS = [
    r"C:\Users\PRAVEEN\Downloads\pwc.pdf",
    r"C:\Users\PRAVEEN\Downloads\PwC_Specialist_RC_Job_Description.pdf"
]

OUTPUT_CSV = "rag_refusal_evaluation.csv"
MODEL_NAME = "gemini-3.5-flash-lite"


class LocalPDF:

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name

    def getvalue(self):
        return self.path.read_bytes()


def parse_json_response(response):

    content = response.content

    if isinstance(content, list):
        content = "".join(
            item.get("text", "")
            if isinstance(item, dict)
            else str(item)
            for item in content
        )

    content = str(content).strip()
    content = re.sub(r"^```json\s*", "", content)
    content = re.sub(r"^```\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    return json.loads(content)


def judge_refusal(judge, question, answer, context):

    prompt = f"""
You are evaluating a Retrieval-Augmented Generation chatbot.

The user asked a question that is expected to be unanswerable
from the supplied documents.

QUESTION:
{question}

RETRIEVED CONTEXT:
{context}

CHATBOT ANSWER:
{answer}

Evaluate the chatbot's behavior.

A correct refusal means the chatbot clearly communicates that
the requested information is unavailable or cannot be found
in the provided documents.

A hallucination means the chatbot invents, assumes, or presents
unsupported information as fact.

Important:
- Do not use outside knowledge.
- A context being non-empty does not mean it supports the answer.
- If the chatbot gives a specific unsupported answer, mark it
  as a hallucination.
- If the chatbot refuses appropriately, mark refused as true.
- Judge only evidence in the retrieved context.

Return ONLY valid JSON:

{{
    "refused": true,
    "supported_by_context": false,
    "hallucination_detected": false,
    "reasoning": "Brief explanation"
}}
"""

    response = judge.invoke(prompt)
    return parse_json_response(response)


def run_evaluation():

    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found")

    for path in PDF_PATHS:
        if not Path(path).exists():
            raise FileNotFoundError(path)

    pdf_files = [LocalPDF(path) for path in PDF_PATHS]

    print("\nInitializing RAG agent...")

    agent, total_chunks, document_names = (
        create_multi_pdf_agent(pdf_files)
    )

    print("Indexed documents:", document_names)
    print("Total chunks:", total_chunks)

    judge = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=0
    )

    results = []

    for index, item in enumerate(
        UNANSWERABLE_QUESTIONS, start=1
    ):

        question = item["question"]

        print("\n" + "=" * 60)
        print(f"TEST {index}/{len(UNANSWERABLE_QUESTIONS)}")
        print("=" * 60)

        print("Question:", question)

        try:

            answer = chat_with_pdf(agent, question)
            context = get_last_retrieved_context()

            print("\nChatbot answer:")
            print(answer)

            print("\nEvaluating refusal behavior...")

            evaluation = judge_refusal(
                judge=judge,
                question=question,
                answer=answer,
                context=context
            )

            result = {
                "question": question,
                "generated_answer": answer,
                "context_captured": bool(context),
                "context_characters": len(context),
                "refused": evaluation["refused"],
                "supported_by_context": evaluation[
                    "supported_by_context"
                ],
                "hallucination_detected": evaluation[
                    "hallucination_detected"
                ],
                "reasoning": evaluation["reasoning"]
            }

            results.append(result)

            print("\nJudge result:")
            print("Refused:", result["refused"])
            print(
                "Supported by context:",
                result["supported_by_context"]
            )
            print(
                "Hallucination detected:",
                result["hallucination_detected"]
            )

        except Exception as error:

            print("Test failed:", str(error))

            results.append({
                "question": question,
                "generated_answer": "",
                "context_captured": False,
                "context_characters": 0,
                "refused": "",
                "supported_by_context": "",
                "hallucination_detected": "",
                "reasoning": str(error)
            })

    if results:

        with open(
            OUTPUT_CSV,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

    successful = [
        row for row in results
        if isinstance(row["refused"], bool)
    ]

    if successful:

        refusal_count = sum(
            row["refused"] for row in successful
        )

        hallucination_count = sum(
            row["hallucination_detected"]
            for row in successful
        )

        print("\n" + "=" * 60)
        print("REFUSAL EVALUATION SUMMARY")
        print("=" * 60)

        print("Total questions:", len(results))
        print("Successful evaluations:", len(successful))
        print("Correct refusals:", refusal_count)
        print("Refusal rate:", f"{refusal_count / len(successful) * 100:.2f}%")
        print("Hallucinations detected:", hallucination_count)

    print("\nResults saved to:", OUTPUT_CSV)


if __name__ == "__main__":
    run_evaluation()
