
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

from answer_evaluation_dataset import ANSWER_EVALUATION_DATASET


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

PDF_PATHS = [
    r"C:\Users\PRAVEEN\Downloads\pwc.pdf",
    r"C:\Users\PRAVEEN\Downloads\PwC_Specialist_RC_Job_Description.pdf"
]

OUTPUT_CSV = "rag_answer_evaluation.csv"

MODEL_NAME = "gemini-3.5-flash-lite"


# --------------------------------------------------
# PDF WRAPPER
# --------------------------------------------------

class LocalPDF:

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name

    def getvalue(self):
        return self.path.read_bytes()


# --------------------------------------------------
# JSON PARSER
# --------------------------------------------------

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

    # Remove Markdown JSON fences if present
    content = re.sub(r"^```json\s*", "", content)
    content = re.sub(r"^```\s*", "", content)
    content = re.sub(r"\s*```$", "", content)

    return json.loads(content)


# --------------------------------------------------
# LLM-AS-A-JUDGE
# --------------------------------------------------

def evaluate_answer(judge, question, expected_answer,
                    key_facts, generated_answer, retrieved_context):

    prompt = f"""
You are an expert evaluator for a Retrieval-Augmented Generation system.

Evaluate the generated answer using ONLY the information provided below.

QUESTION:
{question}

EXPECTED ANSWER:
{expected_answer}

EXPECTED KEY FACTS:
{json.dumps(key_facts, ensure_ascii=False)}

ACTUAL RETRIEVED CONTEXT:
{retrieved_context}

GENERATED ANSWER:
{generated_answer}

Evaluate these four dimensions independently.

1. correctness_score:
   Score from 1 to 5.
   Does the answer correctly address the expected answer and key facts?

2. faithfulness_score:
   Score from 1 to 5.
   Are the factual claims in the answer supported by the retrieved context?

3. relevance_score:
   Score from 1 to 5.
   Does the answer directly and clearly answer the question?

4. hallucination_score:
   Score from 1 to 5.
   Higher means MORE unsupported or invented claims.
   1 = no unsupported claims.
   5 = many unsupported claims.

Scoring guide:
5 = Excellent
4 = Good
3 = Partially correct
2 = Poor
1 = Completely incorrect

Important:
- Do not assume the expected answer is supported by the retrieved context.
- Do not reward an answer for including facts absent from the context.
- If the context is insufficient, identify that limitation.
- Do not treat a negative CrossEncoder score as a confidence score.
- Evaluate only the generated answer, not the retrieval debug logs.

Return ONLY valid JSON in this exact structure:

{{
    "correctness_score": 1,
    "faithfulness_score": 1,
    "relevance_score": 1,
    "hallucination_score": 1,
    "reasoning": "Brief explanation",
    "unsupported_claims": [],
    "missing_facts": []
}}
"""

    response = judge.invoke(prompt)

    return parse_json_response(response)


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def run_evaluation():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env")

    for pdf_path in PDF_PATHS:
        if not Path(pdf_path).exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

    print("\nInitializing RAG agent...")

    pdf_files = [
        LocalPDF(path)
        for path in PDF_PATHS
    ]

    agent, total_chunks, document_names = (
        create_multi_pdf_agent(pdf_files)
    )

    print("\nIndexed documents:", document_names)
    print("Total chunks:", total_chunks)

    print("\nInitializing Gemini evaluator...")

    judge = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=api_key,
        temperature=0
    )

    results = []

    for index, item in enumerate(
        ANSWER_EVALUATION_DATASET, start=1
    ):

        question = item["question"]

        print("\n" + "=" * 60)
        print(f"QUESTION {index}/{len(ANSWER_EVALUATION_DATASET)}")
        print("=" * 60)

        print("Question:", question)

        try:

            # Generate answer using the actual RAG system
            generated_answer = chat_with_pdf(agent, question)

            # Capture the actual context used by the tool
            retrieved_context = get_last_retrieved_context()

            if not retrieved_context:
                print("WARNING: No retrieved context captured.")

            print("\nGenerated answer:")
            print(generated_answer)

            print("\nEvaluating answer with Gemini...")

            evaluation = evaluate_answer(
                judge=judge,
                question=question,
                expected_answer=item["expected_answer"],
                key_facts=item["key_facts"],
                generated_answer=generated_answer,
                retrieved_context=retrieved_context
            )

            result = {
                "question": question,
                "expected_answer": item["expected_answer"],
                "generated_answer": generated_answer,
                "context_captured": bool(retrieved_context),
                "context_characters": len(retrieved_context),
                "correctness_score": evaluation["correctness_score"],
                "faithfulness_score": evaluation["faithfulness_score"],
                "relevance_score": evaluation["relevance_score"],
                "hallucination_score": evaluation["hallucination_score"],
                "reasoning": evaluation["reasoning"],
                "unsupported_claims": json.dumps(
                    evaluation["unsupported_claims"],
                    ensure_ascii=False
                ),
                "missing_facts": json.dumps(
                    evaluation["missing_facts"],
                    ensure_ascii=False
                )
            }

            results.append(result)

            print("\nEvaluation scores:")
            print("Correctness:", result["correctness_score"], "/ 5")
            print("Faithfulness:", result["faithfulness_score"], "/ 5")
            print("Relevance:", result["relevance_score"], "/ 5")
            print("Hallucination:", result["hallucination_score"], "/ 5")

        except Exception as error:

            print("\nEvaluation failed:", str(error))

            results.append({
                "question": question,
                "expected_answer": item["expected_answer"],
                "generated_answer": "",
                "context_captured": False,
                "context_characters": 0,
                "correctness_score": "",
                "faithfulness_score": "",
                "relevance_score": "",
                "hallucination_score": "",
                "reasoning": str(error),
                "unsupported_claims": "",
                "missing_facts": ""
            })

    # Save results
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

    # Calculate average scores from successful evaluations
    successful = [
        row for row in results
        if row["correctness_score"] != ""
    ]

    print("\n" + "=" * 60)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 60)

    print("Total questions:", len(results))
    print("Successful evaluations:", len(successful))

    if successful:

        score_fields = [
            "correctness_score",
            "faithfulness_score",
            "relevance_score",
            "hallucination_score"
        ]

        for field in score_fields:

            average = sum(
                float(row[field])
                for row in successful
            ) / len(successful)

            print(f"{field}: {average:.2f} / 5")

    print("\nResults saved to:", OUTPUT_CSV)


if __name__ == "__main__":
    run_evaluation()
