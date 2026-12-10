
from google import genai
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=api_key)


def chat_with_gemini(question, history=None):

    conversation = []

    if history:
        for message in history:
            conversation.append(
                f"{message['role']}: {message['content']}"
            )

    conversation.append(f"user: {question}")

    prompt = "\n".join(conversation)

    response = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt
    )

    return response.output_text
