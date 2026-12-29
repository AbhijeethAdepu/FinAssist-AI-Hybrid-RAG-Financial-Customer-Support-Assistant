from functools import lru_cache

from google import genai
from google.genai import types

from app.core.config import settings
from app.generation.prompts import (
    SYSTEM_INSTRUCTION,
    build_contextualization_prompt,
    build_generation_prompt,
)


@lru_cache(maxsize=1)
def get_gemini_client():
    if not settings.gemini_api_key:
        raise RuntimeError("Gemini API key is not configured.")

    return genai.Client(api_key=settings.gemini_api_key)


def contextualize_question(
    question: str,
    conversation_history: list[dict[str, str]],
) -> str:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not conversation_history:
        return question.strip()

    client = get_gemini_client()

    prompt = build_contextualization_prompt(
        question=question,
        conversation_history=conversation_history,
    )

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=200,
        ),
    )

    contextualized = response.text

    if not contextualized or not contextualized.strip():
        return question.strip()

    return contextualized.strip()

def generate_answer(question: str, context: str) -> str:
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not context or not context.strip():
        raise ValueError("Retrieved context cannot be empty.")

    client = get_gemini_client()

    prompt = build_generation_prompt(
        question=question,
        context=context,
    )

    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.1,
            max_output_tokens=1000,
        ),
    )
    answer=response.text

    if not answer or not answer.strip():
        raise RuntimeError("Gemini returned an empty response.")

    return answer.strip()
