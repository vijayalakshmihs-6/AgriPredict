from google import genai
from fastapi import HTTPException

from app.core.config import settings
from app.schemas.assistant_schema import ChatRequest


def chat_with_farmer(data: ChatRequest) -> str:
    if not settings.gemini_api_key:
        raise HTTPException(status_code=503, detail="The farming assistant is not configured.")

    client = genai.Client(api_key=settings.gemini_api_key)
    history = [{"role": message.role, "parts": [message.text]} for message in data.messages[:-1]]
    chat = client.chats.create(
        model="gemini-1.5-flash",
        history=history,
        config={
            "system_instruction": (
                "You are AgriPredict's farming assistant. Give concise, practical advice "
                "about farming and the AgriPredict platform. Do not invent diagnoses or "
                "chemical dosages; recommend a local agricultural expert for safety-critical cases."
            )
        },
    )
    response = chat.send_message(data.messages[-1].text)
    text = getattr(response, "text", "")
    if not text:
        raise HTTPException(status_code=502, detail="The farming assistant returned an empty response.")
    return text
