from fastapi import APIRouter, Header

from app.core.security import get_farmer_id
from app.schemas.assistant_schema import ChatRequest, ChatResponse
from app.services.assistant_service import chat_with_farmer

router = APIRouter(prefix="/assistant", tags=["Assistant"])


@router.post("/chat", response_model=ChatResponse)
def chat(data: ChatRequest, authorization: str = Header(...)):
    get_farmer_id(authorization)
    return ChatResponse(text=chat_with_farmer(data))
