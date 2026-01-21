import os
from dotenv import load_dotenv
from fastapi import FastAPI, Depends
from pydantic import BaseModel
from .ai.openai import OpenAIProvider
from .auth.throttling import apply_rate_limit
from .auth.dependencies import get_user_identifier

# Load environment variables from .env file
load_dotenv()

# App Initialization
app = FastAPI()


# Load system prompt
def load_system_prompt():
    try:
        with open("src/prompts/system_prompt.md", "r") as file:
            return file.read()
    except FileNotFoundError:
        return None


system_prompt = load_system_prompt()
# Initialize AI Provider
api_key = os.getenv(
    "OPENAI_API_KEY")
if not api_key:
    raise ValueError(
        "API key not found. Please set the OPENAI_API_KEY environment variable.")

ai_platform = OpenAIProvider(api_key=api_key, system_prompt=system_prompt)


@app.get("/")
async def root():
    return {"message": "Welcome to the FastAPI OpenAI application!"}


class ChatRequest(BaseModel):
    prompt: str


class ChatResponse(BaseModel):
    response: str


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, user_id: str = Depends(get_user_identifier)):
    apply_rate_limit(user_id)
    response_text = ai_platform.chat(request.prompt)
    return ChatResponse(response=response_text)
