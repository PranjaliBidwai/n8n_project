from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
import os
from pydantic import BaseModel
from typing import List, Optional
import asyncio
from ollama import Client

app = FastAPI()
FOLDER_PATH = "C:/Users/i40013850/Documents/n8n_data"
client = Client()

@app.get("/get-json/{filename}")
def get_json(filename: str):
    file_path = os.path.join(FOLDER_PATH, filename)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="application/json")
    return {"error": "File not found"}


# --- Pydantic models ---
class PayloadItem(BaseModel):
    key: str
    language: Optional[str] = None
    translation: Optional[str] = None
    level3: Optional[str] = None
    prompt: str

class Envelope(BaseModel):
    items: PayloadItem

# --- Helper: generate completion for a single item ---
async def generate_single(data: PayloadItem):
    # Run in a thread since Ollama client is blocking
    loop = asyncio.get_event_loop()
    resp = await loop.run_in_executor(
        None,
        lambda: client.chat(
            model="llama3.1",
            messages=[{"role": "user", "content": data.prompt}]
        )
    )
    return {
        "key": data.key,
        "language": data.language,
        "translation": data.translation,
        "level3": data.level3,
        "prompt": data.prompt,
        "completion": resp.message.content
    }

# --- FastAPI endpoint ---
@app.post("/generate")
async def generate_text(req: List[Envelope]):
    # Extract items
    items = [env.items for env in req]
    # Process all items received (they are already batched)
    results = await asyncio.gather(*(generate_single(item) for item in items))
    return {"results": results}