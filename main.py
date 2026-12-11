from dotenv import load_dotenv
import os
load_dotenv()
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import numpy as np
import pickle
import json
from pydantic import BaseModel
from urllib.parse import urlparse, parse_qs
import uuid
from groq import Groq, AuthenticationError, APIError
from services.search_service import cosine_similarity, keyword_score, search
from repositories.video_repository import load_videos, save_videos

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

def generate_answer(query: str, retrieved_results: list):

    if not client:
        return None

    context_parts = []

    for r in retrieved_results:
        context_parts.append(
            f"""
TYPE: {r['type']}
VIDEO: {r['video_id']}
CONTENT: 
{r['text'][:500]}
            """
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
You are an AI assistant that answers questions using the provided YouTube transcript chunks and
explanations.

Use ONLY the provided context.

Try to provide something from each piece of text here. 

IMPORTANT:
- Always answer in Roman script only.
- Never use Devanagari characters.
- If Hindi words are needed, write them using English letters.
- Example:
  Correct: "namaste ka matlab greeting hota hai"
  Wrong: "नमस्ते का मतलब greeting होता है"

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
        """

    try:
        completion = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You answer questions from retrieved YouTube knowledge."
                        "Always respond in Roman script only. "
                        "Never use Devanagari characters."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,
            max_tokens=500,
        )

        return completion.choices[0].message.content
    
    except AuthenticationError:
        print("Invalid Groq API key.")
        return None

    except APIError as e:
        print(f"Groq API error: {e}")
        return None


print("Starting app...")
from scripts.add_video import get_title
from scripts.transcripts import get_transcript
from scripts import embeddings
print("Embeddings imported")

app = FastAPI(title="Video Search API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

videos = load_videos()

class IngestRequest(BaseModel):
    url: str

def extract_video_id(url: str):
    parsed_url = urlparse(url)

    if parsed_url.hostname in ["www.youtube.com", "youtube.com"]:
        if parsed_url.path == "/watch":
            return parse_qs(parsed_url.query).get("v", [None])[0]
        
        if parsed_url.path.startswith("/shorts/"):
            return parsed_url.path.split("/shorts/")[1]
    
    return None

class APIKeyRequest(BaseModel):
    api_key: str

@app.post("/settings/groq")
def configure_groq(request: APIKeyRequest):
    global client
    client = Groq(api_key=request.api_key)
    return {"message": "Groq API key configured successfully."}

@app.post("/ingest")
def ingest_endpoint(body: IngestRequest):
    # Extract video id from url
    video_id = extract_video_id(body.url)

    if not video_id:
        return {"error": "Invalid YouTube URL"}, 400
    
    #Check for duplicates in the in-memory list
    existing_ids = {v["video_id"] for v in videos}
    if video_id in existing_ids:
        return {"error": "Video already ingested", "video_id": video_id}
    
    # Build the video entry
    new_video = {
        "video_id": video_id,
        "title": get_title(video_id),  # reuse your existing helper
    }

    # Fetch transcript
    result = get_transcript(video_id)  # reuse your existing helper
    new_video["transcript"] = result["text"]
    new_video["transcript_status"] = result["status"]

    # Generate embeddings if transcript is available
    if result["text"]:
        chunks = embeddings.chunk_text(result["text"])
        new_video["chunks"] = []
        for chunk in chunks:
            embedding = embeddings.get_embedding(chunk)
            new_video["chunks"].append({
                "text": chunk,
                "embedding": embedding.tolist(),
            })
    else:
        new_video["chunks"] = []

    # Persist to both files
    videos.append(new_video)

    with open("data/videos.json", "r+", encoding="utf-8") as f:
        existing = json.load(f)
        existing.append({k: v for k, v in new_video.items() if k != "chunks"})
        f.seek(0)
        json.dump(existing, f, indent=2, ensure_ascii=False)

    save_videos(videos)

    return {
        "video_id": video_id,
        "title": new_video["title"],
        "transcript_status": new_video["transcript_status"],
        "chunks_generated": len(new_video["chunks"]),
    }

class AddExplanationRequest(BaseModel):
    video_id: str
    text: str

@app.post("/add_explanation")
def add_explanation(body: AddExplanationRequest):
    #Find video
    video = next((v for v in videos if v["video_id"] == body.video_id), None)

    if not video:
        return {"error": "Video not found"}, 404

    #Generate embedding
    embedding = embeddings.get_embedding(body.text)

    #Initialize explanations if not present
    if "explanations" not in video:
        video["explanations"] = []

    explanation_id = str(uuid.uuid4())

    #Add explanation
    video["explanations"].append({
        "id": explanation_id,
        "text": body.text,
        "embedding": embedding.tolist(),
    })

    #Persist the explanation
    save_videos(videos)

    return {
        "message": "Explanation added successfully",
        "id": explanation_id
    }

class EditExplanationRequest(BaseModel):
    video_id: str
    explanation_id: str
    new_text: str

@app.post("/edit_explanation")
def edit_explanation(body: EditExplanationRequest):
    video = next((v for v in videos if v["video_id"] == body.video_id), None)

    if not video:
        return {"error": "Video not found"}, 404

    for exp in video.get("explanations", []):
        if exp["id"] == body.explanation_id:
            exp["text"] = body.new_text
            exp["embedding"] = embeddings.get_embedding(body.new_text).tolist()

            save_videos(videos)  # Persist the updated data

            return {"message": "Explanation updated"}
        
    return {"error": "Explanation not found"}, 404

class DeleteExplanationRequest(BaseModel):
    video_id: str
    explanation_id: str

@app.post("/delete_explanation")
def delete_explanation(body: DeleteExplanationRequest):
    # Find video
    video = next((v for v in videos if v["video_id"] == body.video_id), None)

    if not video:
        return {"error": "Video not found"}, 404
    
    explanations = video.get("explanations", [])

    # Find explanation index
    explanation_index = next(
        (
            i for i, exp in enumerate(explanations)
            if exp["id"] == body.explanation_id
        ),
        None
    )

    if explanation_index is None:
        return {"error": "Explanation not founc"}, 404
    
    # Remove explanation
    deleted_explanation = explanations.pop(explanation_index)

    # Persist updated data
    save_videos(videos)

    return {
        "message": "Explanation deleted successfully",
        "deleted_id": deleted_explanation["id"]
    }


@app.get("/videos")
def list_videos():
    return [
        {
            "video_id": v["video_id"], 
            "title": v.get("title", ""),
            "explanations": v.get("explanations", [])
        } for v in videos
    ]

@app.get("/search")
def search_endpoint(
    q: str = Query(..., description="Search query"),
    top_k: int = Query(5, ge=1, le=20, description="Number of results"),
):
    results = search(q, top_k)

    answer = generate_answer(q, results)

    return {
        "query": q,
        "answer": answer,
        "ai_enabled": client is not None,
        "results": results
    }

@app.get("/", response_class=HTMLResponse)
def index():
    with open("index.html") as f:
        return f.read()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)