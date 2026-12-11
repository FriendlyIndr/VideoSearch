import numpy as np
from repositories.video_repository import load_videos
from scripts import embeddings

videos = load_videos()

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def keyword_score(query, text):
    query_words = set(query.lower().split())
    text_words = set(text.lower().split())

    overlap = query_words.intersection(text_words)
    return len(overlap) / len(query_words) # simple ratio

def search(query: str, top_k: int = 5):
    query_embedding = embeddings.get_embedding(query)

    results = []
    for video in videos:
        # Search transcript chunks
        for chunk in video.get("chunks", []):
            score = cosine_similarity(query_embedding, chunk["embedding"])
            results.append({
                "score": score, 
                "video_id": video["video_id"],
                "text": chunk["text"],
                "type": "transcript",
                "url": f"https://www.youtube.com/watch?v={video['video_id']}",
            })

        # Search explanations
        for exp in video.get("explanations", []):
            semantic_score = cosine_similarity(query_embedding, exp["embedding"])
            keyword_boost = keyword_score(query, exp["text"])

            final_score = semantic_score + 0.3 * keyword_boost # tune 0.3

            results.append({
                "score": final_score,
                "video_id": video["video_id"],
                "text": exp["text"],
                "type": "explanation",
                "url": f"https://www.youtube.com/watch?v={video['video_id']}",
            })

    results = sorted(results, key=lambda x: x["score"], reverse=True)

    return results[:top_k]