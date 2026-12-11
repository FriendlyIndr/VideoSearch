from pathlib import Path
import pickle

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"



VIDEOS_JSON = DATA_DIR / "videos.json"
EMBEDDINGS_PKL = DATA_DIR / "video_embeddings.pkl"

def initialize_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not VIDEOS_JSON.exists():
        VIDEOS_JSON.write_text("[]", encoding="utf-8")

    if not EMBEDDINGS_PKL.exists() or EMBEDDINGS_PKL.stat().st_size == 0:
        with open(EMBEDDINGS_PKL, "wb") as f:
            pickle.dump([], f)

def load_videos():
    initialize_data()
    
    with open(EMBEDDINGS_PKL, "rb") as f:
        return pickle.load(f)

def save_videos(videos):
    with open(EMBEDDINGS_PKL, "wb") as f:
        pickle.dump(videos, f)