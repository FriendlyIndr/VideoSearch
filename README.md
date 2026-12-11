## What does it do?

VideoSearch enables users to search within their own database of indexed YouTube videos and explanations associated with them.

## How does it work?

User enters a link into the ingestion section. The system fetches the YouTube transcripts and stores them in the database as embeddings.
The user can then add their own explanations to the indexed videos. These user-added explanations will also be considered during a search operation.

The embeddings are currently in a pickle file. This reduces the need to run a vector DB in the background.

## Limitations:

- The pickle storage currently being used to store vector embeddings has to be loaded completely into the RAM
  to be used, which does not scale for large datasets.
- Pickle also does not index vectors. So, to find similar vectors, obne must run a linear search, which is slow.
- Pickle also should not be used with untrusted input, as it can create a security vulnerability.

## Possible fixes:

- The linear search problem with pickle: FAISS (Facebook AI Similarity Search) can be used to intoduce indexes. It is a library.
- RAM usage of Pickle: FAISS stores vectors in highly optimized C++ structures. The memory usage is much lower than Python objects.

### Pickle cosine-search architecture:

- Pickle file loaded.
- Python objects in RAM
- For-loop over every chunk and explanation
- Cosine-similarity calculated

Its complexity was O(n) for every search.

### Architecture 2:

- Store vectors in FAISS.
- Store metadata separately (SQLite for now).

#### Advantages:

- FAISS uses optimized nearest-neighbor algorithms instead of linear search with cosine similarity. This is a faster method.

How am I going to migrate the embeddings from the Pickle file (video_embeddigns.pkl) to FAISS?

## Project Structure

- Services: Contain business logic and algorithms.
- Repositories: The data interaction layer.

## Tech Stack:

- Backend: FastAPI
- Frontend: HTML, CSS, JavaScript

## How to use?

- Clone the repository into a folder of your choice by running the following command in your terminal ('git clone https://github.com/FriendlyIndr/VideoSearch.git').
- Allow your system to run scripts: 'Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser'
- Create a virtual environment for the project ('python -m venv .venv')
- Activate the created virtual environment (Windows (PowerShell): '.venv\Scripts\activate.ps1' (Command Prompt): venv\Scripts\activate.bat', macOS/Linux: 'source .venv/bin/activate')
- Install CPU-only PyTorch ('pip install -r requirements-cpu.txt') (If you don't want the GPU libraries installed)
- Install required Python packages ('pip install -r requirements.txt')
- Run the main script ('python main.py')
