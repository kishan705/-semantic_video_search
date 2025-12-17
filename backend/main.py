from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import lancedb
import torch
from transformers import AutoProcessor, AutoModel
import os

# --- 1. GLOBAL VARIABLES ---
# We define them here, but load them LATER (in lifespan)
model = None
processor = None
tbl = None
device = "mps" if torch.backends.mps.is_available() else "cpu"

# --- 2. LIFESPAN MANAGER (The Fix for M4 Crash) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    This runs ONE TIME when the server starts.
    It loads the heavy AI model safely.
    """
    print(f"🚀 Server starting on {device.upper()}...")
    
    global model, processor, tbl

    # A. Load Model
    print("⏳ Loading SigLIP Model...")
    model = AutoModel.from_pretrained("google/siglip-so400m-patch14-384").to(device)
    processor = AutoProcessor.from_pretrained("google/siglip-so400m-patch14-384")
    print("✅ Model Ready!")

    # B. Load Database
    try:
        db = lancedb.connect("data/lancedb")
        tbl = db.open_table("video_index")
        print(f"✅ Database Connected. Rows: {len(tbl)}")
    except Exception as e:
        print(f"⚠️ Warning: Database issue: {e}")
        tbl = None

    yield # The server runs here...

    # C. Cleanup (Runs when you stop server)
    print("🛑 Server shutting down...")

# --- 3. APP SETUP ---
app = FastAPI(title="ChronoSearch API", lifespan=lifespan)

# Ensure data folder exists so StaticFiles doesn't crash
os.makedirs("data", exist_ok=True)

# Mount the videos folder (The Kitchen)
app.mount("/videos", StaticFiles(directory="data"), name="videos")

# Enable CORS (The Security Pass)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 4. ROUTES ---

@app.get("/")
def health_check():
    return {"status": "online", "device": device}

@app.get("/search")
def search(query: str, limit: int = 5):
    if tbl is None:
        raise HTTPException(status_code=500, detail="Database not initialized. Run indexer.py first.")
    
    if model is None:
         raise HTTPException(status_code=500, detail="Model failed to load.")

    print(f"🔎 Searching for: '{query}'")

    # A. Text -> Vector
    with torch.no_grad():
        inputs = processor(text=[query], return_tensors="pt", padding="max_length").to(device)
        text_outputs = model.get_text_features(**inputs)
        text_outputs = text_outputs / text_outputs.norm(p=2, dim=-1, keepdim=True)
        query_vector = text_outputs[0].cpu().numpy()

    # B. Search LanceDB
    results = tbl.search(query_vector) \
        .metric("cosine") \
        .limit(limit) \
        .to_pandas()

    # C. Format Response
    matches = []
    for _, row in results.iterrows():
        matches.append({
            "timestamp": row['timestamp'],
            "score": round(1 - row['_distance'], 4),
            "video_name": row['video_name']
        })

    return {"query": query, "results": matches}