import lancedb
import torch
from transformers import AutoProcessor, AutoModel

# --- CONFIGURATION ---
DB_PATH = "data/lancedb"
QUERY = "a red car " # <--- Change this to test different things

# --- 1. LOAD THE BRAIN (Again) ---
# We need the model to translate the Text Query into Numbers.
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🚀 Loading SigLIP on {device.upper()}...")

model = AutoModel.from_pretrained("google/siglip-so400m-patch14-384").to(device)
processor = AutoProcessor.from_pretrained("google/siglip-so400m-patch14-384")

# --- 2. CONNECT TO DB ---
db = lancedb.connect(DB_PATH)
tbl = db.open_table("video_index")

# --- 3. THE SEARCH LOGIC ---
print(f"🔎 Searching for: '{QUERY}'")

# A. Convert Text -> Vector
with torch.no_grad():
    inputs = processor(text=[QUERY], return_tensors="pt", padding="max_length").to(device)
    text_outputs = model.get_text_features(**inputs)
    # Normalize (CRITICAL: LanceDB expects normalized vectors for Cosine search)
    text_outputs = text_outputs / text_outputs.norm(p=2, dim=-1, keepdim=True)
    query_vector = text_outputs[0].cpu().numpy()

# B. Search the Database
# .search() does the heavy lifting: 
# It finds the vectors closest to 'query_vector' and returns the top 5.
results = tbl.search(query_vector) \
    .metric("cosine") \
    .limit(5) \
    .to_pandas()

# --- 4. DISPLAY RESULTS ---
print("\n🎯 Top Matches:")
# We iterate through the results to show them clearly
for index, row in results.iterrows():
    score = 1 - row['_distance'] # LanceDB returns 'distance' (0 is same), we want 'similarity' (1 is same)
    timestamp = row['timestamp']
    print(f"   Timestamp: {timestamp}s | Similarity: {score:.4f}")