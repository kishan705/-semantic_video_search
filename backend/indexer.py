import os
import lancedb
import torch
import pyarrow as pa  #act as a translator between lancedb understand the data of py sending to it
from PIL import Image #act as a decoder 
from transformers import AutoProcessor, AutoModel

#/ AutoModel: Downloads the brain (the neural network).
# AutoProcessor: Downloads the instructions on 
# how to prepare images for that specific brain \
# (resizing, cropping, normalizing colors).



# --- CONFIGURATION ---
FRAMES_FOLDER = "data/frames"
DB_PATH = "data/lancedb"

# --- 1. LOAD THE BRAIN (SigLIP) ---
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🚀 Loading Model on {device.upper()}...")

model = AutoModel.from_pretrained("google/siglip-so400m-patch14-384").to(device)
processor = AutoProcessor.from_pretrained("google/siglip-so400m-patch14-384")

# --- 2. PREPARE THE DATABASE ---
print("📂 Setting up LanceDB...")
db = lancedb.connect(DB_PATH)

# We use 1152 dimensions (SigLIP so400m specific)
schema = pa.schema([
    pa.field("vector", pa.list_(pa.float32(), 1152)),
    pa.field("video_name", pa.string()),
    pa.field("timestamp", pa.float64()),
    pa.field("metadata", pa.string()),
])

# mode="overwrite" means we start fresh every time we run this script
tbl = db.create_table("video_index", schema=schema, mode="overwrite")

# --- 3. THE LOOP (Frame -> Embedding -> List) ---
print(f"📸 Scanning frames in '{FRAMES_FOLDER}'...")

# Get list of files and sort them (frame_0, frame_1, frame_2...)
files = [f for f in os.listdir(FRAMES_FOLDER) if f.endswith(".jpg")]
# Sort by the number in the filename so they process in order
files.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))

buffer = [] # This is the "Python List" you asked for

for file in files:
    # A. Extract Timestamp from filename ("frame_12.jpg" -> 12.0)
    timestamp = float(file.split("_")[1].split(".")[0])
    
    # B. Load Image
    path = os.path.join(FRAMES_FOLDER, file)
    image = Image.open(path)
    
    # C. Generate Embedding (The AI Part)
    with torch.no_grad():
        # Move image to GPU
        inputs = processor(images=image, return_tensors="pt").to(device)
        # Get the vector
        outputs = model.get_image_features(**inputs)
        # Normalize (Crucial for search accuracy!)
        outputs = outputs / outputs.norm(p=2, dim=-1, keepdim=True)
        # Convert GPU Tensor -> Python List
        vector = outputs[0].cpu().tolist()
        
    # D. Append to List (Batching)
    buffer.append({
        "vector": vector,
        "video_name": "sample.mp4", # Hardcoded for this test
        "timestamp": timestamp,
        "metadata": f"Frame at {timestamp}s"
    })
    
    print(f"✅ Indexed {file} (Vector size: {len(vector)})")

# --- 4. SAVE TO DISK ---
if buffer:
    print(f"💾 dumping {len(buffer)} vectors to LanceDB...")
    tbl.add(buffer)
    print("🎉 Done! Data is safely stored.")
else:
    print("⚠️ No frames found. Did you run 'extract_frames.py'?")