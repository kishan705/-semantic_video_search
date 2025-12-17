import torch
from transformers import AutoProcessor, AutoModel
from PIL import Image

# --- CONFIG ---
TEST_IMAGE = "data/frames/frame_5.jpg" # The one with the car
# We test the "Right" answer vs "Wrong" answers
QUERIES = [
    "a red car",           # The Target
    "traffic",             # General
    "a forest",            # Wrong
    "a sandwich",          # Wrong
    "a person swimming"    # Wrong
]

# --- LOAD MODEL ---
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModel.from_pretrained("google/siglip-so400m-patch14-384").to(device)
processor = AutoProcessor.from_pretrained("google/siglip-so400m-patch14-384")

# --- RUN INFERENCE ---
image = Image.open(TEST_IMAGE)

with torch.no_grad():
    inputs = processor(text=QUERIES, images=image, return_tensors="pt", padding="max_length").to(device)
    outputs = model(**inputs)
    
    # Get probabilities
    probs = torch.sigmoid(outputs.logits_per_image)[0]

print(f"\n📸 Image: {TEST_IMAGE}")
print("📊 Relative Ranking:")
print("-" * 30)

# Print sorted results
results = sorted(zip(QUERIES, probs), key=lambda x: x[1], reverse=True)

for text, score in results:
    percentage = score.item() * 100
    # Add a visual bar for clarity
    bar = "█" * int(percentage * 2) 
    print(f"{text:<20} : {percentage:.2f}%  {bar}")