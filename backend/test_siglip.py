from transformers import AutoProcessor, AutoModel
from PIL import Image
import torch
import requests

# --- 1. SETUP: Detect M4 GPU ---
# We check if 'mps' (Apple Silicon GPU) is available.
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"🚀 Device detected: {device.upper()}")

# --- 2. LOAD MODEL ---
# We load Google's SigLIP. 
# .to(device) moves the massive math weights onto the GPU memory.
print("⏳ Loading SigLIP model (this happens only once)...")
model = AutoModel.from_pretrained("google/siglip-so400m-patch14-384").to(device)
processor = AutoProcessor.from_pretrained("google/siglip-so400m-patch14-384")
print("✅ Model loaded!")

# --- 3. PREPARE DATA ---
# Let's download a sample image (Two Cats)
url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

# These are the queries we want to test against the image
texts = ["a photo of two cats", "a photo of a dog", "a fast red car"]

print(f"\n📸 Image loaded. Testing against queries: {texts}")

# --- 4. PRE-PROCESSING ---
# The processor turns the raw pixels and raw text into numbers (tensors).
# padding="max_length" ensures all text vectors are the same length.
inputs = processor(text=texts, images=image, return_tensors="pt", padding="max_length").to(device)

# --- 5. INFERENCE (The 'Thinking' Part) ---
# torch.no_grad() tells PyTorch: "Don't memorize this for training." 
# This saves huge amounts of RAM.
with torch.no_grad():
    outputs = model(**inputs)

# --- 6. POST-PROCESSING ---
# Get the "Logits" (raw scores)
logits_per_image = outputs.logits_per_image

# CRITICAL DIFFERENCE: SigLIP uses Sigmoid, not Softmax.
probs = torch.sigmoid(logits_per_image) 

# --- 7. RESULTS ---
print("\n📊 Similarity Scores:")
for text, prob in zip(texts, probs[0]):
    # prob.item() converts the GPU tensor back to a standard Python float
    print(f"{text:<20}: {prob.item():.4f} ({prob.item()*100:.1f}%)")