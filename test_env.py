import torch
import lancedb
import cv2
import ffmpeg

print("--- Environment Check ---")

# 1. Check PyTorch & M4 GPU
if torch.backends.mps.is_available():
    print("✅ Success: Apple M4 GPU (MPS) is detected!")
    x = torch.ones(1, device="mps")
    print(f"   Tensor device: {x.device}")
else:
    print("❌ Error: MPS not found. You are running on CPU (Slow).")

# 2. Check LanceDB
print(f"✅ LanceDB version: {lancedb.__version__}")

# 3. Check FFmpeg
try:
    ffmpeg.probe('non_existent_file.mp4')
except ffmpeg.Error as e:
    # We expect an error because the file doesn't exist, 
    # but if we get here, it means the 'ffmpeg' command was found.
    print("✅ FFmpeg is installed and linked correctly.")
except FileNotFoundError:
    print("❌ Error: FFmpeg binary not found. Did you run 'brew install ffmpeg'?")

print("--- Ready to Build ---")