import cv2
import os

# CONFIGURATION
VIDEO_PATH = "data/sample.mp4"
OUTPUT_FOLDER = "data/frames"

def extract_frames():
    # 1. Create output folder if missing
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)
        print(f"Created folder: {OUTPUT_FOLDER}")
    
    # 2. Open Video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Error: Could not open video.")
        return

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Processing video at {original_fps} FPS...")
    
    frame_count = 0
    saved_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break # End of video
        
        # Calculate current timestamp
        current_time_sec = frame_count / original_fps
        
        # Target: 1 Frame Per Second (1.0, 2.0, 3.0...)
        # We check if the current frame is the closest one to the integer second
        if int(current_time_sec) > saved_count:
             # This logic ensures we save roughly 1 frame per second
            pass
        
        # Simpler Logic: Just save exactly on the integer second mark
        # (This handles the 4K resize efficiently)
        if frame_count % int(original_fps) == 0:
            
            # --- THE 4K FIX START ---
            height, width = frame.shape[:2]
            new_width = 640
            new_height = int(height * (new_width / width)) # Keep aspect ratio
            resized_frame = cv2.resize(frame, (new_width, new_height))
            # --- THE 4K FIX END ---

            # Save the file
            filename = f"frame_{int(current_time_sec):04d}.jpg"
            filepath = os.path.join(OUTPUT_FOLDER, filename)
            cv2.imwrite(filepath, resized_frame)
            
            print(f"Saved {filename} (Resized to {new_width}x{new_height})")
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"🎉 Done! Extracted {saved_count} frames.")

if __name__ == "__main__":
    extract_frames()