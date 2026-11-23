from flask import Flask, request
import cv2
import numpy as np
import os

app = Flask(__name__)
SAVE_DIR = "/workspace/visual_assistive-system/captured_frames"
os.makedirs(SAVE_DIR, exist_ok=True)
frame_count = 0

@app.route('/frame', methods=['POST'])
def receive_frame():
    global frame_count
    file = request.files['frame']
    npimg = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    filepath = os.path.join(SAVE_DIR, "latest_frame.jpg")
    cv2.imwrite(filepath, frame)
    frame_count += 1

    return {"status": "ok", "frame_count": frame_count, "shape": list(frame.shape)}

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
