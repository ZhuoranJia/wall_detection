from flask import Flask, request, send_from_directory, render_template
from ultralytics import YOLO
import os
import cv2
import uuid

#
app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

model = YOLO("C:/Users/SID-DRW/OneDrive - Delft University of Technology/Desktop/gzpi/wall_detection/runs/train/defect_yolov8n/weights/best.pt")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    file = request.files['file']
    filename = str(uuid.uuid4()) + "_" + file.filename
    input_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(input_path)

    if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
        results = model.predict(source=input_path, save=True, conf=0.3, project=RESULT_FOLDER, name="img_predict", exist_ok=True)
        output_file = os.path.join(RESULT_FOLDER, "img_predict", filename)
        return send_from_directory(os.path.join(RESULT_FOLDER, "img_predict"), filename)
    elif filename.lower().endswith(('.mp4', '.avi')):
        cap = cv2.VideoCapture(input_path)
        width = int(cap.get(3))
        height = int(cap.get(4))
        fps = cap.get(5)
        out_path = os.path.join(RESULT_FOLDER, filename)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break
            result = model.predict(frame, conf=0.3)
            annotated = result[0].plot()
            out.write(annotated)

        cap.release()
        out.release()
        return send_from_directory(RESULT_FOLDER, filename)
    else:
        return "Unsupported file type"

if __name__ == '__main__':
    app.run(debug=True)
    