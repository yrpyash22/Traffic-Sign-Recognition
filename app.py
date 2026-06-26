from flask import Flask, render_template, Response, request
import numpy as np
import cv2
import os
from tensorflow import keras

app = Flask(__name__)

# Upload folder
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = keras.models.load_model("traffic_model.h5")

# Classes
classes = [
'Speed limit (20km/h)',
'Speed limit (30km/h)',
'Speed limit (50km/h)',
'Speed limit (60km/h)',
'Speed limit (70km/h)',
'Speed limit (80km/h)',
'End of speed limit (80km/h)',
'Speed limit (100km/h)',
'Speed limit (120km/h)',
'No passing',
'No passing for vehicles over 3.5 metric tons',
'Right-of-way at the next intersection',
'Priority road',
'Yield',
'Stop',
'No vehicles',
'Vehicles over 3.5 metric tons prohibited',
'No entry',
'General caution',
'Dangerous curve to the left',
'Dangerous curve to the right',
'Double curve',
'Bumpy road',
'Slippery road',
'Road narrows on the right',
'Road work',
'Traffic signals',
'Pedestrians',
'Children crossing',
'Bicycles crossing',
'Beware of ice/snow',
'Wild animals crossing',
'End of all speed and passing limits',
'Turn right ahead',
'Turn left ahead',
'Ahead only',
'Go straight or right',
'Go straight or left',
'Keep right',
'Keep left',
'Roundabout mandatory',
'End of no passing',
'End of no passing by vehicles over 3.5 metric tons'
]

# =========================
# PREPROCESS
# =========================

def preprocess(img):
    img = cv2.resize(img, (30, 30))
    img = img.astype('float32')
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img


# =========================
# CAMERA STREAM
# =========================

def gen_frames():

    cap = cv2.VideoCapture(0)

    while True:

        success, frame = cap.read()

        if not success:
            break

        # Predict
        img = preprocess(frame)

        prediction = model.predict(img)

        class_index = np.argmax(prediction)

        label = classes[class_index]

        # Show label on frame
        cv2.putText(
            frame,
            label,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )


# =========================
# HOME
# =========================

@app.route('/')
def index():
    return render_template(
        'index.html',
        prediction=None,
        filename=None
    )


# =========================
# CAMERA ROUTE
# =========================

@app.route('/video')
def video():
    return Response(
        gen_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


# =========================
# UPLOAD IMAGE
# =========================

@app.route('/upload', methods=['POST'])
def upload():

    file = request.files['file']

    if file.filename == '':
        return render_template(
            'index.html',
            prediction="No file selected"
        )

    # Save file
    filepath = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    # Read image
    image = cv2.imread(filepath)

    # Predict
    img = preprocess(image)

    prediction = model.predict(img)

    class_index = np.argmax(prediction)

    sign_name = classes[class_index]

    print("Prediction:", sign_name)

    return render_template(
        'index.html',
        prediction=sign_name,
        filename=file.filename
    )


# =========================
# RUN
# =========================

if __name__ == "__main__":
    app.run(debug=True)