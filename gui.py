import numpy as np
import cv2
from tensorflow import keras
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk

# Load model
model = keras.models.load_model("traffic_model.h5")

# Class labels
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

# Function to upload image
def upload_image():

    file_path = filedialog.askopenfilename()

    if file_path:

        image = cv2.imread(file_path)

        img = cv2.resize(image, (30,30))

        img = np.expand_dims(img, axis=0)

        img = img / 255.0

        prediction = model.predict(img)

        class_index = np.argmax(prediction)

        sign_name = classes[class_index]

        result_label.config(text="Result: " + sign_name)

        # Show image
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        img_pil = Image.fromarray(img_rgb)

        img_pil = img_pil.resize((300,300))

        img_tk = ImageTk.PhotoImage(img_pil)

        image_label.config(image=img_tk)

        image_label.image = img_tk

# GUI Window
root = tk.Tk()

root.title("Traffic Sign Recognition")

root.geometry("400x500")

# Upload Button
upload_btn = tk.Button(
    root,
    text="Upload Image",
    command=upload_image,
    font=("Arial",14)
)

upload_btn.pack(pady=20)

# Image Label
image_label = tk.Label(root)

image_label.pack()

# Result Label
result_label = tk.Label(
    root,
    text="Result will appear here",
    font=("Arial",14)
)

result_label.pack(pady=20)

root.mainloop()