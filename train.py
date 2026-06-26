import numpy as np
import cv2
import pandas as pd
from tensorflow import keras

# Load model
model = keras.models.load_model("traffic_model.h5")

# Load labels
labels = pd.read_csv("labels.csv")

# Load image
img_path = "test.jpg"

image = cv2.imread(img_path)

image = cv2.resize(image, (30,30))

image = np.expand_dims(image, axis=0)

image = image / 255.0

# Predict
prediction = model.predict(image)

class_index = np.argmax(prediction)

# Print class
print("Predicted Class:", class_index)

# Get sign name safely
sign_name = labels.loc[
    labels["ClassId"] == class_index,
    "Name"
].values[0]

print("Traffic Sign Name:", sign_name)