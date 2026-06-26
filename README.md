# 🚦 Traffic Sign Recognition System

An AI-powered Deep Learning system that recognizes 43 different types of traffic signs with high accuracy. This project is built using **Convolutional Neural Networks (CNN)** on the famous **GTSRB (German Traffic Sign Recognition Benchmark)** dataset.

To provide maximum flexibility, the project offers **3 distinct User Interfaces** running on the same trained model (`traffic_model.h5`).

---

## 🚀 Key Features
* **🌐 Web Application:** A clean Flask-based web app where users can upload any traffic sign image and get instant predictions.
* **📷 Real-Time Camera Streaming:** Live video streaming inside the web browser that detects traffic signs in real-time via webcam.
* **🖥️ Desktop GUI Application:** A standalone Windows desktop software interface built using Tkinter for quick offline testing.
* **🌙 Smart UI Elements:** Fully responsive frontend design with a smooth **Dark Mode / Light Mode** toggle.

---

## 🛠️ Tech Stack & Libraries Used
* **AI/ML Core:** TensorFlow, Keras, NumPy, Pandas
* **Computer Vision:** OpenCV (cv2)
* **Backend Web Server:** Flask
* **Desktop Interface:** Tkinter, Pillow (PIL)
* **Frontend UI:** HTML5, CSS3 (Custom variables), JavaScript (Fetch API / DOM)

---

## 📂 Project Directory Structure & File Working

Here is how the project files are organized and what each file does:

* **`app.py`** - The core Flask web server. It maps the routes (`/` for home, `/upload` for images, and `/video` for live streaming) and connects the UI with the AI model.
* **`camera.py`** - A standalone script to open a direct OpenCV webcam window with live text predictions overlayed on the screen.
* **`gui.py`** - A Tkinter-based desktop application that provides a classic software popup window to upload and test images.
* **`traffic_model.h5`** - The trained CNN model containing the mathematical weights and architecture used for predicting the signs.
* **`labels.csv`** - Maps the numerical class outputs (0 to 42) from the model to actual human-readable names (e.g., "Stop", "Speed Limit 50").
* **`templates/index.html`** - The visual structure of the web application.
* **`static/style.css`** - Contains styling, animations, responsiveness, and dark-mode themes.
* **`static/script.js`** - Manages frontend actions like turning on/off the live camera stream and image previews.
* **`requirements.txt`** - List of all Python dependencies required to run the project.

---

## 🔧 Full Installation & Setup Guide

Follow these step-by-step instructions to get the project running on your local machine:

### 1. Clone the Repository
Open your terminal or command prompt and run:
```bash
git clone [https://github.com/yrpyash22/Traffic-Sign-Recognition.git]
cd Traffic-Sign-Recognition
```

---

### 2. Set Up a Virtual Environment (Recommended)

- Create a virtual environment
```Bash
python -m venv env
```
- Activate it (Windows)
```
env\Scripts\activate
```

- Activate it (Mac/Linux)
```Bash
source env/bin/activate
```

--- 
### 3. Install Required Dependencies
Install all the necessary libraries using the requirements.txt file:
```Bash
pip install -r requirements.txt
```

---
### 4. How to Run the Project (3 Ways)
Way A: Run the Web Application (Flask)
```Bash
python app.py
```
Once the server starts, open your browser and go to: http://127.0.0.1:5000

Way B: Run the Desktop GUI Application (Tkinter)
```Bash
python gui.py
```

Way C: Run Standalone Live Camera Script (OpenCV)
```Bash
python camera.py
```
(Press 'q' on your keyboard to exit the live camera window)



---

# 🧠 Model Workflow & Preprocessing
Every image passed into the model (whether from Web Upload, Tkinter, or Live Webcam) goes through the exact same processing pipeline:

Resizing: Images are resized to 30x30 pixels to match the model's training input dimension.

Normalization: Pixel values are divided by 255.0 to scale them between 0 and 1.

Reshaping: Expanded to a 4D tensor array (1, 30, 30, 3) representing batch size.

Argmax Prediction: The highest probability index from the model output is mapped with classes to output the final label string.

