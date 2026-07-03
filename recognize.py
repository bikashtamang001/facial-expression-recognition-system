import cv2
import numpy as np
import time
from tensorflow.keras.models import load_model
from tkinter import *
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

# ---------------------------
# Load Facial Expression Recognition System model
# ---------------------------
model = load_model('ML_Model/emotion_detection_model.h5')
#model = load_model('ML_Model/emotion_detection_modelfer2013s.h5')


emotion_labels = {
    0: 'Angry',
    1: 'Disgust',
    2: 'Fear',
    3: 'Happy',
    4: 'Sad',
    5: 'Surprise',
    6: 'Neutral'
}

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def preprocess_face(face_img):
    try:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (48, 48))
        normalized = resized / 255.0
        reshaped = np.reshape(normalized, (1, 48, 48, 1))
        return reshaped
    except:
        return None

# ----------------------------------------
# CAMERA Facial Expression Recognition System FUNCTION
# ----------------------------------------
def open_camera():
    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        messagebox.showerror("Error", "Cannot open webcam")
        return

    prev_time = time.time()

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_roi = frame[y:y + h, x:x + w]
            processed_face = preprocess_face(face_roi)

            if processed_face is not None:
                preds = model.predict(processed_face, verbose=0)
                emotion_idx = np.argmax(preds)
                emotion = emotion_labels[emotion_idx]
                confidence = np.max(preds)

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"{emotion} ({confidence*100:.1f}%)",
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)

        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time

        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Facial Expression Recognition System - Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

# ----------------------------------------
# -----------------------------
# IMAGE PICKER Facial Expression Recognition System FUNCTION
# -----------------------------
def choose_image():
    file_path = filedialog.askopenfilename(
        title="Choose an image",
        filetypes=[("Image Files", "*.jpg *.png *.jpeg *.bmp")]
    )

    if not file_path:
        return

    img = cv2.imread(file_path)
    if img is None:
        messagebox.showerror("Error", "Image not supported or failed to load.")
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        messagebox.showinfo("Result", "No face detected in the image.")
        return

    for (x, y, w, h) in faces:
        face_roi = img[y:y + h, x:x + w]
        processed = preprocess_face(face_roi)

        if processed is None:
            continue

        preds = model.predict(processed, verbose=0)
        emotion_idx = np.argmax(preds)
        emotion = emotion_labels[emotion_idx]
        confidence = np.max(preds)

        # Draw rectangle and label on original image
        label = f"{emotion} ({confidence*100:.1f}%)"
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(img, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Display the image with the emotion label
    cv2.imshow("Facial Expression Recognition System", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# ----------------------------------------
# TKINTER UI (HOME SCREEN)
# ----------------------------------------
root = Tk()
root.title("Facial Expression Recognition System")
root.geometry("400x300")
root.resizable(False, False)

title_label = Label(root, text="Facial Expression Recognition System System",
                    font=("Arial", 18, "bold"))
title_label.pack(pady=40)

btn_camera = Button(root, text="Use Camera", font=("Arial", 14),
                    width=20, command=open_camera)
btn_camera.pack(pady=10)

btn_choose = Button(root, text="Choose Image", font=("Arial", 14),
                    width=20, command=choose_image)
btn_choose.pack(pady=10)

root.mainloop()
