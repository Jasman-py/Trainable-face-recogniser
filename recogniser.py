import cv2
import os
import numpy as np

# Load OpenCV's built-in face detector
face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Ask user for dataset path (use ./images as default)
default_path = "./images"
path = input(f"Enter the path to your images folder (default: {default_path}): ").strip()
if not path:
    path = default_path

if not os.path.exists(path):
    raise FileNotFoundError(f"Path '{path}' does not exist. Please provide a valid dataset path.")

# Get actor/class names from folder names
actors_name = [name for name in os.listdir(path) if os.path.isdir(os.path.join(path, name))]

labels = []
actor_faces = []

for actors_index, actor in enumerate(actors_name):
    actor_folder = os.path.join(path, actor)

    for image_file in os.listdir(actor_folder):
        actor_img_path = os.path.join(actor_folder, image_file)

        # Read image
        array_img = cv2.imread(actor_img_path)
        if array_img is None:
            print(f"Skipping invalid image: {actor_img_path}")
            continue

        gray_img = cv2.cvtColor(array_img, cv2.COLOR_BGR2GRAY)

        # Detect faces
        face_roi = face_detector.detectMultiScale(gray_img, 1.2, 3)

        for x, y, w, h in face_roi:
            crop_face = gray_img[y:y+h, x:x+w]

            labels.append(actors_index)
            actor_faces.append(crop_face)

# Convert to numpy arrays
labels_array = np.array(labels)
actor_faces_array = np.array(actor_faces, dtype="object")

# Train face recognizer model
model = cv2.face.LBPHFaceRecognizer_create()
model.train(actor_faces_array, labels_array)

# Save model
model.save("face_recognition_model.yml")

print("✅ Training complete. Model saved as 'face_recognition_model.yml'")
