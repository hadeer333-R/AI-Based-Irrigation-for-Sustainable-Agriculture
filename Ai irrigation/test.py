import tensorflow as tf
import numpy as np
import cv2
import time

model = tf.keras.models.load_model("plant_dataset/models/mobilenetAICropPrediction.h5")

class_names = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot', 'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight',
    'Corn_(maize)___healthy', 'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight',
    'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight',
    'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites_Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]
assert model.output_shape[-1] == len(class_names), \
    f"Number of classes({len(class_names)}) The model outputs do not match.({model.output_shape[-1]})"


cap = cv2.VideoCapture(0)
print("Camera is running... Press 'q' to quit")


last_capture_time = time.time()
delay_seconds = 10
processed_frame = np.zeros((480, 640, 3), dtype=np.uint8)
processed_results = [" Waiting for analysis..."]

while True:
    ret, frame = cap.read()
    if not ret:
        print(" Failed to grab frame")
        break

    frame_resized = cv2.resize(frame, (640, 480))

    hsv = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    green_ratio = np.sum(mask) / (255 * mask.size)

    current_time = time.time()

    if (current_time - last_capture_time >= delay_seconds) and (green_ratio > 0.05):
        img = cv2.resize(frame, (224, 224))
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = cv2.convertScaleAbs(img, alpha=1.1, beta=5)
        kernel = np.array([[0, -1, 0],
                        [-1, 5, -1],
                        [0, -1, 0]])
        img = cv2.filter2D(img, -1, kernel)
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        predictions = model.predict(img_array, verbose=0)[0]
        top_indices = predictions.argsort()[-3:][::-1]

        processed_results = []
        for i in top_indices:
            label = class_names[i]
            confidence = predictions[i] * 100
            processed_results.append(f"{label}: {confidence:.2f}%")

        processed_frame = frame_resized.copy()
        last_capture_time = current_time

    elif green_ratio <= 0.05 and (current_time - last_capture_time >= delay_seconds):
        processed_results = [" No plant detected"]
        processed_frame = frame_resized.copy()
        last_capture_time = current_time

    live_frame = frame_resized.copy()
    cv2.putText(live_frame, "📷 Camera Live", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 100), 2)

    processed_display = processed_frame.copy()
    cv2.putText(processed_display, " Processed Frame", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    for idx, line in enumerate(processed_results):
        y = 60 + idx * 30
        cv2.putText(processed_display, line, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow(" Camera Live", live_frame)
    cv2.imshow(" Processed Frame", processed_display)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
