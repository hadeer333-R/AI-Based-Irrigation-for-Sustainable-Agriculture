from picamera2 import Picamera2
from PIL import Image, ImageTk, ImageDraw, ImageFont
import tkinter as tk
import tensorflow as tf
import numpy as np
import cv2
import time


model = tf.keras.models.load_model("/home/natu/Desktop/AI/mobilenetAICropPrediction.h5")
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

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (1280, 720)}))
picam2.start()
time.sleep(2)

window = tk.Tk()
window.title(" Plant Disease Detection")
window.configure(bg="#f0f0f0")

frame_container = tk.Frame(window, bg="#f0f0f0")
frame_container.pack(padx=20, pady=20)

left_frame = tk.Frame(frame_container, bg="#f0f0f0")
left_frame.grid(row=0, column=0, padx=10)

right_frame = tk.Frame(frame_container, bg="#f0f0f0")
right_frame.grid(row=0, column=1, padx=10)

tk.Label(left_frame, text="📷 Live Feed", font=("Helvetica", 14, "bold"), bg="#f0f0f0").pack(pady=5)
video_label = tk.Label(left_frame, bg="black")
video_label.pack()

tk.Label(right_frame, text="🧪 Processed + Prediction", font=("Helvetica", 14, "bold"), bg="#f0f0f0").pack(pady=5)
processed_label = tk.Label(right_frame, bg="black")
processed_label.pack()

def quit_program():
    window.destroy()
tk.Button(window, text=" Quit", command=quit_program, font=("Helvetica", 12), bg="red", fg="white").pack(pady=10)

last_capture_time = time.time()
delay_seconds = 10
def preprocess_image(img, target_size=(224, 224)):
    img = cv2.resize(img, target_size)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.convertScaleAbs(img, alpha=1.2, beta=10)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    img = cv2.filter2D(img, -1, kernel)
    return img
def draw_text_on_image(img, text):
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except:
        font = ImageFont.load_default()
    draw.text((30, 30), text, fill="red", font=font)
    return img_pil

def update_frame():
    global last_capture_time

    frame = picam2.capture_array()
    frame_resized = cv2.resize(frame, (640, 360))
    current_time = time.time()

    if current_time - last_capture_time >= delay_seconds:
        hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)

        lower_green = np.array([25, 30, 30])
        upper_green = np.array([95, 255, 255])
        green_mask = cv2.inRange(hsv, lower_green, upper_green)

        green_pixels = np.count_nonzero(green_mask)
        total_pixels = green_mask.size
        green_ratio = green_pixels / total_pixels

        print(f"[DEBUG] Green pixels: {green_pixels}, Ratio: {green_ratio:.3f}")

        processed = preprocess_image(frame, (224, 224))
        processed_display = cv2.resize(processed, (640, 360))

        if green_ratio >= 0.08:
            img_array = tf.keras.preprocessing.image.img_to_array(processed)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            prediction = model.predict(img_array, verbose=0)[0]
            top_index = np.argmax(prediction)
            confidence = prediction[top_index] * 100

            prediction_text = f"{class_names[top_index]}\nConfidence: {confidence:.2f}%"
        else:
            prediction_text = " Not a plant (green too low)"
            print("[INFO] Skipped prediction due to low green")

        final_img = draw_text_on_image(processed_display, prediction_text)
        final_img_tk = ImageTk.PhotoImage(final_img)
        processed_label.config(image=final_img_tk)
        processed_label.image = final_img_tk

        last_capture_time = current_time

    live_img = Image.fromarray(frame_resized)
    live_img_tk = ImageTk.PhotoImage(live_img)
    video_label.config(image=live_img_tk)
    video_label.image = live_img_tk

    window.after(30, update_frame)

update_frame()
window.mainloop()
picam2.stop()
