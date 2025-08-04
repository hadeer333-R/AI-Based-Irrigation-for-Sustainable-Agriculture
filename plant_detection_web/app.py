from flask import Flask, render_template, Response, send_file, jsonify
from flask_cors import CORS
import threading
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from picamera2 import Picamera2
import os
import time
import requests
import random


app = Flask(__name__, static_url_path='/static')
CORS(app, resources={r"/*": {"origins": "*"}})

OPENWEATHER_API_KEY = ""
CITY_NAME, UNITS = ""

model = tf.keras.models.load_model("/home/natu/Desktop/plant_detection_web/mobilenetAICropPrediction.h5")

class_names = [
    'Apple__Apple_scab', 'Apple_Black_rot', 'Apple_Cedar_apple_rust', 'Apple__healthy',
    'Blueberry__healthy', 'Cherry(including_sour)Powdery_mildew', 'Cherry(including_sour)_healthy',
    'Corn_(maize)Cercospora_leaf_spot_Gray_leaf_spot', 'Corn(maize)Common_rust', 'Corn_(maize)_Northern_Leaf_Blight',
    'Corn_(maize)healthy', 'Grape_Black_rot', 'Grape_Esca(Black_Measles)', 'Grape__Leaf_blight(Isariopsis_Leaf_Spot)',
    'Grape__healthy', 'Orange_Haunglongbing(Citrus_greening)', 'Peach__Bacterial_spot', 'Peach__healthy',
    'Pepper,bell_Bacterial_spot', 'Pepper,_bell_healthy', 'Potato_Early_blight', 'Potato__Late_blight',
    'Potato__healthy', 'Raspberry_healthy', 'Soybean_healthy', 'Squash__Powdery_mildew',
    'Strawberry__Leaf_scorch', 'Strawberry_healthy', 'Tomato_Bacterial_spot', 'Tomato__Early_blight',
    'Tomato__Late_blight', 'Tomato_Leaf_Mold', 'Tomato__Septoria_leaf_spot',
    'Tomato__Spider_mites_Two-spotted_spider_mite', 'Tomato__Target_Spot',
    'Tomato__Tomato_Yellow_Leaf_Curl_Virus', 'Tomato_Tomato_mosaic_virus', 'Tomato__healthy'
]

os.makedirs('static', exist_ok=True)

try:
    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)}))
    picam2.start()
    time.sleep(2)
    camera_available = True
except Exception as e:
    print("❌ [Camera Error] Camera is busy or not available:", e)
    picam2 = None
    camera_available = False

last_pred_time, delay_seconds = 0, 10
last_prediction_text = "Waiting for analysis..."

def preprocess(img):
    img = cv2.resize(img, (224, 224))
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.convertScaleAbs(img, alpha=1.2, beta=10)
    sharpen = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv2.filter2D(img, -1, sharpen)

def draw_text(img, txt):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try: font = ImageFont.truetype("arial.ttf", 20)
    except: font = ImageFont.load_default()
    d.text((10,10), txt, fill="red", font=font)
    return im

def background_analysis():
    global last_prediction_text, last_pred_time
    while True:
        if not camera_available:
            last_prediction_text = "Camera unavailable"
            time.sleep(2)
            continue

        frame = picam2.capture_array()
        now = time.time()
        if now - last_pred_time >= delay_seconds:
            hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
            mask = cv2.inRange(hsv, (25,30,30), (95,255,255))
            green_ratio = np.count_nonzero(mask) / mask.size

            if green_ratio >= 0.08:
                img_arr = tf.keras.preprocessing.image.img_to_array(preprocess(frame))
                pred = model.predict(np.expand_dims(img_arr/255.0, 0), verbose=0)[0]
                idx, conf = np.argmax(pred), pred[np.argmax(pred)]*100
                last_prediction_text = f"{class_names[idx]} ({conf:.2f}%)"
            else:
                last_prediction_text = "Not a plant"

            draw_text(frame, last_prediction_text).save("static/latest.jpg")
            last_pred_time = now

        time.sleep(1)

def gen_frames():
    while True:
        if not camera_available:
            black = np.zeros((480, 640, 3), dtype=np.uint8)
            ret, buffer = cv2.imencode('.jpg', black)
        else:
            frame = picam2.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ret, buffer = cv2.imencode('.jpg', frame)

        if not ret:
            continue

        yield (b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html', prediction=last_prediction_text,
                video_url='/video_feed', latest_url='/latest')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/latest')
def latest():
    path = "static/latest.jpg"
    if not os.path.exists(path):
        Image.new('RGB', (640,480), "black").save(path)
    return send_file(path, mimetype='image/jpeg')

@app.route('/prediction')
def prediction_api():
    if last_prediction_text == "Not a plant":
        return jsonify({"prediction": "Not a plant", "confidence": ""})
    try:
        label, conf = last_prediction_text.split(' (')
        conf = conf.replace('%)','')
    except:
        return jsonify({"prediction": "Not a plant", "confidence": ""})
    return jsonify({"prediction": label, "confidence": conf})

@app.route('/get_temp')
def get_temp():
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={CITY_NAME}&appid={OPENWEATHER_API_KEY}&units={UNITS}"
        temp = requests.get(url).json()["main"]["temp"]
        return jsonify({"temperature": temp})
    except Exception as e:
        print("[ERROR] weather:", e)
        return jsonify({"temperature": "nan"})

@app.after_request
def add_cors_headers(r):
    r.headers.pop("X-Frame-Options", None)
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    r.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    return r

@app.route('/data')
def data():
    soil_moisture = random.randint(20, 90)
    water_level   = random.randint(0, 100)
    return jsonify({
        "soilMoisture": soil_moisture,
        "waterLevel": water_level
    })

if __name__ == "__main__":
    threading.Thread(target=background_analysis, daemon=True).start()
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
