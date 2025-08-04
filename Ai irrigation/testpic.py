import tensorflow as tf
import numpy as np
import cv2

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

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("The image was not found.")

    img_resized = cv2.resize(img, (224, 224))
    img_processed = cv2.GaussianBlur(img_resized, (3, 3), 0)
    img_processed = cv2.convertScaleAbs(img_processed, alpha=1.1, beta=5)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    img_processed = cv2.filter2D(img_processed, -1, kernel)

    img_array = tf.keras.preprocessing.image.img_to_array(img_processed)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    return img, img_array

def predict_and_display(image_path):
    original_img, processed_img = preprocess_image(image_path)
    predictions = model.predict(processed_img, verbose=0)[0]
    top_index = np.argmax(predictions)
    label = class_names[top_index]
    confidence = predictions[top_index] * 100


    clean_label = label.replace("___", " → ").replace("_", " ")
    print(f"\n Result: {clean_label} ({confidence:.2f}%)")

    output = cv2.resize(original_img, (640, 480))
    cv2.putText(output, f"{clean_label}: {confidence:.2f}%", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("📷 Prediction Result", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

image_path = "plant_dataset/test/PotatoEarlyBlight2.JPG"
predict_and_display(image_path)
