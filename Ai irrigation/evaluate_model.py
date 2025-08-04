
from keras.models import load_model
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from keras.src.legacy.preprocessing.image import ImageDataGenerator
model = load_model("plant_dataset/models/mobilenetAICropPrediction.h5")

valid_dir = r"plant_dataset/many Plant Dataset/valid"
data_generator = ImageDataGenerator(rescale=1.0/255.0)
val_data = data_generator.flow_from_directory(
    valid_dir, target_size=(224, 224), batch_size=32, class_mode="categorical", shuffle=True)

class_name = list(val_data.class_indices.keys())

y_true, y_pred = [], []

for i, (image, labels) in enumerate(val_data):
    y_true.extend(np.argmax(labels, axis=1))
    preds = model.predict(image)
    y_pred.extend(np.argmax(preds, axis=1))

    if i + 1 == len(val_data):
        break

print(f"✅ Accuracy: {accuracy_score(y_true, y_pred):.4f}")
print(f"✅ Precision: {precision_score(y_true, y_pred, average='weighted'):.4f}")
print(f"✅ Recall: {recall_score(y_true, y_pred, average='weighted'):.4f}")
print(classification_report(y_true, y_pred, target_names=class_name))

plt.figure(figsize=(10, 8))
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
