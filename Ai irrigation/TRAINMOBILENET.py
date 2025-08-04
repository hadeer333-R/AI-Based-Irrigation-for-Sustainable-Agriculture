import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from keras.models import Sequential
from keras.optimizers import Adam
from keras.preprocessing.image import ImageDataGenerator
from keras.layers import Dense, Dropout, GlobalAveragePooling2D
from keras.applications import MobileNetV2
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report, confusion_matrix

train_dir = r"D:/project/plant_dataset/many Plant Dataset/train"
valid_dir = r"D:/project/plant_dataset/many Plant Dataset/valid"

data_generator = ImageDataGenerator(
    rescale=1.0/255.0,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

train_data = data_generator.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    shuffle=True
)

val_data = data_generator.flow_from_directory(
    valid_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

class_name = list(train_data.class_indices.keys())
print("Number of classes:", len(class_name))
print("Class names:", class_name)

base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
base_model.trainable = True

for layer in base_model.layers[:100]:
    layer.trainable = False

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(len(class_name), activation='softmax')
])

optimizer = Adam(learning_rate=0.0001)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.5, min_lr=1e-5),
    ModelCheckpoint("best_model.h5", monitor="val_loss", save_best_only=True)
]

history = model.fit(
    train_data,
    epochs=50,
    validation_data=val_data,
    callbacks=callbacks
)

model.save(r"D:/project/plant_dataset/models/mobilenetAICropPrediction.h5")
print(" The model has been saved successfully!")

with open("class_names.txt", "w") as f:
    for c in class_name:
        f.write(c + "\n")

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Model Accuracy")

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.title("Model Loss")

plt.tight_layout()
plt.savefig("training_plot.png")
plt.show()

y_true, y_pred = [], []

for image_batch, labels_batch in val_data:
    preds = model.predict(image_batch)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(np.argmax(labels_batch, axis=1))
    
    if len(y_true) >= val_data.samples:
        break

print(f"🔹 Accuracy: {accuracy_score(y_true, y_pred):.4f}")
print(f"🔹 Precision: {precision_score(y_true, y_pred, average='weighted'):.4f}")
print(f"🔹 Recall: {recall_score(y_true, y_pred, average='weighted'):.4f}")

report = classification_report(y_true, y_pred, target_names=class_name)
print(f"\n🔹 Classification Report:\n{report}")

with open("classification_report.txt", "w") as f:
    f.write(report)

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(18, 14))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_name, yticklabels=class_name)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()
