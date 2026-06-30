import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load the trained model
model = load_model("brain_tumor_model.keras")

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    return "Tumor Detected" if prediction[0][0] > 0.5 else "No Tumor Detected"

# Example usage
print(predict_image("brain_tumor_dataset/yes/Y1.jpg"))
print(predict_image("brain_tumor_dataset/no/1 no.jpeg"))
print(predict_image("brain_tumor_dataset/no/6 no.jpg"))
print(predict_image("brain_tumor_dataset/yes/Y7.jpg"))
print(predict_image("brain_tumor_dataset/yes/Y14.jpg"))
print(predict_image("brain_tumor_dataset/no/9 no.jpg"))
print(predict_image("brain_tumor_dataset/yes/Y3.jpg"))

