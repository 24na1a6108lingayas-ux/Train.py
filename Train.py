import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping


# Dataset path
dataset_path = "brain_tumor_dataset"

# Create ImageDataGenerator
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

early_stop = EarlyStopping(
    monitor='val_loss',      # what to watch (can also use 'val_accuracy')
    patience=5,              # how many epochs to wait before stopping
    restore_best_weights=True  # roll back to the best model
)

# Training data
train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    subset="training",
    shuffle=True
)

# Validation data
validation_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    subset="validation",
    shuffle=True
)

print("Classes:", train_data.class_indices)
print("Training Images:", train_data.samples)
print("Validation Images:", validation_data.samples)
# Create CNN Model
model = Sequential()
model.add(Conv2D(
    filters=32,
    kernel_size=(3,3),
    activation="relu",
    input_shape=(224,224,3)
))
model.add(MaxPooling2D(
    pool_size=(2,2)
))
model.add(Conv2D(
    filters=64,
    kernel_size=(3,3),
    activation="relu"
))
model.add(MaxPooling2D(pool_size=(2,2)))
model.add(Flatten())
model.add(Dense(
    units=128,
    activation="relu"
))
model.add(Dropout(0.5))
model.add(Dense(
    units=1,
    activation="sigmoid"
))
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
model.summary()
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=10,
    callbacks=[early_stop]
)
batch_size = 32
model.save("brain_tumor_model.keras")
from tensorflow.keras.models import load_model

model = load_model("brain_tumor_model.keras")
plt.figure(figsize=(8,5))

plt.plot(history.history['accuracy'],label='Training Accuracy')
plt.plot(history.history['val_accuracy'],label='Validation Accuracy')

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.show()
plt.figure(figsize=(8,5))

plt.plot(history.history['loss'],label='Training Loss')
plt.plot(history.history['val_loss'],label='Validation Loss')

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.show()
loss, accuracy = model.evaluate(validation_data)
print(f"Validation Accuracy: {accuracy:.2f}")
print(f"Validation Loss: {loss:.2f}")
