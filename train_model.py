import tensorflow as tf
from tensorflow.keras import layers, models
import os
import kagglehub
import shutil

# Download latest version
print("Downloading dataset...")
path = kagglehub.dataset_download("yidazhang07/bridge-cracks-image")
print("Path to dataset files:", path)

# Define paths
dataset_path = os.path.join(path, 'Bridge_Crack_Image/DBCC_Training_Data_Set')
train_dir = os.path.join(dataset_path, 'train')
val_dir = os.path.join(dataset_path, 'val')

# Reorganize directories
print("Reorganizing data directories...")
for data_dir in [train_dir, val_dir]:
    crack_dir = os.path.join(data_dir, 'crack')
    no_crack_dir = os.path.join(data_dir, 'no_crack')

    if not os.path.exists(crack_dir):
        os.makedirs(crack_dir)
    if not os.path.exists(no_crack_dir):
        os.makedirs(no_crack_dir)

    for filename in os.listdir(data_dir):
        if filename.endswith('.jpeg'):
            if filename.startswith('crack'):
                shutil.move(os.path.join(data_dir, filename), os.path.join(crack_dir, filename))
            elif filename.startswith('no'):
                shutil.move(os.path.join(data_dir, filename), os.path.join(no_crack_dir, filename))

print("Data reorganization complete.")

# Image parameters
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 32

# Load training and validation data
print("Loading datasets...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    labels='inferred',
    label_mode='binary',
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_names=['no_crack', 'crack'])

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    labels='inferred',
    label_mode='binary',
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_names=['no_crack', 'crack'])

print("Datasets loaded.")

# Define the CNN model
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

# Compile the model
print("Compiling model...")
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train the model
print("Starting model training...")
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)

# Save the model
model.save('crack_detection_model.keras')

print("Model trained and saved successfully.")
