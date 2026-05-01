import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Path to the saved model
MODEL_PATH = 'lung_model_ultrafast.h5'
# Path to the test set directory
TEST_DIR = os.path.join('data', 'lung_colon_image_set', 'Test Set')

# Image parameters (should match your training setup)
IMG_HEIGHT = 299
IMG_WIDTH = 299
BATCH_SIZE = 32

# Load the trained model
model = keras.models.load_model(MODEL_PATH)

# Prepare the test data generator
# (Assumes test set is organized in subfolders by class)
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# Evaluate the model on the test set
loss, accuracy = model.evaluate(test_generator)
print(f'Test Loss: {loss:.4f}')
print(f'Test Accuracy: {accuracy:.4f}')
