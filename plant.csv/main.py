
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

print("PLANT DISEASE DETECTION PROJECT")
print("TensorFlow Version:", tf.__version__)

# Dataset Path
dataset_path = "dataset/PlantVillage"

# Check Dataset
if os.path.exists(dataset_path):

    print("\nDataset Found Successfully!")

    # Load Dataset
    dataset = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        image_size=(128, 128),
        batch_size=32
    )

    # Get Class Names
    class_names = dataset.class_names

    print("\nPlant Disease Classes:")
    print(class_names)

    print("\nTotal Classes:", len(class_names))

    # Display One Batch
    for images, labels in dataset.take(1):
        print("\nImage Batch Shape:", images.shape)
        print("Label Batch Shape:", labels.shape)

else:
    print("\nDataset folder not found!")
    print("Please check the dataset location.")