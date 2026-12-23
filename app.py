import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="centered"
)

# Disease Classes
class_names = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]

# Application Title
st.title("🌱 Plant Disease Detection System")

st.write(
    "Upload a plant leaf image to detect its disease "
    "using Deep Learning."
)

st.divider()

# Load Trained Model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "plant_disease_model.h5"
    )
    return model

# Model Loading
try:
    model = load_model()
    st.success("AI Model Loaded Successfully!")
except Exception as e:
    st.error("Model Loading Failed!")
    st.exception(e)
    st.stop()

# Image Upload
uploaded_file = st.file_uploader(
    "Choose a Plant Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Plant Leaf")

    st.image(
        image,
        caption="Selected Plant Image",
        use_container_width=True
    )

    if st.button("Predict Disease"):

        with st.spinner("Analyzing Plant Image..."):

            try:
                # Get model input dimensions
                input_shape = model.input_shape

                height = input_shape[1]
                width = input_shape[2]

                # Resize Image
                image = image.resize((width, height))

                # Convert Image to Array
                image_array = np.array(image)

                # Normalize Image
                image_array = image_array / 255.0

                # Add Batch Dimension
                image_array = np.expand_dims(
                    image_array, axis=0
                )

                # Prediction
                prediction = model.predict(
                    image_array,
                    verbose=0
                )

                # Get Predicted Class
                predicted_index = np.argmax(prediction[0])

                confidence = float(
                    prediction[0][predicted_index]
                ) * 100

                if predicted_index >= len(class_names):
                    st.error("Class names do not match the model.")
                    st.stop()

                disease = class_names[predicted_index]

                st.divider()

                st.subheader("Prediction Result")

                st.success("Prediction Completed!")

                st.write("### 🌿 Disease:")
                st.info(disease)

                st.write("### 📊 Confidence:")
                st.progress(min(confidence / 100, 1.0))

                st.metric(
                    "Confidence Percentage",
                    f"{confidence:.2f}%"
                )

            except Exception as e:
                st.error("Prediction Failed!")
                st.exception(e)

st.divider()

st.caption(
    "Plant Disease Detection System | Deep Learning Project"
)