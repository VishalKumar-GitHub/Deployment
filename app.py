import streamlit as st
from ultralytics import YOLO
import numpy as np
from PIL import Image

st.title("YOLOv8 Object Detection App")

# Load YOLOv8 model (downloads weights if not present)
@st.cache_resource
def load_model():
    return YOLO('yolov8n.pt')  # You can use 'yolov8s.pt', 'yolov8m.pt', etc.

model = load_model()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    # Run YOLOv8 inference
    results = model(img_array)

    # Draw boxes on the image
    result_img = results[0].plot()  # Draws boxes and labels

    st.image(result_img, caption="Detected Objects", use_container_width=True)

    # Show detected classes and confidences
    st.subheader("Detections:")
    for box in results[0].boxes:
        cls = model.model.names[int(box.cls)]
        conf = float(box.conf)
        st.write(f"Class: {cls}, Confidence: {conf:.2f}")
        