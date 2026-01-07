import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import os
import sys

# Add src to python path to import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.model import unet_model
from src.utils import process_prediction

# Page Config
st.set_page_config(page_title="RegionSense", page_icon="🛰️", layout="wide")

st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

st.title("🛰️ RegionSense: Satellite Imagery Segmentation")
st.markdown("Upload a satellite image to detect Buildings, Water, and other terrain types.")

# Sidebar
st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Upload Satellite Image", type=["jpg", "png", "jpeg", "tif"])

# Model Path
MODEL_PATH = os.path.join("models", "region_sense_model.h5")

@st.cache_resource
def load_segmentation_model():
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        # Load the model structure and weights
        # Note: If you saved the full model, use load_model. 
        # If you constructed it here, load weights.
        # Assuming full model save for simplicity
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_segmentation_model()

if model is None:
    st.warning(f"⚠️ Model file not found at `{MODEL_PATH}`. Please train the model on Kaggle and place the `.h5` file in the `models` directory.")

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.sidebar.image(image, caption="Uploaded Image", use_container_width=True)
    
    if st.sidebar.button("Analyze Region"):
        if model is None:
            st.error("Cannot proceed without a trained model.")
        else:
            with st.spinner("Segmenting image..."):
                # Preprocess
                input_shape = (512, 512)
                img_resized = image.resize(input_shape)
                img_array = np.array(img_resized) / 255.0
                img_batch = np.expand_dims(img_array, axis=0)
                
                # Predict
                prediction = model.predict(img_batch)
                mask = np.argmax(prediction, axis=-1)[0]
                
                # Process Results
                stats, vis_img = process_prediction(mask)
                
                # Display Results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Original Image")
                    st.image(img_resized, use_container_width=True)
                    
                with col2:
                    st.subheader("Segmentation Mask")
                    st.image(vis_img, caption="Segmented Output", use_container_width=True)
                
                # Display Stats
                st.subheader("Region Statistics")
                c1, c2, c3 = st.columns(3)
                c1.metric("Counts of Buildings", stats['building_count'])
                c2.metric("Water Coverage (%)", f"{stats['water_coverage_pct']}%")
                
                # Dynamic Legend from Config
                from src.config import CLASSES
                legend_md = "**Legend:** "
                for cid, props in CLASSES.items():
                    if cid == 0: continue
                    name = props['name']
                    # Approximate color name or hex - simplifying for UI text
                    # Ideally we show a color block
                    legend_md += f"`{name}` "
                st.info(legend_md)

                # --- DEBUG SECTION ---
                with st.expander("🛠️ Debugging: Class Distribution"):
                    st.write("Unique classes found in prediction:")
                    
                    unique, counts = np.unique(mask, return_counts=True)
                    total_pixels = mask.size
                    
                    for cls_id, count in zip(unique, counts):
                        if cls_id in CLASSES:
                            cls_name = CLASSES[cls_id]['name']
                            pct = (count / total_pixels) * 100
                            st.write(f"- **ID {cls_id} ({cls_name})**: {count} pixels ({pct:.2f}%)")
                        else:
                            st.write(f"- **ID {cls_id} (Unknown)**: {count} pixels")
                            
                    st.write("Raw Mask Stats:")
                    st.json({
                        "Shape": str(mask.shape),
                        "Min ID": int(np.min(mask)),
                        "Max ID": int(np.max(mask)),
                        "DType": str(mask.dtype)
                    })
