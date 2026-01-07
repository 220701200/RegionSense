import cv2
import numpy as np
from src.config import CLASSES

def process_prediction(mask):
    """
    Analyzes the segmentation mask to count buildings and calculate water coverage.
    """
    stats = {}
    
    # --- Building Count ---
    # Find ID for 'Building'
    building_id = [k for k, v in CLASSES.items() if v['name'] == 'Building'][0]
    
    building_mask = (mask == building_id).astype(np.uint8) * 255
    contours, _ = cv2.findContours(building_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    stats['building_count'] = len(contours)
    
    # --- Water Coverage ---
    water_id = [k for k, v in CLASSES.items() if v['name'] == 'Water'][0]
    
    water_pixels = np.sum(mask == water_id)
    total_pixels = mask.size
    water_percentage = (water_pixels / total_pixels) * 100
    stats['water_coverage_pct'] = round(water_percentage, 2)
    
    # --- Visualization ---
    h, w = mask.shape
    vis_img = np.zeros((h, w, 3), dtype=np.uint8)
    
    for cid, props in CLASSES.items():
        if cid == 0: continue # Skip No Data if black
        # color in config is [R, G, B] or RGB? Utils usually expects RGB for Streamlit/Matplotlib
        # If using OpenCV (BGR), we might need flip. But Streamlit uses RGB.
        color = props['color']
        vis_img[mask == cid] = color
        
    return stats, vis_img
