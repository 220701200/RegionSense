RegionSense

Semantic Segmentation of Satellite Imagery using Deep Learning

📌 Project Overview

RegionSense is a Deep Learning–based application that performs semantic segmentation on satellite images using the U-Net architecture.
The model classifies each pixel into meaningful land-cover categories such as buildings, roads, vegetation, water bodies, and background.

This project demonstrates practical skills in computer vision, deep learning, dataset handling, and deployment using Streamlit.

🎯 Objectives

Perform pixel-level classification on satellite imagery

Accurately identify dominant regions such as buildings and vegetation

Provide a simple UI for visualizing segmentation results

Demonstrate end-to-end ML workflow (training → inference → visualization)

🧪 Dataset

Dataset Used: LoveDA (Land-cover Dataset for Remote Sensing)

Type: High-resolution satellite images

Classes: Background, Building, Road, Water, Vegetation, etc.

Dataset was trained on Kaggle GPU for faster experimentation.

🏗️ Project Architecture
RegionSense/
│
├── app/
│   └── app.py               # Streamlit frontend
│
├── src/
│   ├── model.py             # U-Net model architecture
│   └── utils.py             # Image preprocessing & postprocessing
│
├── training/
│   └── kaggle_train.py      # Training script (GPU-based)
│
├── models/
│   └── region_sense_model.h5
│
├── requirements.txt
└── README.md

⚙️ Technologies Used

Programming Language: Python

Deep Learning: TensorFlow / Keras

Computer Vision: OpenCV

UI Framework: Streamlit

Training Platform: Kaggle GPU

Version Control: Git & GitHub

🧠 Model Details

Architecture: U-Net (Encoder–Decoder)

Input Size: 512 × 512 × 3

Output: Multi-class segmentation mask

Activation: Softmax

Loss Function: Categorical Cross-Entropy

🚀 How to Run Locally
git clone https://github.com/your-username/RegionSense.git
cd RegionSense
pip install -r requirements.txt
streamlit run app/app.py

📊 Results

Accurate detection of dominant regions like buildings and vegetation

Clear segmentation boundaries in high-resolution satellite images

Real-time inference visualization through Streamlit UI

🎓 What I Learned

Semantic segmentation fundamentals

U-Net architecture implementation

Dataset preprocessing for satellite imagery

Model deployment using Streamlit

GPU-based training workflow

🔮 Future Improvements

Improve class imbalance handling

Add model evaluation metrics (IoU, Dice score)

Support larger images with tiling

Deploy as a cloud web application

👤 Author

Prasanth K
Final Year B.Tech – Computer Science
Aspiring Software / ML Engineer
