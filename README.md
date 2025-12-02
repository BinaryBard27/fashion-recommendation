# 👗 Fashion Recommendation System

An end-to-end visual fashion recommendation system that uses **Transfer Learning** with ResNet50 to find visually similar fashion items. Built with TensorFlow and Streamlit.

## 🎯 Project Overview

This system extracts deep visual features from fashion images using a pre-trained ResNet50 model and performs similarity search using cosine distance to recommend similar items.

### Key Features
- **Transfer Learning**: Uses ResNet50 (pre-trained on ImageNet) for feature extraction
- **Visual Similarity Search**: Finds top 5 similar items using cosine similarity
- **Interactive Web UI**: Built with Streamlit for easy interaction
- **Efficient Caching**: Optimized performance with `@st.cache_resource`

## 📁 Project Structure

```
fashion-recommendation/
├── data/
│   └── images/          # Place your fashion images here
├── feature_extractor.py # Backend script for feature extraction
├── app.py              # Streamlit web application
├── requirements.txt    # Python dependencies
├── embeddings.pkl      # Generated feature vectors (after running feature_extractor.py)
├── filenames.pkl       # Generated image paths (after running feature_extractor.py)
└── README.md          # This file
```

## 🚀 Quick Start Guide

Follow these three simple steps to run the project:

### Step 1: Install Dependencies

```cmd
pip install -r requirements.txt
```

This installs TensorFlow, Streamlit, scikit-learn, and other required packages.

### Step 2: Generate Features

```cmd
python feature_extractor.py
```

This script will:
- Load the ResNet50 model
- Process all images in `data/images/`
- Extract 2048-dimensional feature vectors
- Save `embeddings.pkl` and `filenames.pkl`

**Note**: Make sure you have placed your fashion images in the `data/images/` directory before running this command.

### Step 3: Launch Application

```cmd
streamlit run app.py
```

This will start the Streamlit web server. Open your browser and navigate to the URL shown (typically `http://localhost:8501`).

## 📊 How It Works

1. **Feature Extraction**: ResNet50 (without top classification layer) extracts 2048-dimensional feature vectors from each image
2. **Preprocessing**: Images are resized to 224×224 and normalized for ResNet50
3. **Similarity Search**: Uses scikit-learn's NearestNeighbors with cosine metric
4. **Recommendations**: Returns top 5 most visually similar items

## 🖼️ Dataset Requirements

- Place your fashion images in `data/images/`
- Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.gif`
- Images can be in subdirectories within `data/images/`
- Minimum recommended: 50+ images for meaningful recommendations

## 🛠️ Technical Details

### Model Architecture
- **Base Model**: ResNet50 (pre-trained on ImageNet)
- **Feature Dimension**: 2048
- **Pooling**: Global Average Pooling
- **Similarity Metric**: Cosine Distance

### Dependencies
- TensorFlow 2.15.0
- Streamlit 1.29.0
- scikit-learn 1.3.2
- NumPy 1.24.3
- Pillow 10.1.0
- h5py 3.10.0

## 📝 Usage Example

1. Run the feature extractor (one-time setup):
   ```cmd
   python feature_extractor.py
   ```

2. Start the web app:
   ```cmd
   streamlit run app.py
   ```

3. Upload a fashion image through the web interface

4. View the top 5 visually similar items from your dataset

## 🔧 Troubleshooting

**Error: "Directory 'data/images/' not found"**
- Create the directory: `mkdir -p data/images`
- Add your fashion images to this directory

**Error: "Feature files not found"**
- Run `python feature_extractor.py` before launching the Streamlit app

**Low similarity scores**
- Ensure your dataset has sufficient variety
- Check that images are fashion-related for best results

## 📄 License

This project is open source and available for educational purposes.

## 👨‍💻 Author

Built by a Senior Machine Learning Engineer as a demonstration of Transfer Learning and Visual Similarity Search.

---

**Enjoy finding similar fashion items! 👗✨**
