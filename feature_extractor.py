"""
Feature Extractor for Fashion Recommendation System
Uses ResNet50 (Transfer Learning) to extract visual features from images.
"""

import os
import pickle
import numpy as np
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from PIL import Image
import sys


def load_model():
    """
    Load ResNet50 model pre-trained on ImageNet.
    Excludes the top classification layer to get feature embeddings.
    """
    print("Loading ResNet50 model...")
    model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    print("Model loaded successfully!")
    return model


def extract_features(img_path, model):
    """
    Extract feature vector from a single image.
    
    Args:
        img_path: Path to the image file
        model: Pre-loaded ResNet50 model
        
    Returns:
        Feature vector (numpy array of shape (2048,))
    """
    try:
        # Load and resize image to 224x224
        img = Image.open(img_path)
        img = img.convert('RGB')  # Ensure RGB format
        img = img.resize((224, 224))
        
        # Convert to array and add batch dimension
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Preprocess for ResNet50
        img_array = preprocess_input(img_array)
        
        # Extract features
        features = model.predict(img_array, verbose=0)
        
        # Flatten to 1D array
        features = features.flatten()
        
        return features
    
    except Exception as e:
        print(f"Error processing {img_path}: {str(e)}")
        return None


def process_dataset(data_dir, model, max_images=1000):
    """
    Process all images in the dataset directory.
    
    Args:
        data_dir: Path to directory containing images
        model: Pre-loaded ResNet50 model
        max_images: Maximum number of images to process (default: 100)
        
    Returns:
        embeddings: NumPy array of shape (N, 2048)
        filenames: List of image paths
    """
    embeddings = []
    filenames = []
    
    # Supported image extensions
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    
    print(f"\nScanning directory: {data_dir}")
    
    # Walk through all files in data_dir
    image_files = []
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in valid_extensions:
                image_files.append(os.path.join(root, file))
    
    # Limit the number of images
    if len(image_files) > max_images:
        print(f"Found {len(image_files)} images, limiting to {max_images} for faster processing")
        image_files = image_files[:max_images]
    
    total_images = len(image_files)
    print(f"Processing {total_images} images\n")
    
    if total_images == 0:
        print(f"ERROR: No images found in {data_dir}")
        print("Please ensure your images are in the data/images/ directory")
        sys.exit(1)
    
    # Process each image
    for idx, img_path in enumerate(image_files, 1):
        print(f"Processing [{idx}/{total_images}]: {os.path.basename(img_path)}")
        
        features = extract_features(img_path, model)
        
        if features is not None:
            embeddings.append(features)
            filenames.append(img_path)
    
    # Convert to numpy array
    embeddings = np.array(embeddings)
    
    print(f"\n✓ Successfully processed {len(filenames)} images")
    print(f"✓ Feature matrix shape: {embeddings.shape}")
    
    return embeddings, filenames


def save_features(embeddings, filenames, output_dir='.'):
    """
    Save embeddings and filenames to pickle files.
    
    Args:
        embeddings: NumPy array of feature vectors
        filenames: List of image paths
        output_dir: Directory to save output files
    """
    embeddings_path = os.path.join(output_dir, 'embeddings.pkl')
    filenames_path = os.path.join(output_dir, 'filenames.pkl')
    
    print(f"\nSaving features...")
    
    with open(embeddings_path, 'wb') as f:
        pickle.dump(embeddings, f)
    print(f"✓ Saved embeddings to: {embeddings_path}")
    
    with open(filenames_path, 'wb') as f:
        pickle.dump(filenames, f)
    print(f"✓ Saved filenames to: {filenames_path}")


def main():
    """
    Main execution function.
    """
    # Configuration
    data_dir = 'images/myntradataset/'
    
    # Check if data directory exists
    if not os.path.exists(data_dir):
        print(f"ERROR: Directory '{data_dir}' not found!")
        print("Please create the directory and add your images.")
        sys.exit(1)
    
    # Load model
    model = load_model()
    
    # Process all images
    embeddings, filenames = process_dataset(data_dir, model)
    
    # Save results
    save_features(embeddings, filenames)
    
    print("\n" + "="*60)
    print("FEATURE EXTRACTION COMPLETE!")
    print("="*60)
    print(f"Total images processed: {len(filenames)}")
    print(f"Feature dimension: {embeddings.shape[1]}")
    print("\nYou can now run the Streamlit app:")
    print("  streamlit run app.py")
    print("="*60)


if __name__ == "__main__":
    main()
