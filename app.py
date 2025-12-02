"""
Fashion Recommendation System - Streamlit Web Application
Visual similarity search using Transfer Learning (ResNet50)
"""

import streamlit as st
import pickle
import numpy as np
from PIL import Image
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing import image
from sklearn.neighbors import NearestNeighbors
import os


@st.cache_resource
def load_model():
    """
    Load ResNet50 model with caching for performance optimization.
    """
    model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    return model


@st.cache_resource
def load_embeddings():
    """
    Load pre-computed embeddings and filenames with caching.
    """
    try:
        with open('embeddings.pkl', 'rb') as f:
            embeddings = pickle.load(f)
        
        with open('filenames.pkl', 'rb') as f:
            filenames = pickle.load(f)
        
        return embeddings, filenames
    
    except FileNotFoundError:
        st.error("❌ Feature files not found!")
        st.error("Please run `python feature_extractor.py` first to generate embeddings.")
        st.stop()


@st.cache_resource
def create_nn_model(_embeddings):
    """
    Create and fit NearestNeighbors model with cosine similarity.
    Note: _embeddings has underscore prefix to prevent hashing by Streamlit.
    """
    nn_model = NearestNeighbors(n_neighbors=6, metric='cosine', algorithm='brute')
    nn_model.fit(_embeddings)
    return nn_model


def extract_features_from_upload(img, model):
    """
    Extract feature vector from uploaded image.
    
    Args:
        img: PIL Image object
        model: Pre-loaded ResNet50 model
        
    Returns:
        Feature vector (numpy array of shape (2048,))
    """
    # Resize to 224x224
    img = img.convert('RGB')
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


def find_similar_images(query_features, nn_model, embeddings, filenames, top_k=5):
    """
    Find top-k most similar images using cosine similarity.
    
    Args:
        query_features: Feature vector of query image
        nn_model: Fitted NearestNeighbors model
        embeddings: All image embeddings
        filenames: All image filenames
        top_k: Number of recommendations to return
        
    Returns:
        List of (filename, distance) tuples
    """
    # Reshape query features
    query_features = query_features.reshape(1, -1)
    
    # Find nearest neighbors (top_k + 1 to account for potential self-match)
    distances, indices = nn_model.kneighbors(query_features, n_neighbors=top_k + 1)
    
    # Get results
    results = []
    for i, idx in enumerate(indices[0]):
        if i < top_k:  # Only take top_k results
            results.append((filenames[idx], distances[0][i]))
    
    return results


def main():
    """
    Main Streamlit application.
    """
    # Page configuration
    st.set_page_config(
        page_title="Fashion Recommendation System",
        page_icon="👗",
        layout="wide"
    )
    
    # Header
    st.title("👗 Fashion Recommendation System")
    st.markdown("### Find visually similar fashion items using AI")
    st.markdown("---")
    
    # Load resources
    with st.spinner("Loading AI model and dataset..."):
        model = load_model()
        embeddings, filenames = load_embeddings()
        nn_model = create_nn_model(embeddings)
    
    # Display dataset info
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Images", len(filenames))
    with col2:
        st.metric("Feature Dimension", embeddings.shape[1])
    with col3:
        st.metric("Model", "ResNet50")
    
    st.markdown("---")
    
    # File uploader
    st.subheader("📤 Upload a Fashion Image")
    uploaded_file = st.file_uploader(
        "Choose an image to find similar items",
        type=['jpg', 'jpeg', 'png', 'bmp'],
        help="Upload a fashion image to get recommendations"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        query_img = Image.open(uploaded_file)
        
        st.subheader("🖼️ Your Query Image")
        col_query = st.columns([1, 2, 1])
        with col_query[1]:
            st.image(query_img, caption="Uploaded Image", use_container_width=True)
        
        # Extract features
        with st.spinner("Analyzing image..."):
            query_features = extract_features_from_upload(query_img, model)
        
        # Find similar images
        with st.spinner("Finding similar items..."):
            similar_items = find_similar_images(
                query_features, 
                nn_model, 
                embeddings, 
                filenames, 
                top_k=5
            )
        
        # Display results
        st.markdown("---")
        st.subheader("✨ Top 5 Similar Fashion Items")
        
        # Create columns for recommendations
        cols = st.columns(5)
        
        for idx, (img_path, distance) in enumerate(similar_items):
            with cols[idx]:
                try:
                    # Load and display image
                    if os.path.exists(img_path):
                        rec_img = Image.open(img_path)
                        st.image(rec_img, use_container_width=True)
                        
                        # Display similarity score
                        similarity = (1 - distance) * 100  # Convert distance to similarity percentage
                        st.metric(
                            f"Match #{idx + 1}",
                            f"{similarity:.1f}%",
                            help="Cosine similarity score"
                        )
                        
                        # Display filename
                        st.caption(os.path.basename(img_path))
                    else:
                        st.error(f"Image not found: {img_path}")
                
                except Exception as e:
                    st.error(f"Error loading image: {str(e)}")
        
        st.markdown("---")
        st.success("✅ Recommendations generated successfully!")
    
    else:
        # Instructions when no file is uploaded
        st.info("👆 Upload a fashion image above to get started!")
        
        # Optional: Show sample images from dataset
        st.subheader("📚 Sample Images from Dataset")
        
        # Display first 5 images from dataset as examples
        sample_cols = st.columns(5)
        for idx, img_path in enumerate(filenames[:5]):
            with sample_cols[idx]:
                try:
                    if os.path.exists(img_path):
                        sample_img = Image.open(img_path)
                        st.image(sample_img, use_container_width=True)
                        st.caption(os.path.basename(img_path))
                except:
                    pass
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <p>Powered by ResNet50 Transfer Learning | Built with Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
