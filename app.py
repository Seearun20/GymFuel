import streamlit as st
import numpy as np
import pandas as pd
import pickle
from PIL import Image
from pathlib import Path

# IMPORTANT: Ensure your models.py file is in the same directory
from models import Model, Conv2D, MaxPooling2D, ReLU, Dense, BatchNorm1D 


# --- CONFIGURATIONS ---

# Define the paths for both classification and regression models
MODEL_PATHS = {
    "Classification (10 Classes)": "custom_cnn_model_clf.pkl",
    "Regression (3 Targets)": "custom_cnn_model_reg.pkl",
    "Combined Models (CLF + REG)": "DUAL_LOAD_FLAG", # Flag to signal loading both models
}

# Classification Config
CLASS_NAMES = [
    'cup_cakes', 'chicken_wings', 'deviled_eggs', 'donuts', 
    'french_fries', 'fried_rice', 'hamburger', 'ice_cream', 
    'pizza', 'samosa'
]

# Regression Config (Using common scaling factors)
REGRESSION_SCALES = np.array([1000.0, 100.0, 100.0]) # Calories, Protein, Fat
TARGET_NAMES = ["Calories (kcal)", "Protein (g)", "Fat (g)"]

# Image target size (matches training)
H, W = 32, 32


def load_single_model(path: str):
    """Loads a single pickled custom Model instance."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {path}. Have you run train.py?")
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model


def softmax(x):
    """Numerically stable softmax implementation."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)


def preprocess_image(pil_img: Image.Image, target_size=(H, W)):
    """Resize, normalize and reshape to model input (N, C, H, W)."""
    img = pil_img.convert("RGB").resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0  # (H, W, C)
    arr = arr.transpose(2, 0, 1)  # (C, H, W)
    arr = arr[None, ...]  # add batch dim -> (1, C, H, W)
    return arr


def run_inference(model, X_input):
    """Run the forward pass and return raw model logits/predictions."""
    # Set Batch Norm layers to inference mode if they exist
    for layer in model.layers:
        if isinstance(layer, BatchNorm1D):
            layer.is_training = False 

    # forward through all layers (forward handles implicit flattening before Dense)
    Y_output = model.forward(X_input)
    
    # Y_output is shape (1, N_CLASSES) or (1, N_TARGETS)
    return Y_output[0] # Return the raw output vector (shape N)


# --- Streamlit UI ---
st.set_page_config(page_title="Food Model Inference", layout="centered")
st.title("🍽️ Custom CNN Food Model Inference")
st.write("Select a model type, upload an image, and see the prediction.")

# --- Model Selection in Sidebar ---
st.sidebar.header("Model Selection")
selected_model_key = st.sidebar.selectbox(
    "Select Model Type:",
    options=list(MODEL_PATHS.keys())
)

is_combined = selected_model_key == "Combined Models (CLF + REG)"

# Determine file paths for display
if is_combined:
    st.sidebar.info(f"Loading CLF: `{MODEL_PATHS['Classification (10 Classes)']}` and REG: `{MODEL_PATHS['Regression (3 Targets)']}`")
else:
    model_file = MODEL_PATHS[selected_model_key]
    st.sidebar.info(f"File: `{model_file}`")


# Check if model state exists in session state (for auto-loading)
if 'model_state' not in st.session_state:
    st.session_state['model_state'] = None
    
model_state = st.session_state['model_state']

def load_all_models(model_key, model_paths):
    """Handles loading either single or dual models and stores result in session state."""
    
    if model_key == "Combined Models (CLF + REG)":
        clf_file = model_paths["Classification (10 Classes)"]
        reg_file = model_paths["Regression (3 Targets)"]
        
        try:
            clf_model = load_single_model(clf_file)
            reg_model = load_single_model(reg_file)
            st.session_state['model_state'] = {"clf": clf_model, "reg": reg_model, "type": "combined"}
            st.sidebar.success("Both Classification and Regression models loaded!")
            return True
        except FileNotFoundError as e:
            st.session_state['model_state'] = None
            st.sidebar.error(f"Failed to load a model file: {e}")
            return False
        except Exception as e:
            st.session_state['model_state'] = None
            st.sidebar.error(f"Error loading combined models: {e}")
            return False
    else:
        model_file = model_paths[model_key]
        try:
            model = load_single_model(model_file)
            model_type = "Classification" if "Classification" in model_key else "Regression"
            st.session_state['model_state'] = {"model": model, "type": model_type}
            st.sidebar.success(f"Model loaded successfully for {model_key}!")
            return True
        except Exception as e:
            st.session_state['model_state'] = None
            st.sidebar.error(f"Error loading single model: {e}")
            return False

load_btn = st.sidebar.button("Load model")

if load_btn:
    load_all_models(selected_model_key, MODEL_PATHS)


# --- Image Uploader and Inference Execution ---

# Allow uploading an image
uploaded_file = st.file_uploader("Upload a food image (JPEG/PNG)", type=["jpg", "jpeg", "png"])

# Get current model state
current_model_state = st.session_state['model_state']

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Input Image", use_column_width=True)

    # Auto-load model if not explicitly loaded
    if current_model_state is None:
        st.info("Attempting auto-load...")
        if load_all_models(selected_model_key, MODEL_PATHS):
            current_model_state = st.session_state['model_state']
        else:
            st.warning("Please load the models manually via the sidebar button.")
            
    if current_model_state is not None:
        try:
            X = preprocess_image(image, target_size=(H, W))
            
            # -------------------------------------------------------------
            # --- Inference and Output Display ---
            # -------------------------------------------------------------
            
            if current_model_state['type'] == "combined":
                st.subheader("Combined Model Predictions")
                
                clf_model = current_model_state['clf']
                reg_model = current_model_state['reg']
                
                # Run Inference for both models
                Y_clf_raw = run_inference(clf_model, X)
                Y_reg_raw = run_inference(reg_model, X)

                col_clf, col_reg = st.columns(2)
                
                with col_clf:
                    st.markdown("##### 🍔 Classification Result")
                    Y_probs = softmax(Y_clf_raw)
                    predicted_index = np.argmax(Y_probs)
                    predicted_class = CLASS_NAMES[predicted_index]
                    confidence = Y_probs[predicted_index]

                    st.metric(
                        label="Predicted Food", 
                        value=predicted_class.replace('_', ' ').title(), 
                        delta=f"{confidence:.2%} Confidence"
                    )
                    st.progress(confidence, text="Confidence Level")
                    
                    if st.checkbox("Show all probabilities", key="clf_probs"):
                        prob_df = pd.DataFrame({
                            "Class": [name.replace('_', ' ').title() for name in CLASS_NAMES],
                            "Probability": Y_probs
                        }).sort_values(by="Probability", ascending=False).reset_index(drop=True)
                        st.dataframe(prob_df, hide_index=True)

                with col_reg:
                    st.markdown("##### ⚖️ Regression Result (Nutrition)")
                    
                    # Denormalize the predictions
                    pred_denorm = Y_reg_raw * REGRESSION_SCALES
                    
                    # Check for output size consistency for safety
                    if Y_reg_raw.shape[0] != len(REGRESSION_SCALES):
                         st.error(f"Error: Regression model output shape is {Y_reg_raw.shape}. Expected {len(REGRESSION_SCALES)}.")
                    else:
                        st.metric(TARGET_NAMES[0], f"{pred_denorm[0]:.1f}")
                        st.metric(TARGET_NAMES[1], f"{pred_denorm[1]:.2f}")
                        st.metric(TARGET_NAMES[2], f"{pred_denorm[2]:.2f}")
                        
                    if st.checkbox("Show raw normalized outputs", key="reg_raw"):
                        st.json({
                            "Normalized_Calories": f"{Y_reg_raw[0]:.4f}",
                            "Normalized_Protein": f"{Y_reg_raw[1]:.4f}",
                            "Normalized_Fat": f"{Y_reg_raw[2]:.4f}",
                        })


            else:
                # --- Single Model Output (Existing Logic) ---
                model_type = current_model_state['type']
                st.subheader(f"Prediction ({model_type})")
                
                model_to_use = current_model_state['model']
                Y_raw_output = run_inference(model_to_use, X)

                if model_type == "Classification":
                    # Classification Output
                    Y_probs = softmax(Y_raw_output)
                    predicted_index = np.argmax(Y_probs)
                    predicted_class = CLASS_NAMES[predicted_index]
                    confidence = Y_probs[predicted_index]

                    st.metric(
                        label="Predicted Food", 
                        value=predicted_class.replace('_', ' ').title(), 
                        delta=f"{confidence:.2%} Confidence"
                    )
                    st.progress(confidence, text="Confidence Level")

                    if st.checkbox("Show all class probabilities"):
                        prob_df = pd.DataFrame({
                            "Class": [name.replace('_', ' ').title() for name in CLASS_NAMES],
                            "Probability": Y_probs
                        }).sort_values(by="Probability", ascending=False).reset_index(drop=True)
                        st.dataframe(prob_df, hide_index=True)


                elif model_type == "Regression":
                    # Regression Output
                    if Y_raw_output.shape[0] != len(REGRESSION_SCALES):
                         st.error(f"Inference error: Expected {len(REGRESSION_SCALES)} regression targets, but model output shape is {Y_raw_output.shape}.")
                    else:
                        pred_denorm = Y_raw_output * REGRESSION_SCALES

                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric(TARGET_NAMES[0], f"{pred_denorm[0]:.1f}")
                        with col2:
                            st.metric(TARGET_NAMES[1], f"{pred_denorm[1]:.2f}")
                        with col3:
                            st.metric(TARGET_NAMES[2], f"{pred_denorm[2]:.2f}")
                            
                        if st.checkbox("Show raw normalized outputs (0-1 range)"):
                            st.json({
                                "Normalized_Calories": f"{Y_raw_output[0]:.4f}",
                                "Normalized_Protein": f"{Y_raw_output[1]:.4f}",
                                "Normalized_Fat": f"{Y_raw_output[2]:.4f}",
                            })


        except Exception as e:
            st.error(f"Inference error during model run: {e}")
            st.warning("Ensure the loaded model matches the expected output shape (3 for Reg, 10 for Clf).")