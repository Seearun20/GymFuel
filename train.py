import numpy as np
import pickle
import pandas as pd
from PIL import Image
from pathlib import Path
import time
from models import Model, Conv2D, MaxPooling2D, ReLU, Dense, BatchNorm1D 


# --- CONFIG ---
DATASET_ROOT = Path("dataset")
TRAIN_CSV = DATASET_ROOT / "text" / "train.csv"
MODEL_PATH = "custom_cnn_model_clf.pkl" 

# Training Configuration
EPOCHS = 20
N_BATCH = 8
LEARNING_RATE = 1e-3
H, W = 32, 32

# Global variable to store class mapping after data load
CLASS_TO_IDX = {} 
NUM_CLASSES = 0

# --- LOSS FUNCTION (Softmax & Cross-Entropy) ---

def loss_cross_entropy(Y_pred, Y_true_indices):
    """Calculates Softmax Cross-Entropy Loss and its gradient dL/dY_pred (dZ)."""
    # Stabilized Softmax for numerical stability
    exp_scores = np.exp(Y_pred - np.max(Y_pred, axis=1, keepdims=True))
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
    
    # Cross-Entropy Loss
    N = Y_true_indices.shape[0]
    correct_logprobs = -np.log(probs[range(N), Y_true_indices.astype(int)] + 1e-12)
    loss = np.sum(correct_logprobs) / N
    
    # Gradient dL/dY_pred (dZ)
    dY_pred = probs
    dY_pred[range(N), Y_true_indices.astype(int)] -= 1
    dY_pred /= N
    
    # Accuracy calculation for logging
    predictions = np.argmax(probs, axis=1)
    accuracy = np.mean(predictions == Y_true_indices)
    
    return loss, dY_pred, accuracy # Returns 3 values


# --- DATA LOADING & PREPROCESSING (Unchanged) ---

def load_and_preprocess_batch_classifier(df_batch, target_size):
    """Loads images, resizes, normalizes, and converts labels to indices."""
    image_list = []
    labels_list = []
    
    for _, row in df_batch.iterrows():
        try:
            img_path = Path(row['filepath']) 
            
            if not img_path.exists():
                continue

            img = Image.open(img_path).convert("RGB")
            img = img.resize(target_size, resample=Image.BILINEAR)
            arr = np.array(img).astype("float32")
            x_processed = (arr / 255.0).transpose(2, 0, 1)
            image_list.append(x_processed)
            
            label_index = CLASS_TO_IDX[row['label']]
            labels_list.append(label_index)

        except Exception as e:
            continue
            
    if not image_list:
        return np.array([]), np.array([])

    X_input = np.array(image_list)
    Y_train_clf = np.array(labels_list)
    
    return X_input, Y_train_clf


# --- MODEL PERSISTENCE FUNCTIONS (Unchanged) ---
def save_model(model, filepath):
    """Saves the entire custom Model instance using pickle."""
    print(f"\nSaving model to {filepath}...")
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print("Model saved successfully.")

def load_model(filepath):
    """Loads a custom Model instance using pickle."""
    print(f"Loading model from {filepath}...")
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully.")
    return model


# --- MAIN EXECUTION ---
if __name__ == "__main__":
    
    # --- 1. DATA PREPARATION ---
    try:
        train_df = pd.read_csv(TRAIN_CSV)
        if 'label' not in train_df.columns:
            print("FATAL ERROR: 'label' column required for classification not found in train.csv.")
            exit()
            
        unique_labels = train_df['label'].unique()
        CLASS_TO_IDX = {label: i for i, label in enumerate(unique_labels)}
        NUM_CLASSES = len(unique_labels)
        
        print(f"Dataset loaded with {len(train_df)} samples.")
        print(f"Classes found ({NUM_CLASSES}): {list(CLASS_TO_IDX.keys())}")
        
    except Exception as e:
        print(f"FATAL ERROR during data loading/mapping: {e}. Exiting.")
        exit()


    # --- 2. DEFINE DEEPER ARCHITECTURE ---
    
    cnn_model = Model([
        # Block 1: CONV -> BN -> RELU -> MAXPOOL (Output HxW = 16x16, C=16)
        Conv2D(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1),
        BatchNorm1D(num_features=16),
        ReLU(),
        MaxPooling2D(pool_size=2, stride=2), 
        
        # Block 2: CONV -> BN -> RELU -> MAXPOOL (Output HxW = 8x8, C=32)
        Conv2D(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
        BatchNorm1D(num_features=32),
        ReLU(),
        MaxPooling2D(pool_size=2, stride=2), 
        
        # Block 3: CONV -> BN -> RELU -> MAXPOOL (Output HxW = 4x4, C=64)
        Conv2D(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
        BatchNorm1D(num_features=64),
        ReLU(),
        MaxPooling2D(pool_size=2, stride=2), 
        
        # FLATTEN -> DENSE (Input size is 64 * 4 * 4 = 1024)
        Dense(input_size=64 * 4 * 4, output_size=NUM_CLASSES)
    ])
    
    print("--- DEEPER Model Structure Initialized for Classification ---")
    print(f"Starting Training: {EPOCHS} Epochs, Batch Size {N_BATCH}, LR {LEARNING_RATE}")

    # --- 3. START REAL TRAINING LOOP ---
    for epoch in range(EPOCHS):
        start_time = time.time()
        total_loss = 0
        total_accuracy = 0
        
        df_shuffled = train_df.sample(frac=1).reset_index(drop=True)
        num_batches = int(np.ceil(len(df_shuffled) / N_BATCH))
        
        for batch_idx in range(num_batches):
            df_batch = df_shuffled.iloc[batch_idx*N_BATCH : (batch_idx+1)*N_BATCH]
            X_input, Y_train_clf = load_and_preprocess_batch_classifier(df_batch, target_size=(H, W))
            
            if X_input.size == 0:
                continue

            # --- FORWARD PASS ---
            Y_pred = cnn_model.forward(X_input)
            
            # --- LOSS & BACKWARD PASS ---
            # FIXED: Correctly unpack 3 values from loss_cross_entropy
            loss, dZ_final, accuracy = loss_cross_entropy(Y_pred, Y_train_clf)
            total_loss += loss
            total_accuracy += accuracy

            # 1. Backprop through Dense Layer (Layer -1)
            dZ = cnn_model.layers[-1].backward(dZ_final)
            
            # CRITICAL RESHAPE STEP: dZ is (N, D_in). Convert back to (N, C, H, W) 
            N = dZ.shape[0]
            C, H_final, W_final = 64, 4, 4 
            dZ = dZ.reshape(N, C, H_final, W_final)
            
            # 2. Backprop through remaining layers in reverse order (up to layer -2)
            for layer in reversed(cnn_model.layers[:-1]):
                dZ = layer.backward(dZ)

            # --- UPDATE WEIGHTS ---
            cnn_model.update(LEARNING_RATE) 
            
            if (batch_idx + 1) % 10 == 0 or batch_idx == num_batches - 1:
                predicted_index = np.argmax(Y_pred[0])
                predicted_label = list(CLASS_TO_IDX.keys())[predicted_index] if predicted_index < len(CLASS_TO_IDX) else "Unknown"
                
                print(f"Epoch {epoch+1}/{EPOCHS}, Batch {batch_idx+1}/{num_batches}, Loss (CE): {loss:.4f}, Accuracy: {accuracy:.2f}")
                print(f"  Sample Target: {df_batch['label'].iloc[0]}, Predicted: {predicted_label}")


        end_time = time.time()
        avg_loss = total_loss / num_batches
        avg_accuracy = total_accuracy / num_batches
        print(f"\n--- Epoch {epoch+1} Finished ---")
        print(f"Average Loss (CE): {avg_loss:.4f}, Average Accuracy: {avg_accuracy:.2f}, Time: {end_time - start_time:.2f}s")
    
    # --- 4. MODEL SAVING ---
    save_model(cnn_model, MODEL_PATH)