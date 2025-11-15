import numpy as np
from numpy.lib.stride_tricks import as_strided
import pickle
import pandas as pd
from PIL import Image
from pathlib import Path
import time

# --- CONFIG ---
WEIGHT_DECAY = 1e-4
# Placeholder for definitions not provided in the prompt's context
DATASET_ROOT = Path(__file__).parent 
TARGET_COLUMNS = ['Calories', 'Protein', 'Fat'] 


# --- CORE UTILITIES ---

def im2col(input_data, filter_h, filter_w, stride=1, pad=0):
    """ Converts image tensor to column matrix (im2col). """
    N, C, H, W = input_data.shape
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1
    img = np.pad(input_data, [(0, 0), (0, 0), (pad, pad), (pad, pad)], 'constant')
    shape = (N, C, out_h, out_w, filter_h, filter_w)
    strides = (img.strides[0], img.strides[1], stride * img.strides[2], stride * img.strides[3], img.strides[2], img.strides[3])
    cols = as_strided(img, shape=shape, strides=strides)
    cols = cols.transpose(0, 2, 3, 1, 4, 5).reshape(N * out_h * out_w, -1)
    return cols

def col2im(cols, input_shape, filter_h, filter_w, stride=1, pad=0):
    """ Inverse operation of im2col (col2im). """
    N, C, H, W = input_shape
    H_padded, W_padded = H + 2 * pad, W + 2 * pad
    img = np.zeros((N, C, H_padded, W_padded), dtype=cols.dtype)
    out_h = (H + 2 * pad - filter_h) // stride + 1
    out_w = (W + 2 * pad - filter_w) // stride + 1
    cols = cols.reshape(N, out_h, out_w, C, filter_h, filter_w).transpose(0, 3, 1, 2, 4, 5)
    
    for n in range(N):
        for i in range(out_h):
            for j in range(out_w):
                h_start, w_start = i * stride, j * stride
                h_end, w_end = h_start + filter_h, w_start + filter_w
                img[n, :, h_start:h_end, w_start:w_end] += cols[n, :, i, j]

    if pad == 0:
        return img
    return img[:, :, pad:H_padded-pad, pad:W_padded-pad]

def load_and_preprocess_batch(df_batch, target_size=(32, 32)):
    """ Loads images and returns regression targets (Calories, Protein, Fat). """
    batch_size = len(df_batch)
    X_batch = np.zeros((batch_size, 3, target_size[0], target_size[1]), dtype=np.float32)
    Y_batch_reg = df_batch[TARGET_COLUMNS].values.astype(np.float32)

    valid_indices = []
    
    for idx, (i, row) in enumerate(df_batch.iterrows()):
        try:
            img_path = Path(row['filepath']) 
            
            if not img_path.is_absolute() and not img_path.is_relative_to(DATASET_ROOT):
                img_path = DATASET_ROOT.parent / img_path 

            img = Image.open(img_path).convert('RGB')
            img = img.resize(target_size)
            img_array = np.array(img, dtype=np.float32)
            
            X_batch[idx] = (img_array / 255.0).transpose(2, 0, 1)
            valid_indices.append(idx)
        
        except FileNotFoundError:
            print(f"Warning: File not found at {img_path}. Skipping batch entry.")
        except Exception as e:
            print(f"Error processing {img_path}: {e}. Skipping batch entry.")

    X_batch = X_batch[valid_indices]
    Y_batch_reg = Y_batch_reg[valid_indices]
    
    return X_batch, Y_batch_reg


# --- LAYER DEFINITIONS ---

class Layer:
    """Base layer class."""
    def forward(self, input_data):
        raise NotImplementedError
    
    def backward(self, output_gradient):
        raise NotImplementedError
    
    def update(self, learning_rate):
        pass

class Conv2D(Layer):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        # He initialization
        limit = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.W = np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * limit
        self.B = np.zeros((out_channels, 1))
        self.dW = None
        self.dB = None
        self.X = None
        self.X_col = None
        
    def forward(self, X):
        self.X = X
        N, C, H, W = X.shape
        FH, FW = self.kernel_size, self.kernel_size
        H_out = (H + 2 * self.padding - FH) // self.stride + 1
        W_out = (W + 2 * self.padding - FW) // self.stride + 1
        
        self.X_col = im2col(X, FH, FW, self.stride, self.padding)
        W_row = self.W.reshape(self.out_channels, -1)
        
        Z_col = np.dot(W_row, self.X_col.T) + self.B
        
        Z = Z_col.T.reshape(N, H_out, W_out, self.out_channels).transpose(0, 3, 1, 2)
        return Z

    def backward(self, dZ):
        N, F, H_out, W_out = dZ.shape
        FH, FW = self.kernel_size, self.kernel_size
        
        self.dB = np.sum(dZ, axis=(0, 2, 3)).reshape(F, 1)
        
        dZ_row = dZ.transpose(0, 2, 3, 1).reshape(N * H_out * W_out, F)
        self.dW = np.dot(dZ_row.T, self.X_col)
        self.dW = self.dW.reshape(self.W.shape)
        
        W_row = self.W.reshape(F, -1)
        dX_col = np.dot(dZ_row, W_row)
        dX = col2im(dX_col, self.X.shape, FH, FW, self.stride, self.padding)
        return dX
    
    def update(self, learning_rate):
        # Apply L2 Regularization (Weight Decay)
        self.W -= learning_rate * (self.dW + WEIGHT_DECAY * self.W)
        self.B -= learning_rate * self.dB

class MaxPooling2D(Layer):
    def __init__(self, pool_size, stride):
        self.pool_size = pool_size
        self.stride = stride
        self.X = None
        self.max_indices = None 

    def forward(self, X):
        self.X = X
        N, C, H, W = X.shape
        pool_h, pool_w = self.pool_size, self.pool_size
        H_out = (H - pool_h) // self.stride + 1
        W_out = (W - pool_w) // self.stride + 1
        out = np.zeros((N, C, H_out, W_out))
        self.max_indices = np.zeros(X.shape) 

        for i in range(H_out):
            for j in range(W_out):
                h_start, w_start = i * self.stride, j * self.stride
                h_end, w_end = h_start + pool_h, w_start + pool_w
                patch = X[:, :, h_start:h_end, w_start:w_end]
                max_val = np.max(patch, axis=(2, 3), keepdims=True)
                out[:, :, i, j] = max_val.squeeze()
                
                max_indices_mask = (patch == max_val)
                self.max_indices[:, :, h_start:h_end, w_start:w_end] = max_indices_mask.astype(float)
        return out

    def backward(self, dZ):
        # dZ must be 4D here: (N, C, H_out, W_out)
        N, C, H, W = self.X.shape
        pool_h, pool_w = self.pool_size, self.pool_size
        dX = np.zeros(self.X.shape)
        dZ_h, dZ_w = dZ.shape[2], dZ.shape[3]

        for i in range(dZ_h):
            for j in range(dZ_w):
                h_start, w_start = i * self.stride, j * self.stride
                h_end, w_end = h_start + pool_h, w_start + pool_w
                
                dZ_slice = dZ[:, :, i, j][:, :, None, None]
                mask_patch = self.max_indices[:, :, h_start:h_end, w_start:w_end]
                
                dZ_expanded = dZ_slice * mask_patch
                dX[:, :, h_start:h_end, w_start:w_end] += dZ_expanded
        return dX

class BatchNorm1D(Layer):
    """ Custom 1D Batch Normalization layer for (N, C, H, W) post-Conv. """
    def __init__(self, num_features, epsilon=1e-5, momentum=0.9):
        self.gamma = np.ones((1, num_features))
        self.beta = np.zeros((1, num_features))
        self.epsilon = epsilon
        self.momentum = momentum
        
        self.running_mean = np.zeros((1, num_features))
        self.running_var = np.zeros((1, num_features))
        
        self.X_col = None
        self.X_mu = None 
        self.sqrt_var = None
        self.X_norm = None
        self.input_shape = None
        
        self.is_training = True 
        
    def forward(self, X):
        self.input_shape = X.shape
        
        # Flatten (N, C, H, W) to (N*H*W, C) if 4D
        if X.ndim == 4:
            N, C, H, W = X.shape
            X_flat = X.transpose(0, 2, 3, 1).reshape(N * H * W, C)
            self.X_col = X_flat
        else:
            X_flat = X
            self.X_col = X_flat
        
        N_flat = X_flat.shape[0]
        
        if self.is_training:
            mu = np.mean(X_flat, axis=0, keepdims=True)
            var = np.var(X_flat, axis=0, keepdims=True)
            
            self.running_mean = self.momentum * self.running_mean + (1 - self.momentum) * mu
            self.running_var = self.momentum * self.running_var + (1 - self.momentum) * var
            
            sqrt_var = np.sqrt(var + self.epsilon)
            X_norm = (X_flat - mu) / sqrt_var
            
            self.X_mu = X_flat - mu
            self.sqrt_var = sqrt_var
            self.X_norm = X_norm
            
        else:
            sqrt_var = np.sqrt(self.running_var + self.epsilon)
            X_norm = (X_flat - self.running_mean) / sqrt_var

        out_flat = self.gamma * X_norm + self.beta

        # Reshape back to original shape if input was 4D
        if X.ndim == 4:
            out = out_flat.reshape(N, H, W, C).transpose(0, 3, 1, 2)
        else:
            out = out_flat
            
        return out

    def backward(self, dZ):
        N_flat = self.X_col.shape[0]
        C = self.X_col.shape[1]
        
        # Reshape dZ if coming from 4D
        if dZ.ndim == 4:
            dZ_flat = dZ.transpose(0, 2, 3, 1).reshape(N_flat, C)
        else:
            dZ_flat = dZ
        
        self.dB = np.sum(dZ_flat, axis=0, keepdims=True)
        self.dW = np.sum(dZ_flat * self.X_norm, axis=0, keepdims=True)
        
        dX_norm = dZ_flat * self.gamma
        dvar = np.sum(dX_norm * self.X_mu * (-0.5) * (self.sqrt_var**(-3)), axis=0, keepdims=True)
        dmu = np.sum(dX_norm * (-1 / self.sqrt_var), axis=0, keepdims=True) + dvar * np.sum(-2 * self.X_mu, axis=0, keepdims=True) / N_flat
        dX_flat = dX_norm * (1 / self.sqrt_var) + dvar * 2 * self.X_mu / N_flat + dmu / N_flat
        
        # Reshape dX back to original shape if input was 4D
        if self.input_shape[0] == N_flat: 
             return dX_flat
        else:
             N, C, H, W = self.input_shape
             dX = dX_flat.reshape(N, H, W, C).transpose(0, 3, 1, 2)
             return dX
    
    def update(self, learning_rate):
        self.gamma -= learning_rate * self.dW
        self.beta -= learning_rate * self.dB
        
class ReLU(Layer):
    def forward(self, X):
        self.X = X
        return np.maximum(0, X)
    
    def backward(self, dZ):
        return dZ * (self.X > 0).astype(float)

class Dense(Layer):
    def __init__(self, input_size, output_size):
        self.W = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.B = np.zeros(output_size)
        self.X = None
        self.dW = None
        self.dB = None
        
    def forward(self, X):
        self.X = X
        return np.dot(X, self.W) + self.B
    
    def backward(self, dZ):
        self.dW = np.dot(self.X.T, dZ)
        self.dB = np.sum(dZ, axis=0)
        dX = np.dot(dZ, self.W.T)
        return dX
    
    def update(self, learning_rate):
        # Apply L2 Regularization (Weight Decay)
        self.W -= learning_rate * (self.dW + WEIGHT_DECAY * self.W)
        self.B -= learning_rate * self.dB

class Model:
    def __init__(self, layers):
        self.layers = layers
        
    def forward(self, X):
        for layer in self.layers:
            # Handle flattening implicitly before the first Dense layer
            if isinstance(layer, Dense) and X.ndim == 4:
                X = X.reshape(X.shape[0], -1)
            X = layer.forward(X)
        return X

    def backward(self, dZ):
        # NOTE: Model.backward is now only used for the sequential backprop 
        # of the Conv/Pool layers. The Dense layer is handled in train.py 
        # to manage the critical 2D -> 4D reshape.
        for layer in reversed(self.layers):
             dZ = layer.backward(dZ)

    def update(self, learning_rate):
        for layer in self.layers:
            layer.update(learning_rate)

    def loss(self, Y_pred, Y_true):
        N = Y_true.shape[0]
        loss = np.sum((Y_pred - Y_true)**2) / N
        dY_pred = 2.0 * (Y_pred - Y_true) / N
        return loss, dY_pred