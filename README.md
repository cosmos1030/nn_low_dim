# Neural Network SVD Reconstruction Analysis

## 1. Files Overview

### Core Scripts (Run in this order):
1. **`train.py`** - Trains neural network and saves models for each epoch
2. **`reconstruct.py`** - Performs SVD reconstruction using different methods 
3. **`rank_analysis.py`** - Creates plots showing accuracy vs rank k
4. **`epoch_analysis.py`** - Creates plots showing accuracy vs training epochs
5. **`comparison_table.py`** - Creates numerical comparison tables between methods

### Support Files:
- `model.py` - Defines the neural network architecture
- `dataloader.py` - Handles data loading

## 2. Setup and Installation

```bash
pip install torch torchvision matplotlib pandas tqdm numpy
```

## 3. Execution Order

### Step 1: Train Neural Network
```bash
python train.py
```
**What it does:** Trains for 20 epochs, saves model after each epoch
**Output:** `./saved_models/model_epoch_1.pth` to `model_epoch_20.pth`, `train_accuracy.csv`, `test_accuracy.csv`
**Time:** ~30 minutes

### Step 2: Reconstruct Layers  
```bash
python reconstruct.py
```
**What it does:** Tests 4 reconstruction methods on all epochs
**Output:** CSV files in `./results/` folder with reconstruction results
**Time:** ~15 minutes

### Step 3: Analyze Results (Choose what you need)

#### Rank Analysis (How accuracy changes with SVD rank):
```bash
python rank_analysis.py --epoch 20 --methods raw vec full new
```
**Output:** `rank_plot_fc1fc2_RAW_VEC_FULL_NEW_epoch20.png`

#### Epoch Analysis (How accuracy changes during training):
```bash
python epoch_analysis.py --total_epochs 20 --recon_rank 18 --recon_method raw
```
**Output:** `epoch_combined_fc1fc2_accuracy_k18_raw.png`

#### Comparison Tables (Numerical comparison):
```bash
python comparison_table.py --epoch 20 --base_method raw --compare_methods vec full new --multi_table
```
**Output:** `table_multi_fc1fc2_raw_vs_VEC_FULL_NEW_epoch20.csv`

## 4. Command Arguments Explained

### `train.py` (No arguments needed)
- Trains for 20 epochs by default
- Uses CIFAR-10 dataset
- Saves models and accuracy files

### `reconstruct.py` Arguments:
- `--epochs 1 5 10`: Which training epochs to analyze (default: all epochs)
- `--methods raw vec full new`: Which reconstruction methods to test
  - `raw`: Basic SVD reconstruction (baseline)
  - `vec`: James-Stein estimator (vector mode)
  - `full`: James-Stein estimator (full mode)
  - `new`: Your custom method
- `--layers fc1 fc2`: Which layers to reconstruct (default: fc1 fc2)
  - `fc1`: First fully-connected layer only
  - `fc2`: Second fully-connected layer only
  - `fc3`: Third fully-connected layer only
  - `fc1 fc2`: First AND second layers together (recommended)

### `rank_analysis.py` Arguments:
- `--epoch 20`: Use model from this training epoch
- `--methods raw new`: Compare these methods in the plot
- `--layers fc1 fc2`: Analyze these layers (must match reconstruct.py)

### `epoch_analysis.py` Arguments:
- `--total_epochs 20`: Analyze all epochs from 1 to 20
- `--recon_rank 18`: Use this many SVD components (1-192 available)
- `--recon_method raw`: Use this method for reconstruction line
- `--layers fc1 fc2`: Analyze these layers

### `comparison_table.py` Arguments:
- `--epoch 20`: Use results from this epoch
- `--base_method raw`: Use this as baseline (100% reference)
- `--compare_methods vec full new`: Compare these against baseline
- `--multi_table`: Put all comparisons in one table (easier to read)
- `--ranks 1 5 10 20 50 100`: Compare at these specific SVD ranks

## 5. Understanding File Names

### Reconstruction Files:
- `recon_fc1fc2_acc_epoch20.csv`: FC1+FC2 layers, raw method, epoch 20
- `recon_fc1_vec_epoch5.csv`: FC1 layer only, vec method, epoch 5

### Plot Files:
- `rank_plot_fc1fc2_RAW_NEW_epoch20.png`: 
  - Rank analysis plot
  - FC1+FC2 layers
  - Comparing RAW vs NEW methods
  - Using epoch 20 model

### Table Files:
- `table_multi_fc1fc2_raw_vs_VEC_FULL_NEW_epoch20.csv`:
  - Multi-method comparison
  - FC1+FC2 layers  
  - RAW baseline vs VEC, FULL, NEW methods
  - Using epoch 20 results

## 6. Adding Your New Reconstruction Method

### Step 1: Find the Function
Open `reconstruct.py` and find line 64:
```python
def generate_new_method(U, S, Vh):
    # TODO: Implement your new method here
    r_max = S.shape[0]
    recons = []
    for k in range(1, r_max + 1):
        W_k = U[:, :k] @ torch.diag(S[:k]) @ Vh[:k, :]
        recons.append(W_k)
    return torch.stack(recons)
```

### Step 2: Understand the Inputs
- `U`: Left singular vectors (matrix)
- `S`: Singular values (sorted largest to smallest)
- `Vh`: Right singular vectors (matrix)
- `k`: Current rank (how many components to use)

### Step 3: Implement Your Method
Replace the function with your reconstruction logic:

**Example 1: Threshold Method**
```python
def generate_new_method(U, S, Vh):
    r_max = S.shape[0]
    recons = []
    threshold = 0.05  # Adjust this parameter
    
    for k in range(1, r_max + 1):
        # Zero out small singular values
        S_thresholded = torch.where(S[:k] > threshold, S[:k], torch.zeros_like(S[:k]))
        W_k = U[:, :k] @ torch.diag(S_thresholded) @ Vh[:k, :]
        recons.append(W_k)
    return torch.stack(recons)
```

**Example 2: Power Scaling**
```python
def generate_new_method(U, S, Vh):
    r_max = S.shape[0]
    recons = []
    power = 1.2  # Adjust this parameter
    
    for k in range(1, r_max + 1):
        # Apply power scaling to singular values
        S_powered = torch.pow(S[:k], power)
        W_k = U[:, :k] @ torch.diag(S_powered) @ Vh[:k, :]
        recons.append(W_k)
    return torch.stack(recons)
```

### Step 4: Test Your Method
```bash
# Test your new method
python reconstruct.py --methods new --epochs 20

# Compare with baseline
python rank_analysis.py --epoch 20 --methods raw new

# Get numerical comparison
python comparison_table.py --epoch 20 --base_method raw --compare_methods new --multi_table
```

### Step 5: Interpret Results
**Good signs:**
- Your NEW line is above RAW line in rank plot (higher accuracy)
- Positive values in "difference" column in comparison table
- Positive values in "improvement_%" column

**Bad signs:**
- NEW line below RAW line (worse performance)
- Negative values in difference/improvement columns

## 7. Quick Example Workflow

```bash
# 1. Train 
python train.py

# 2. Test your new method
python reconstruct.py --methods raw new --epochs 20
python rank_analysis.py --epoch 20 --methods raw new
python comparison_table.py --epoch 20 --base_method raw --compare_methods new --multi_table

# 3. Check results
# Look at: rank_plot_fc1fc2_RAW_NEW_epoch20.png
# Look at: table_multi_fc1fc2_raw_vs_NEW_epoch20.csv
# Positive improvement_% = your method is better
```