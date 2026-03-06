# AirIMU Data Flow Documentation

## 1. MODEL INPUT FORMAT

### Training/Evaluation Input (from DataLoader)
The model receives 3 dictionaries per batch:

#### **`data` dictionary:**
```python
{
    'dt': Tensor[B, F],           # Time deltas between frames (seconds)
    'acc': Tensor[B, F, 3],       # Raw accelerometer readings (m/s²)
    'gyro': Tensor[B, F, 3],      # Raw gyroscope readings (rad/s)
    'rot': Tensor[B, F, 4],       # Ground truth rotation (SO3, for gravity compensation)
}
```
- **B**: Batch size (e.g., 128)
- **F**: Frame/sequence length (e.g., 1000)

#### **`init_state` dictionary:**
```python
{
    'init_pos': Tensor[B, 1, 3],  # Initial position (meters)
    'init_rot': Tensor[B, 1, 4],  # Initial rotation (SO3 quaternion)
    'init_vel': Tensor[B, 1, 3],  # Initial velocity (m/s)
}
```

#### **`label` dictionary (ground truth):**
```python
{
    'gt_pos': Tensor[B, F, 3],    # Ground truth positions
    'gt_rot': Tensor[B, F, 4],    # Ground truth rotations (SO3)
    'gt_vel': Tensor[B, F, 3],    # Ground truth velocities
}
```

---

## 2. MODEL OUTPUT FORMAT

### **`forward()` output (integrated state):**
```python
{
    # Integrated states (from IMU preintegration)
    'pos': Tensor[B, F, 3],              # Predicted positions
    'vel': Tensor[B, F, 3],              # Predicted velocities  
    'rot': Tensor[B, F, 4],              # Predicted rotations (SO3)
    'cov': Tensor[B, F, 9, 9],           # Covariance matrices (if propcov=True)
    
    # Network predictions
    'correction_acc': Tensor[B, F, 3],   # Accelerometer corrections
    'correction_gyro': Tensor[B, F, 3],  # Gyroscope corrections
    'corrected_acc': Tensor[B, F, 3],    # Corrected accelerometer
    'corrected_gyro': Tensor[B, F, 3],   # Corrected gyroscope
    
    # Uncertainty estimates (if propcov=True)
    'acc_cov': Tensor[B, F, 3],          # Acc covariance (diagonal)
    'gyro_cov': Tensor[B, F, 3],         # Gyro covariance (diagonal)
}
```

### **`inference()` output (corrections only):**
```python
{
    'correction_acc': Tensor[B, F, 3],   # Accelerometer corrections
    'correction_gyro': Tensor[B, F, 3],  # Gyroscope corrections
    'acc_cov': Tensor[B, F, 3],          # Acc uncertainty (if propcov=True)
    'gyro_cov': Tensor[B, F, 3],         # Gyro uncertainty (if propcov=True)
}
```

---

## 3. DATA WORKFLOW

### **A. Training Workflow**

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. DATA LOADING                                                 │
└─────────────────────────────────────────────────────────────────┘
    Dataset (EuRoC/KITTI/TUM)
         ↓
    Load IMU: acc[F,3], gyro[F,3], dt[F]
    Load GT: pos[F,3], rot[F,4], vel[F,3]
         ↓
    Sliding Window: [window_size=1000, step=10]
         ↓
    DataLoader: Batch[B=128]

┌─────────────────────────────────────────────────────────────────┐
│ 2. NETWORK FORWARD PASS                                         │
└─────────────────────────────────────────────────────────────────┘
    Input: acc[B,F,3], gyro[B,F,3]
         ↓
    Concatenate → [B, F, 6]
         ↓
    ┌──────────────────────────────────────┐
    │ ENCODER                              │
    │  - CNN: [B,6,F] → [B,64,F/9]       │
    │  - GRU1: [B,F/9,64] → [B,F/9,128]  │
    │  - GRU2: [B,F/9,128] → [B,F/9,256] │
    └──────────────────────────────────────┘
         ↓
    Feature: [B, F/9, 256]
         ↓
    ┌──────────────────────────────────────┐
    │ DECODER (Corrections)                │
    │  - acc_decoder: [B,F/9,256]→[B,F/9,3]│
    │  - gyro_decoder: [B,F/9,256]→[B,F/9,3]│
    └──────────────────────────────────────┘
         ↓
    Upsample to original length [B, F, 3]
         ↓
    correction_acc[B,F,3], correction_gyro[B,F,3]
         ↓
    ┌──────────────────────────────────────┐
    │ COVARIANCE DECODER (if propcov=True) │
    │  - acc_cov: exp(x-5) → [B,F,3]      │
    │  - gyro_cov: exp(x-5) → [B,F,3]     │
    └──────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│ 3. IMU CORRECTION & INTEGRATION                                 │
└─────────────────────────────────────────────────────────────────┘
    corrected_acc = acc + correction_acc
    corrected_gyro = gyro + correction_gyro
         ↓
    ┌──────────────────────────────────────┐
    │ PyPose IMUPreintegrator              │
    │  Input: corrected_acc, corrected_gyro│
    │         dt, init_state, acc_cov,     │
    │         gyro_cov, (optional: gt_rot) │
    │  Output: pos, vel, rot, cov          │
    └──────────────────────────────────────┘
         ↓
    Integrated State: pos[B,F,3], vel[B,F,3], rot[B,F,4]

┌─────────────────────────────────────────────────────────────────┐
│ 4. LOSS COMPUTATION                                             │
└─────────────────────────────────────────────────────────────────┘
    Compare: predicted vs ground truth
         ↓
    pos_loss = Huber(pos - gt_pos) × 1e2
    vel_loss = Huber(vel - gt_vel) × 1e1
    rot_loss = Huber(Log(rot⁻¹ × gt_rot)) × 1e3
         ↓
    (if propcov=True)
    cov_loss = (error²/cov + log(cov)) × 1e-4
         ↓
    total_loss = pos_loss + vel_loss + rot_loss + cov_loss
         ↓
    Backpropagation → Update weights
```

### **B. Inference Workflow**

```
┌─────────────────────────────────────────────────────────────────┐
│ INFERENCE MODE (inference.py)                                   │
└─────────────────────────────────────────────────────────────────┘
    Load trained model checkpoint
         ↓
    Load full sequence (no sliding window)
         ↓
    network.inference(data)
         ↓
    Output: correction_acc, correction_gyro, acc_cov, gyro_cov
         ↓
    Save to net_output.pickle
```

### **C. Evaluation Workflow**

```
┌─────────────────────────────────────────────────────────────────┐
│ EVALUATION MODE (evaluate_state.py)                             │
└─────────────────────────────────────────────────────────────────┘
    Load net_output.pickle
         ↓
    Apply corrections to raw IMU
         ↓
    ┌──────────────────────────────────────┐
    │ Two Integration Modes:               │
    │  1. gtinit=True: Reset each segment  │
    │  2. gtinit=False: Continuous         │
    └──────────────────────────────────────┘
         ↓
    Integrate corrected IMU → trajectory
         ↓
    Compute metrics:
      - ATE/AOE/AVE (Absolute errors)
      - RTE/ROE/RVE (Relative errors)
      - RMSE for all metrics
         ↓
    Save results.json + visualizations
```

---

## 4. KEY DATA TRANSFORMATIONS

### **Encoder Processing:**
```
Raw IMU [B, F=1000, 6] 
    → CNN stride=3 [B, F/9≈111, 64]
    → GRU [B, F/9, 256]
```

### **Decoder Upsampling (CodeNet specific):**
```
Features [B, F/9, 256]
    → Decode to [B, F/9, 3]
    → _update() spreads each feature to 9 frames
    → Output [B, F, 3]
```

### **Rotation Representation:**
- **Storage**: SO3 quaternion [x, y, z, w] (4D)
- **Loss computation**: Lie algebra log space (3D)
- **Formula**: `error = Log(pred_rot⁻¹ × gt_rot)`

### **Covariance:**
- **Network output**: log-space values
- **Actual cov**: `exp(network_output - 5)` (ensures positive, small values)
- **Full cov matrix**: 9×9 (3 rot + 3 vel + 3 pos), but only diagonal predicted

---

## 5. TYPICAL TENSOR SHAPES

| Stage | Tensor | Shape | Description |
|-------|--------|-------|-------------|
| **Input** | acc, gyro | [128, 1000, 3] | Batch of 128, 1000 frames |
| **Encoder** | CNN output | [128, 111, 64] | Downsampled by ~9× |
| **Encoder** | GRU output | [128, 111, 256] | Feature vectors |
| **Decoder** | corrections | [128, 1000, 3] | Upsampled back |
| **Integration** | pos/vel/rot | [128, 1000, 3/4] | Integrated states |
| **Covariance** | cov matrix | [128, 1000, 9, 9] | Full covariance |
| **Loss** | sampled | [128, 20, 3] | Every 50th frame |

---

## 6. CONFIGURATION IMPACT

### **Key Config Parameters:**

```python
# Training config
batch_size: 128              # Batch dimension B
window_size: 1000            # Sequence length F
sampling: 50                 # Loss computed every 50 frames
propcov: True                # Enable uncertainty prediction
gtrot: True                  # Use GT rotation for gravity compensation

# Loss weights
pos_weight: 1e2
vel_weight: 1e1
rot_weight: 1e3
cov_weight: 1e-4
```

---

## 7. SUMMARY

**Input**: Raw IMU (acc, gyro) + initial state  
**Process**: CNN+GRU encoder → Correction decoder → IMU integration  
**Output**: Corrected trajectory (pos, vel, rot) + uncertainty (cov)  
**Training**: Compare with GT, backprop weighted multi-task loss  
**Inference**: Generate corrections for full sequences  
**Evaluation**: Integrate corrections, compute trajectory errors
