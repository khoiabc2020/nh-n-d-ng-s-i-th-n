# 📚 Hướng Dẫn Học Tập: Kidney Stone Segmentation với UNet++

## Mục Lục
1. [Tổng Quan Dự Án](#1-tổng-quan-dự-án)
2. [Kiến Thức Nền Tảng Python](#2-kiến-thức-nền-tảng-python)
3. [Deep Learning với PyTorch](#3-deep-learning-với-pytorch)
4. [Computer Vision & Image Segmentation](#4-computer-vision--image-segmentation)
5. [Các Thư Viện Sử Dụng](#5-các-thư-viện-sử-dụng)
6. [UNet++ Architecture](#6-unet-architecture)
7. [Các Kỹ Thuật Training](#7-các-kỹ-thuật-training)
8. [Troubleshooting & Fix Lỗi](#8-troubleshooting--fix-lỗi)
9. [Tài Liệu Tham Khảo](#9-tài-liệu-tham-khảo)

---

## 1. Tổng Quan Dự Án

### 1.1. Project là gì?
- **Mục tiêu**: Phân đoạn (segmentation) sỏi thận trong ảnh y tế
- **Input**: Ảnh X-ray/CT scan (grayscale, 512x512)
- **Output**: Mask nhị phân (0 = nền, 1 = sỏi thận)
- **Model**: UNet++ với EfficientNet-B3 encoder

### 1.2. Workflow
```
Data Loading → Preprocessing → Augmentation → Training → Evaluation → Visualization
```

### 1.3. Kỹ Năng Cần Có
1. **Python cơ bản đến nâng cao**
2. **PyTorch** (Deep Learning framework)
3. **Computer Vision** (Image processing)
4. **Medical Image Analysis** (bonus)

---

## 2. Kiến Thức Nền Tảng Python

### 2.1. Python Basics (Quan Trọng Nhất)

#### 📖 OOP (Object-Oriented Programming)
```python
# Hiểu rõ class và instance
class Dataset:
    def __init__(self, data):  # Constructor
        self.data = data
    
    def __len__(self):  # Magic method
        return len(self.data)
    
    def __getitem__(self, idx):  # Magic method
        return self.data[idx]
```

**Tài liệu học**:
- [Python Classes - Real Python](https://realpython.com/python-classes/)
- [Magic Methods - Real Python](https://realpython.com/operator-function-overloading/)

#### 📖 Type Hints
```python
from typing import List, Tuple, Optional, Callable

def process_image(image: np.ndarray) -> torch.Tensor:
    """Type hints giúp code rõ ràng hơn"""
    pass
```

**Tài liệu**: [Python Type Hints - Real Python](https://realpython.com/python-type-checking/)

#### 📖 Decorators & Context Managers
```python
@torch.no_grad()  # Decorator
def evaluate():
    pass

with torch.cuda.amp.autocast():  # Context manager
    output = model(input)
```

**Tài liệu**: 
- [Decorators](https://realpython.com/primer-on-python-decorators/)
- [Context Managers](https://realpython.com/python-with-statement/)

### 2.2. NumPy (Numerical Computing)

#### 🔢 Kiến thức cần nắm:

**1. Arrays & Operations**
```python
import numpy as np

# Array creation
arr = np.array([1, 2, 3])
arr_2d = np.zeros((512, 512))  # Tạo array 512x512 toàn số 0
arr_random = np.random.rand(3, 3)

# Indexing & Slicing
arr[0:10]  # Slice 10 phần tử đầu
arr[:, 0]  # Cột đầu tiên

# Operations
arr + 1  # Broadcasting
arr * 2
arr.sum(), arr.mean(), arr.std()
```

**2. Data Types & Shape Manipulation**
```python
arr.dtype  # Kiểm tra kiểu dữ liệu (float32, uint8, ...)
arr.shape  # Kích thước array
arr.reshape(256, 256)  # Thay đổi shape
arr.flatten()  # Làm phẳng
```

**3. Image Operations**
```python
# Load image
img = cv2.imread('image.png', cv2.IMREAD_GRAYSCALE)  # Returns numpy array

# Normalize
img = img.astype(np.float32) / 255.0  # Chuyển [0, 255] → [0, 1]

# Resize
img_resized = cv2.resize(img, (512, 512))
```

**Tài liệu học**:
- [NumPy Tutorial - NumPy.org](https://numpy.org/doc/stable/user/quickstart.html)
- [NumPy for Beginners - Real Python](https://realpython.com/numpy-tutorial/)

### 2.3. File I/O & Path Handling

```python
import os
from pathlib import Path

# os.path (cũ, nhưng vẫn dùng nhiều)
img_path = os.path.join('data', 'images', 'img1.png')
if os.path.exists(img_path):
    print("File exists")

# pathlib (modern, recommended)
img_path = Path('data') / 'images' / 'img1.png'
if img_path.exists():
    print("File exists")

# List files
files = os.listdir('data/images')
image_files = [f for f in files if f.endswith('.png')]
```

**Tài liệu**: [Python Pathlib - Real Python](https://realpython.com/python-pathlib/)

---

## 3. Deep Learning với PyTorch

### 3.1. PyTorch Fundamentals

#### 🔥 Tensors (Cơ bản nhất)

**Tensors vs NumPy Arrays**
```python
import torch
import numpy as np

# NumPy array
np_arr = np.array([1, 2, 3])

# Tensor (tương tự NumPy nhưng hỗ trợ GPU)
torch_tensor = torch.tensor([1, 2, 3])
torch_from_numpy = torch.from_numpy(np_arr)

# GPU tensor
if torch.cuda.is_available():
    gpu_tensor = torch_tensor.cuda()  # Hoặc .to('cuda')
```

**Tensor Operations**
```python
x = torch.randn(3, 3)
y = torch.randn(3, 3)

# Basic operations
z = x + y
z = x * y
z = torch.matmul(x, y)

# Shape manipulation
x.unsqueeze(0)  # Thêm dimension [3,3] → [1,3,3]
x.squeeze(0)    # Xóa dimension [1,3,3] → [3,3]
x.view(-1, 9)   # Reshape [3,3] → [1,9]

# Data type conversion
x.float()  # Convert to float32
x.double()  # Convert to float64
```

**Tài liệu**: [PyTorch Tensors Tutorial](https://pytorch.org/tutorials/beginner/blitz/tensor_tutorial.html)

#### 🔥 Autograd & Gradients

```python
# Tự động tính gradient
x = torch.tensor([1.0], requires_grad=True)
y = x ** 2
y.backward()  # Tính gradient dy/dx
print(x.grad)  # [2.0] vì dy/dx = 2x

# Trong training
optimizer.zero_grad()  # Reset gradients về 0
loss.backward()        # Tính gradients
optimizer.step()       # Update weights
```

**Tài liệu**: [Autograd Tutorial](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)

#### 🔥 Neural Network Module

```python
import torch.nn as nn

# Define model
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3)  # 1 channel → 32 channels
        self.relu = nn.ReLU()
        self.fc = nn.Linear(32 * 28 * 28, 10)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc(x)
        return x

model = SimpleNet()
output = model(input_tensor)
```

**Tài liệu**: 
- [PyTorch NN Tutorial](https://pytorch.org/tutorials/beginner/nn_tutorial.html)
- [Official PyTorch Docs](https://pytorch.org/docs/stable/index.html)

### 3.2. PyTorch Dataset & DataLoader

#### 📦 Custom Dataset

```python
from torch.utils.data import Dataset, DataLoader

class MyDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Sử dụng
dataset = MyDataset(images, labels)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

for images, labels in dataloader:
    # images: [batch_size, channels, height, width]
    # labels: [batch_size]
    pass
```

**Tài liệu**: [PyTorch Data Loading Tutorial](https://pytorch.org/tutorials/beginner/data_loading_tutorial.html)

### 3.3. Training Loop

```python
# 1. Setup
model = MyModel()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 2. Training loop
model.train()  # Set model to training mode
for epoch in range(num_epochs):
    for batch_idx, (data, target) in enumerate(train_loader):
        # Forward pass
        output = model(data)
        loss = criterion(output, target)
        
        # Backward pass
        optimizer.zero_grad()  # Reset gradients
        loss.backward()        # Compute gradients
        optimizer.step()       # Update weights
```

**Tài liệu**: [Training a Classifier](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)

### 3.4. Mixed Precision Training (AMP)

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

# Training với mixed precision
with autocast():
    output = model(input)
    loss = criterion(output, target)

scaler.scale(loss).backward()      # Scale loss
scaler.step(optimizer)             # Update weights
scaler.update()                    # Update scaler
```

**Lợi ích**: Giảm memory usage, tăng tốc training

**Tài liệu**: [Mixed Precision Training](https://pytorch.org/docs/stable/amp.html)

### 3.5. Model Saving & Loading

```python
# Save
torch.save({
    'epoch': epoch,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': loss,
}, 'checkpoint.pth')

# Load
checkpoint = torch.load('checkpoint.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
epoch = checkpoint['epoch']
```

**Tài liệu**: [Saving and Loading Models](https://pytorch.org/tutorials/beginner/saving_loading_models.html)

---

## 4. Computer Vision & Image Segmentation

### 4.1. OpenCV (cv2)

#### 🖼️ Image Loading & Saving

```python
import cv2

# Load image
img = cv2.imread('image.png', cv2.IMREAD_GRAYSCALE)  # Grayscale
img_color = cv2.imread('image.png', cv2.IMREAD_COLOR)  # BGR (not RGB!)

# Save image
cv2.imwrite('output.png', img)

# Image properties
height, width = img.shape  # Grayscale
height, width, channels = img_color.shape  # Color
```

#### 🖼️ Image Preprocessing

```python
# Resize
img_resized = cv2.resize(img, (512, 512))

# Normalize [0, 255] → [0, 1]
img_normalized = img.astype(np.float32) / 255.0

# Convert color spaces
img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# Morphological operations
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
img_closed = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
img_opened = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)
```

**Tài liệu**: [OpenCV Tutorial](https://docs.opencv.org/4.x/d9/df8/tutorial_root.html)

### 4.2. Image Segmentation Basics

#### 🎯 Binary Segmentation

**Mục tiêu**: Phân loại từng pixel thành 2 classes (0 = background, 1 = object)

**Output shape**: `[batch_size, 1, height, width]` với values ∈ [0, 1]

**Loss functions thường dùng**:
1. **Dice Loss**: Tốt cho class imbalance
2. **BCE Loss**: Binary Cross-Entropy
3. **Focal Loss**: Focus on hard examples
4. **Tversky Loss**: Điều chỉnh precision/recall

**Metrics**:
- **Dice Score** (F1 score): `2 * intersection / (pred + target)`
- **IoU** (Intersection over Union): `intersection / union`

**Tài liệu**: 
- [Semantic Segmentation Tutorial](https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html)
- [Image Segmentation - Papers with Code](https://paperswithcode.com/task/semantic-segmentation)

---

## 5. Các Thư Viện Sử Dụng

### 5.1. Albumentations (Data Augmentation)

#### 🔄 Tại sao cần Augmentation?
- Tăng data diversity
- Reduce overfitting
- Improve model generalization

#### 🔄 Cách sử dụng:

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Define transform
transform = A.Compose([
    A.HorizontalFlip(p=0.5),  # 50% probability
    A.Rotate(limit=90, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.Normalize(mean=[0.5], std=[0.5]),
    ToTensorV2()  # Convert to tensor
])

# Apply
augmented = transform(image=img, mask=mask)
aug_img = augmented['image']
aug_mask = augmented['mask']
```

**Common transforms**:
- **Geometric**: `HorizontalFlip`, `VerticalFlip`, `Rotate`, `ShiftScaleRotate`
- **Intensity**: `RandomBrightnessContrast`, `GaussNoise`, `GaussianBlur`
- **Advanced**: `ElasticTransform`, `GridDistortion`, `CoarseDropout`

**Tài liệu**: 
- [Albumentations Documentation](https://albumentations.ai/docs/)
- [Albumentations GitHub](https://github.com/albumentations-team/albumentations)

### 5.2. Segmentation Models PyTorch (smp)

#### 🏗️ Pre-trained Models

```python
import segmentation_models_pytorch as smp

# UNet++ với EfficientNet encoder
model = smp.UnetPlusPlus(
    encoder_name="efficientnet-b3",  # Backbone
    encoder_weights="imagenet",      # Pre-trained weights
    in_channels=1,                   # 1 = grayscale, 3 = RGB
    classes=1,                       # Số classes (1 = binary)
    activation=None,                 # None = raw logits
)

# Loss functions
dice_loss = smp.losses.DiceLoss(mode="binary")
focal_loss = smp.losses.FocalLoss(mode="binary")
```

**Encoders phổ biến**:
- `efficientnet-b0` đến `b7`: Cân bằng tốt
- `resnet34`, `resnet50`: Classic
- `timm-efficientnet-b3`: Alternative

**Tài liệu**: 
- [smp Documentation](https://smp.readthedocs.io/)
- [smp GitHub](https://github.com/qubvel/segmentation_models.pytorch)

### 5.3. scikit-learn

```python
from sklearn.model_selection import train_test_split

# Split data
train_names, val_names = train_test_split(
    all_images,
    test_size=0.15,        # 15% validation
    random_state=42        # Reproducibility
)
```

**Tài liệu**: [scikit-learn Documentation](https://scikit-learn.org/stable/)

### 5.4. tqdm (Progress Bar)

```python
from tqdm import tqdm

# Progress bar cho loop
for i in tqdm(range(100), desc="Processing"):
    # Do something
    pass

# Progress bar cho DataLoader
for batch in tqdm(dataloader, desc="Training"):
    # Train
    pass
```

**Tài liệu**: [tqdm Documentation](https://tqdm.github.io/)

---

## 6. UNet++ Architecture

### 6.1. UNet vs UNet++

#### 🔗 UNet (Classic)
```
Encoder (Downsampling) → Bottleneck → Decoder (Upsampling)
```

#### 🔗 UNet++ (Improved)
```
Encoder → Dense Skip Connections → Decoder
        ↓
    Nested structure với multiple paths
```

**Ưu điểm UNet++**:
- Dense skip connections
- Feature fusion tốt hơn
- Performance cao hơn UNet

### 6.2. Encoder (Backbone)

**EfficientNet-B3** được chọn vì:
- ✅ Hiệu quả về memory
- ✅ Performance tốt
- ✅ Pre-trained trên ImageNet

**Các layer chính**:
1. **Stem**: Initial conv + pooling
2. **Blocks**: MBConv blocks (Mobile Inverted Bottleneck)
3. **Feature maps**: Multi-scale features `[f1, f2, f3, f4, f5]`

### 6.3. Decoder

**Chức năng**: Upsample features từ encoder và fuse với skip connections

**Process**:
```
f5 → upsample → concat with f4 → conv → output
                ↓
              upsample → concat with f3 → conv
                          ↓
                        ...
```

**Tài liệu**:
- [UNet++ Paper](https://arxiv.org/abs/1807.10165)
- [EfficientNet Paper](https://arxiv.org/abs/1905.11946)

---

## 7. Các Kỹ Thuật Training

### 7.1. Loss Functions

#### 📉 Combined Loss Function

```python
# Individual losses
dice_loss = smp.losses.DiceLoss(mode="binary", smooth=1.0)
bce_loss = torch.nn.BCEWithLogitsLoss()
focal_loss = smp.losses.FocalLoss(mode="binary", alpha=0.25, gamma=2.0)
tversky_loss = smp.losses.TverskyLoss(mode="binary", alpha=0.7, beta=0.3)

# Combined (weighted sum)
combined_loss = 0.4 * dice_loss + 0.3 * bce_loss + \
                0.2 * focal_loss + 0.1 * tversky_loss
```

**Lý do combine**:
- **Dice Loss** (40%): Handle class imbalance tốt
- **BCE Loss** (30%): Binary classification baseline
- **Focal Loss** (20%): Focus on hard examples
- **Tversky Loss** (10%): Tune precision/recall balance

**Tài liệu**: [Segmentation Loss Functions](https://www.kaggle.com/bigironsphere/loss-function-library-keras-pytorch)

### 7.2. Optimizers

#### ⚙️ AdamW

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,           # Learning rate
    weight_decay=1e-4, # L2 regularization
    betas=(0.9, 0.999) # Momentum parameters
)
```

**AdamW vs Adam**:
- AdamW: Decoupled weight decay (tốt hơn)
- Adam: Weight decay trong gradient update

**Tài liệu**: [AdamW Paper](https://arxiv.org/abs/1711.05101)

### 7.3. Learning Rate Schedulers

#### 📈 CosineAnnealingWarmRestarts

```python
scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer,
    T_0=10,      # Initial restart period
    T_mult=2,    # Period multiplier after each restart
    eta_min=1e-6 # Minimum learning rate
)
```

**Cách hoạt động**:
- Learning rate giảm theo cosine từ max → min
- Sau mỗi period, restart về max
- Period tăng dần: 10 → 20 → 40 → ...

**Tài liệu**: [LR Schedulers](https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate)

### 7.4. Early Stopping

```python
best_val_dice = 0.0
patience = 15
patience_counter = 0

for epoch in range(num_epochs):
    val_dice = validate(model, val_loader)
    
    if val_dice > best_val_dice:
        best_val_dice = val_dice
        patience_counter = 0
        save_checkpoint()  # Save best model
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping!")
            break
```

**Mục đích**: Tránh overfitting, dừng training khi không cải thiện

### 7.5. Test Time Augmentation (TTA)

```python
def tta_predict(model, image):
    # Original
    pred_orig = model(image)
    
    # Horizontal flip
    pred_h = torch.flip(model(torch.flip(image, [3])), [3])
    
    # Vertical flip
    pred_v = torch.flip(model(torch.flip(image, [2])), [2])
    
    # Both flips
    pred_both = torch.flip(model(torch.flip(image, [2, 3])), [2, 3])
    
    # Average
    return torch.stack([pred_orig, pred_h, pred_v, pred_both]).mean(0)
```

**Lợi ích**: Tăng accuracy ~1-2% bằng cách average nhiều predictions

---

## 8. Troubleshooting & Fix Lỗi

### 8.1. Lỗi NumPy Version Conflict

#### ❌ Error:
```
ValueError: numpy.dtype size changed, may indicate binary incompatibility
ImportError: cannot import name '_center' from 'numpy._core.umath'
```

#### ✅ Solution:
```python
# Cell 0: Uninstall và reinstall với đúng version
%pip uninstall -y numpy scipy albumentations
%pip install --no-deps --force-reinstall numpy==1.26.4 scipy==1.11.4
%pip install --no-deps opencv-python-headless==4.8.1.78
%pip install --no-deps --force-reinstall numpy==1.26.4
%pip install albumentations segmentation-models-pytorch
%pip install --no-deps --force-reinstall numpy==1.26.4

# QUAN TRỌNG: RESTART RUNTIME sau khi install!
```

**Nguyên nhân**: 
- `albumentations` compile với NumPy version khác
- Cần pin NumPy version 1.26.4

### 8.2. Lỗi Shape Mismatch

#### ❌ Error:
```
ValueError: Target size (torch.Size([8, 512, 512])) must be the same as 
input size (torch.Size([8, 1, 512, 512]))
```

#### ✅ Solution:
```python
# Đảm bảo mask có shape [B, 1, H, W]
if mask_t.dim() == 3:
    mask_t = mask_t.unsqueeze(1)  # [B, H, W] → [B, 1, H, W]

# Hoặc trong loss function
def normalize_target_shape(pred, target):
    if target.dim() == 3:
        target = target.unsqueeze(1)
    return target
```

### 8.3. Lỗi Out of Memory (OOM)

#### ❌ Error:
```
RuntimeError: CUDA out of memory. Tried to allocate 736.00 MiB.
```

#### ✅ Solutions:

**1. Giảm Batch Size**
```python
BATCH_SIZE = 4  # Giảm từ 8 xuống 4 hoặc 2
```

**2. Giảm Model Size**
```python
ENCODER_NAME = "efficientnet-b3"  # Thay vì b4, b5
DECODER_CHANNELS = [256, 128, 64, 32, 16]  # Giảm channels
```

**3. Mixed Precision Training**
```python
scaler = torch.cuda.amp.GradScaler()

with torch.cuda.amp.autocast():
    predictions = model(images)
    loss = criterion(predictions, masks)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

**4. Clear GPU Cache**
```python
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
```

**5. Gradient Accumulation**
```python
accumulation_steps = 2
optimizer.zero_grad()

for i, (images, masks) in enumerate(train_loader):
    with autocast():
        output = model(images)
        loss = criterion(output, masks) / accumulation_steps
    
    scaler.scale(loss).backward()
    
    if (i + 1) % accumulation_steps == 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
```

### 8.4. Lỗi DataType Mismatch

#### ❌ Error:
```
RuntimeError: result type Float can't be cast to the desired output type Byte
```

#### ✅ Solution:
```python
# Đảm bảo mask là float32 và normalized [0, 1]
if mask_t.dtype != torch.float32:
    mask_t = mask_t.float()

if mask_t.max() > 1.0:
    mask_t = mask_t / 255.0
```

### 8.5. Lỗi File Not Found

#### ❌ Error:
```
FileNotFoundError: Training data not found in /kaggle/input/...
```

#### ✅ Solution:
```python
# Kiểm tra path structure
def find_data_paths(data_dir):
    possible_paths = [
        (os.path.join(data_dir, "train", "images"), 
         os.path.join(data_dir, "train", "masks")),
        (os.path.join(data_dir, "train", "image"), 
         os.path.join(data_dir, "train", "label")),
        # Add more paths...
    ]
    
    for img_dir, label_dir in possible_paths:
        if os.path.exists(img_dir) and os.path.exists(label_dir):
            return img_dir, label_dir
    
    raise FileNotFoundError(f"Data not found. Checked: {possible_paths}")
```

### 8.6. Lỗi NameError (Variable Not Defined)

#### ❌ Error:
```
NameError: name 'model' is not defined
```

#### ✅ Solution:
```python
# Kiểm tra dependencies trước khi chạy cell
required_vars = ['model', 'optimizer', 'train_loader', 'device']
all_vars = {**locals(), **globals()}

if any(var not in all_vars for var in required_vars):
    raise NameError(
        f"Missing: {[v for v in required_vars if v not in all_vars]}\n"
        f"Run previous cells first!"
    )
```

### 8.7. Debugging Tips

#### 🔍 Print Shapes
```python
print(f"Image shape: {image.shape}")  # Expected: [B, 1, H, W]
print(f"Mask shape: {mask.shape}")    # Expected: [B, 1, H, W]
print(f"Pred shape: {pred.shape}")    # Expected: [B, 1, H, W]
```

#### 🔍 Check Data Types
```python
print(f"Image dtype: {image.dtype}")  # Should be float32
print(f"Mask dtype: {mask.dtype}")    # Should be float32
print(f"Mask range: [{mask.min():.2f}, {mask.max():.2f}]")  # Should be [0, 1]
```

#### 🔍 Visualize Data
```python
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(image[0, 0].cpu().numpy(), cmap='gray')
plt.title('Image')

plt.subplot(1, 2, 2)
plt.imshow(mask[0, 0].cpu().numpy(), cmap='gray')
plt.title('Mask')
plt.show()
```

---

## 9. Tài Liệu Tham Khảo

### 9.1. Official Documentation
- [PyTorch Docs](https://pytorch.org/docs/stable/index.html)
- [NumPy Docs](https://numpy.org/doc/stable/)
- [OpenCV Docs](https://docs.opencv.org/4.x/)
- [Albumentations Docs](https://albumentations.ai/docs/)
- [smp Docs](https://smp.readthedocs.io/)

### 9.2. Tutorials & Courses
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [Deep Learning with PyTorch](https://pytorch.org/assets/images/deep-learning/Deep-Learning-with-PyTorch.pdf)
- [Fast.ai Course](https://www.fast.ai/)
- [Stanford CS231n](http://cs231n.stanford.edu/)

### 9.3. Papers
- [UNet++: A Nested U-Net Architecture](https://arxiv.org/abs/1807.10165)
- [EfficientNet: Rethinking Model Scaling](https://arxiv.org/abs/1905.11946)
- [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)
- [Dice Loss for Imbalanced Data](https://arxiv.org/abs/2006.14822)

### 9.4. Kaggle Resources
- [Kaggle Learn](https://www.kaggle.com/learn)
- [Kaggle Competitions - Segmentation](https://www.kaggle.com/competitions?search=segmentation)
- [Notebooks Examples](https://www.kaggle.com/code/tags/segmentation)

### 9.5. Video Tutorials (YouTube)
- [PyTorch for Deep Learning](https://www.youtube.com/watch?v=V_xro1bcAuA)
- [Deep Learning Course - Fast.ai](https://www.youtube.com/c/howardjeremyp)
- [Image Segmentation Tutorials](https://www.youtube.com/results?search_query=image+segmentation+pytorch)

---

## 10. Learning Path (Lộ Trình Học)

### 🎯 Level 1: Beginner (1-2 tuần)
1. ✅ Python OOP, Type Hints
2. ✅ NumPy basics
3. ✅ PyTorch Tensors
4. ✅ Simple Neural Network

### 🎯 Level 2: Intermediate (2-3 tuần)
1. ✅ PyTorch Dataset/Dataloader
2. ✅ Training Loop
3. ✅ OpenCV image processing
4. ✅ Basic CNN architectures

### 🎯 Level 3: Advanced (3-4 tuần)
1. ✅ Image Segmentation concepts
2. ✅ UNet/UNet++ architecture
3. ✅ Loss functions (Dice, Focal, etc.)
4. ✅ Data augmentation

### 🎯 Level 4: Expert (4+ tuần)
1. ✅ Advanced training techniques (AMP, TTA)
2. ✅ Model optimization
3. ✅ Debugging & troubleshooting
4. ✅ Medical image analysis

---

## 11. Practice Exercises

### 📝 Exercise 1: Simple Dataset
Tạo custom Dataset cho ảnh grayscale với labels

### 📝 Exercise 2: Basic CNN
Implement simple CNN classifier từ scratch

### 📝 Exercise 3: Segmentation Model
Train UNet đơn giản trên synthetic data

### 📝 Exercise 4: Loss Functions
Implement Dice Loss và IoU metric từ đầu

### 📝 Exercise 5: Data Augmentation
Tạo augmentation pipeline với Albumentations

---

## 12. Checklist Trước Khi Chạy Code

- [ ] Đã cài đặt Python 3.8+
- [ ] Đã cài đặt PyTorch (với CUDA nếu có GPU)
- [ ] Đã hiểu Python OOP basics
- [ ] Đã hiểu PyTorch Tensors
- [ ] Đã hiểu Neural Network fundamentals
- [ ] Đã đọc qua UNet++ paper
- [ ] Đã check data paths
- [ ] Đã check NumPy version (1.26.4)
- [ ] Đã RESTART RUNTIME sau Cell 0

---

## Kết Luận

Tài liệu này cover toàn bộ kiến thức cần thiết để hiểu và fix lỗi trong notebook UNet++ kidney stone segmentation. 

**Lời khuyên**:
1. **Học từng phần một**: Đừng cố học hết một lúc
2. **Thực hành**: Code và test nhiều
3. **Debug**: Đọc error messages cẩn thận
4. **Ask for help**: Stack Overflow, GitHub Issues, Kaggle Discussions

**Chúc bạn học tập tốt! 🚀**

---

*Last updated: 2024*
*Version: 1.0*
