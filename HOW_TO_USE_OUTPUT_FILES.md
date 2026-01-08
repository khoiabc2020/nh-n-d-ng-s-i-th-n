# 📁 Hướng Dẫn Sử Dụng Các File Output

## Tổng Quan Các File

Sau khi chạy training, bạn sẽ có các file/folder sau trong `/kaggle/working`:

```
/kaggle/working/
├── best_model.pth          # Model tốt nhất đã train
├── checkpoints/            # Các checkpoint trong quá trình training
├── logs/                   # Training logs
└── results/
    ├── pred_masks/         # Predictions (masks) cho test images
    └── test_metrics.csv    # Metrics chi tiết cho từng image
```

---

## 1. 📦 `best_model.pth` - Trained Model

### 1.1. File này là gì?
- **Model đã được train** với weights tốt nhất (validation Dice score cao nhất)
- Format: PyTorch checkpoint
- Chứa: model weights, optimizer state, epoch, metrics

### 1.2. Sử dụng để làm gì?

#### ✅ Inference (Dự đoán trên ảnh mới)

```python
import torch
import torch.nn.functional as F
from PIL import Image
import cv2
import numpy as np
from pathlib import Path

# Load model
model = smp.UnetPlusPlus(
    encoder_name="efficientnet-b3",
    encoder_weights=None,  # Không cần vì đã load weights
    in_channels=1,
    classes=1,
    activation=None
)

checkpoint = torch.load('best_model.pth', map_location='cpu')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Load và preprocess ảnh mới
img_path = "path/to/new/image.png"
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (512, 512))
img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)

# Predict
with torch.no_grad():
    pred = model(img_tensor)
    pred_mask = torch.sigmoid(pred) > 0.5  # Binary threshold

# Save prediction
pred_mask_np = pred_mask.squeeze().cpu().numpy().astype(np.uint8) * 255
cv2.imwrite("prediction.png", pred_mask_np)
```

#### ✅ Continue Training (Tiếp tục train từ checkpoint)

```python
# Load checkpoint
checkpoint = torch.load('best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
start_epoch = checkpoint['epoch'] + 1

# Tiếp tục training
for epoch in range(start_epoch, num_epochs):
    # Training code...
    pass
```

#### ✅ Model Evaluation (Đánh giá model)

```python
# Load và evaluate trên dataset mới
checkpoint = torch.load('best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Best validation Dice: {checkpoint['val_dice']:.4f}")
print(f"Best validation IoU: {checkpoint['val_iou']:.4f}")
```

### 1.3. Download về máy local

```python
# Trong Kaggle notebook
from IPython.display import FileLink
FileLink('best_model.pth')  # Tạo download link

# Hoặc dùng kaggle API
# !kaggle kernels output <kernel-id> -p /path/to/save
```

---

## 2. 📊 `results/test_metrics.csv` - Test Metrics

### 2.1. File này chứa gì?

```csv
image_name,dice,iou
image_001.png,0.923456,0.856789
image_002.png,0.901234,0.823456
...
```

- **image_name**: Tên file ảnh test
- **dice**: Dice score cho ảnh đó (0-1, càng cao càng tốt)
- **iou**: IoU score cho ảnh đó (0-1, càng cao càng tốt)

### 2.2. Sử dụng để làm gì?

#### ✅ Analyze Performance

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load metrics
df = pd.read_csv('results/test_metrics.csv')

# Thống kê tổng quan
print("=== Test Results Summary ===")
print(f"Mean Dice: {df['dice'].mean():.4f} ± {df['dice'].std():.4f}")
print(f"Mean IoU: {df['iou'].mean():.4f} ± {df['iou'].std():.4f}")
print(f"Min Dice: {df['dice'].min():.4f}")
print(f"Max Dice: {df['dice'].max():.4f}")

# Tìm ảnh tốt nhất và tệ nhất
best_idx = df['dice'].idxmax()
worst_idx = df['dice'].idxmin()

print(f"\nBest prediction: {df.loc[best_idx, 'image_name']} (Dice: {df.loc[best_idx, 'dice']:.4f})")
print(f"Worst prediction: {df.loc[worst_idx, 'image_name']} (Dice: {df.loc[worst_idx, 'dice']:.4f})")
```

#### ✅ Visualize Distribution

```python
# Histogram của Dice scores
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(df['dice'], bins=20, edgecolor='black')
plt.xlabel('Dice Score')
plt.ylabel('Frequency')
plt.title('Dice Score Distribution')
plt.axvline(df['dice'].mean(), color='r', linestyle='--', label=f'Mean: {df["dice"].mean():.3f}')
plt.legend()

plt.subplot(1, 2, 2)
plt.hist(df['iou'], bins=20, edgecolor='black', color='orange')
plt.xlabel('IoU Score')
plt.ylabel('Frequency')
plt.title('IoU Score Distribution')
plt.axvline(df['iou'].mean(), color='r', linestyle='--', label=f'Mean: {df["iou"].mean():.3f}')
plt.legend()

plt.tight_layout()
plt.show()
```

#### ✅ Find Problem Cases

```python
# Tìm ảnh có Dice score thấp (< threshold)
threshold = 0.8
poor_predictions = df[df['dice'] < threshold]

print(f"Số ảnh có Dice < {threshold}: {len(poor_predictions)}")
print("\nDanh sách:")
for idx, row in poor_predictions.iterrows():
    print(f"  - {row['image_name']}: Dice={row['dice']:.4f}, IoU={row['iou']:.4f}")

# Có thể xem lại các ảnh này để hiểu tại sao model fail
```

#### ✅ Export Report

```python
# Tạo báo cáo chi tiết
report = f"""
# Model Evaluation Report

## Overall Performance
- **Mean Dice Score**: {df['dice'].mean():.4f} ± {df['dice'].std():.4f}
- **Mean IoU Score**: {df['iou'].mean():.4f} ± {df['iou'].std():.4f}
- **Min Dice**: {df['dice'].min():.4f}
- **Max Dice**: {df['dice'].max():.4f}

## Performance Distribution
- **Excellent** (Dice > 0.9): {len(df[df['dice'] > 0.9])} images ({len(df[df['dice'] > 0.9])/len(df)*100:.1f}%)
- **Good** (0.8 < Dice ≤ 0.9): {len(df[(df['dice'] > 0.8) & (df['dice'] <= 0.9)])} images
- **Fair** (0.7 < Dice ≤ 0.8): {len(df[(df['dice'] > 0.7) & (df['dice'] <= 0.8)])} images
- **Poor** (Dice ≤ 0.7): {len(df[df['dice'] <= 0.7])} images
"""

with open('evaluation_report.md', 'w') as f:
    f.write(report)
```

---

## 3. 🖼️ `results/pred_masks/` - Prediction Masks

### 3.1. Folder này chứa gì?
- **Predictions (masks)** cho từng ảnh test
- Format: PNG images (binary masks: 0 = background, 255 = kidney stone)
- Tên file giống với ảnh test gốc

### 3.2. Sử dụng để làm gì?

#### ✅ Visualize Predictions

```python
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# Load original image và prediction
img_dir = "path/to/test/images"
pred_dir = "results/pred_masks"

image_name = "test_image_001.png"
original = cv2.imread(f"{img_dir}/{image_name}", cv2.IMREAD_GRAYSCALE)
prediction = cv2.imread(f"{pred_dir}/{image_name}", cv2.IMREAD_GRAYSCALE)
ground_truth = cv2.imread(f"path/to/test/masks/{image_name}", cv2.IMREAD_GRAYSCALE)

# Visualize
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(original, cmap='gray')
axes[0].set_title('Original Image')
axes[0].axis('off')

axes[1].imshow(ground_truth, cmap='gray')
axes[1].set_title('Ground Truth')
axes[1].axis('off')

axes[2].imshow(prediction, cmap='gray')
axes[2].set_title('Prediction')
axes[2].axis('off')

plt.tight_layout()
plt.show()
```

#### ✅ Create Overlay Visualization

```python
# Overlay prediction lên ảnh gốc
original_color = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
pred_binary = (prediction > 127).astype(np.uint8)

# Tô màu đỏ cho predictions
overlay = original_color.copy()
overlay[pred_binary == 1] = [0, 0, 255]  # Red overlay

# Blend
blended = cv2.addWeighted(original_color, 0.7, overlay, 0.3, 0)

plt.imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
plt.title('Prediction Overlay')
plt.axis('off')
plt.show()
```

#### ✅ Post-processing Predictions

```python
# Áp dụng morphological operations để làm sạch predictions
from scipy import ndimage

pred = cv2.imread("results/pred_masks/image_001.png", cv2.IMREAD_GRAYSCALE)
pred_binary = (pred > 127).astype(np.uint8)

# Remove small noise
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
cleaned = cv2.morphologyEx(pred_binary, cv2.MORPH_OPEN, kernel)

# Fill small holes
cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

# Remove small connected components
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned)
min_area = 100  # pixels
for i in range(1, num_labels):
    if stats[i, cv2.CC_STAT_AREA] < min_area:
        cleaned[labels == i] = 0

cv2.imwrite("cleaned_prediction.png", cleaned * 255)
```

#### ✅ Batch Process Predictions

```python
# Xử lý tất cả predictions
pred_dir = Path("results/pred_masks")
output_dir = Path("results/cleaned_masks")
output_dir.mkdir(exist_ok=True)

for pred_file in pred_dir.glob("*.png"):
    pred = cv2.imread(str(pred_file), cv2.IMREAD_GRAYSCALE)
    pred_binary = (pred > 127).astype(np.uint8)
    
    # Clean
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(pred_binary, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    
    # Save
    cv2.imwrite(str(output_dir / pred_file.name), cleaned * 255)
    print(f"Processed: {pred_file.name}")
```

---

## 4. 📂 `checkpoints/` - Training Checkpoints

### 4.1. Folder này chứa gì?
- **Intermediate checkpoints** trong quá trình training
- Mỗi checkpoint chứa: model state, optimizer state, epoch, metrics
- Hữu ích khi training bị gián đoạn

### 4.2. Sử dụng để làm gì?

#### ✅ Resume Training

```python
# Load checkpoint cụ thể
checkpoint_path = "checkpoints/epoch_50.pth"
checkpoint = torch.load(checkpoint_path)

model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
start_epoch = checkpoint['epoch'] + 1

print(f"Resuming from epoch {start_epoch}")
print(f"Previous best Dice: {checkpoint.get('val_dice', 'N/A')}")

# Tiếp tục training
for epoch in range(start_epoch, num_epochs):
    # Training code...
    pass
```

#### ✅ Compare Model Versions

```python
# So sánh metrics của các checkpoints
import glob

checkpoint_files = glob.glob("checkpoints/*.pth")
checkpoints_data = []

for ckpt_file in checkpoint_files:
    ckpt = torch.load(ckpt_file)
    checkpoints_data.append({
        'file': ckpt_file,
        'epoch': ckpt.get('epoch', 0),
        'dice': ckpt.get('val_dice', 0),
        'iou': ckpt.get('val_iou', 0)
    })

# Sort by epoch
checkpoints_data.sort(key=lambda x: x['epoch'])

# Visualize training progress
epochs = [d['epoch'] for d in checkpoints_data]
dice_scores = [d['dice'] for d in checkpoints_data]

plt.plot(epochs, dice_scores, marker='o')
plt.xlabel('Epoch')
plt.ylabel('Validation Dice Score')
plt.title('Training Progress')
plt.grid(True)
plt.show()
```

---

## 5. 📝 `logs/` - Training Logs

### 5.1. Folder này chứa gì?
- **Training logs** (nếu có logging)
- Có thể chứa: loss curves, learning rate schedules, etc.

### 5.2. Sử dụng để làm gì?

#### ✅ Analyze Training History

```python
# Nếu logs là CSV/JSON
import pandas as pd

# Ví dụ với TensorBoard logs
from tensorboard import program
tb = program.TensorBoard()
tb.configure(argv=[None, '--logdir', 'logs'])
url = tb.launch()
print(f"TensorBoard: {url}")

# Hoặc parse custom logs
# logs = pd.read_csv('logs/training_log.csv')
# plt.plot(logs['epoch'], logs['train_loss'], label='Train')
# plt.plot(logs['epoch'], logs['val_loss'], label='Val')
# plt.legend()
# plt.show()
```

---

## 6. 💡 Use Cases Thực Tế

### 6.1. Deploy Model cho Production

```python
# Tạo inference script
def inference_single_image(model_path, image_path, output_path):
    # Load model
    model = smp.UnetPlusPlus(...)
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Preprocess
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (512, 512))
    img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0)
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        pred = torch.sigmoid(model(img_tensor)) > 0.5
    
    # Save
    pred_np = pred.squeeze().numpy().astype(np.uint8) * 255
    cv2.imwrite(output_path, pred_np)

# Sử dụng
inference_single_image(
    'best_model.pth',
    'new_patient_image.png',
    'prediction_output.png'
)
```

### 6.2. Create Submission File

```python
# Tạo submission cho competition
import zipfile
from pathlib import Path

pred_dir = Path("results/pred_masks")
submission_zip = zipfile.ZipFile("submission.zip", 'w')

for pred_file in pred_dir.glob("*.png"):
    submission_zip.write(pred_file, pred_file.name)

submission_zip.close()
print("Submission file created: submission.zip")
```

### 6.3. Model Comparison

```python
# So sánh nhiều models
models = {
    'Model A': 'best_model_v1.pth',
    'Model B': 'best_model_v2.pth',
    'Model C': 'best_model_v3.pth'
}

results = {}
for name, path in models.items():
    checkpoint = torch.load(path)
    results[name] = {
        'dice': checkpoint.get('val_dice', 0),
        'iou': checkpoint.get('val_iou', 0),
        'epoch': checkpoint.get('epoch', 0)
    }

# Visualize
df = pd.DataFrame(results).T
df.plot(kind='bar', y=['dice', 'iou'])
plt.title('Model Comparison')
plt.ylabel('Score')
plt.show()
```

---

## 7. 📥 Download Files về Local

### 7.1. Trong Kaggle Notebook

```python
from IPython.display import FileLink

# Download model
FileLink('best_model.pth')

# Download metrics
FileLink('results/test_metrics.csv')

# Download predictions (zip folder)
import shutil
shutil.make_archive('predictions', 'zip', 'results/pred_masks')
FileLink('predictions.zip')
```

### 7.2. Dùng Kaggle API

```bash
# Install Kaggle API
pip install kaggle

# Download từ kernel output
kaggle kernels output <kernel-id> -p /path/to/save

# Hoặc download specific files
kaggle kernels output <kernel-id> -p /path/to/save -f best_model.pth
```

---

## 8. ✅ Checklist

- [ ] Đã download `best_model.pth` về máy
- [ ] Đã xem và analyze `test_metrics.csv`
- [ ] Đã visualize một số predictions
- [ ] Đã hiểu cách sử dụng model cho inference
- [ ] Đã tạo script inference riêng (nếu cần)
- [ ] Đã backup các files quan trọng

---

## Kết Luận

Các file output này rất hữu ích cho:
1. **Model deployment**: Dùng `best_model.pth` để predict ảnh mới
2. **Performance analysis**: Phân tích `test_metrics.csv` để hiểu model performance
3. **Visualization**: Xem predictions để đánh giá chất lượng
4. **Continuation**: Tiếp tục training từ checkpoints nếu cần

**Lưu ý**: Nhớ backup các files quan trọng trước khi Kaggle session hết hạn!
