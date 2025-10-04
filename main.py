# train_fish_swinv2.py
import os
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.optim import AdamW
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR

# ====== USER SETTINGS ======
DATA_ROOT = "/Users/fauzan/College/Skripsi/Swin-Transformer/data/Fish_Dataset/Fish_Dataset"  # <-- already split into train/val
OUTPUT_DIR = "./output_swinv2_fish"
IMG_SIZE = 224
BATCH_SIZE = 8          # use 8 on 8GB RAM if OOM
EPOCHS = 50
BASE_LR = 5e-4
WEIGHT_DECAY = 0.05
LABEL_SMOOTH = 0.1
DROP_PATH = 0.1          # stochastic depth
ACCUM_STEPS = 1          # set to 2/4 if you want gradient accumulation
# ===========================

# Prefer MPS (Apple Silicon) -> else CUDA -> else CPU
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# ---- Make output dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---- Transforms
train_tfms = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])
val_tfms = transforms.Compose([
    transforms.Resize(int(IMG_SIZE*1.14)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
])

# ---- Datasets / Loaders (macOS-safe: workers=0 to start)
data_root = Path(DATA_ROOT)
train_dir = data_root / "train"
val_dir   = data_root / "val"
train_ds = datasets.ImageFolder(str(train_dir), transform=train_tfms)
val_ds   = datasets.ImageFolder(str(val_dir),   transform=val_tfms)
num_classes = len(train_ds.classes)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Device: {device}")
print(f"Classes ({num_classes}): {train_ds.classes}")
print(f"Train/Val sizes: {len(train_ds)} / {len(val_ds)}")

# ---- Import Swin V2 backbone from the repo you linked
# Make sure PYTHONPATH includes the repo root (where `models/` lives).
# Example: export PYTHONPATH=/Users/fauzan/College/Skripsi/Swin-Transformer:$PYTHONPATH
from models.swin_transformer_v2 import SwinTransformerV2

model = SwinTransformerV2(
    img_size=IMG_SIZE, patch_size=4, in_chans=3, num_classes=num_classes,
    embed_dim=96, depths=[2,2,6,2], num_heads=[3,6,12,24],
    window_size=7, mlp_ratio=4.0, qkv_bias=True, drop_path_rate=DROP_PATH
).to(device)

# (Optional) load pretrained weights then reset head:
# ckpt = torch.load("/path/to/swinv2_base_22k.pth", map_location="cpu")
# model.load_state_dict(ckpt.get("model", ckpt), strict=False)
# model.head = nn.Linear(model.head.in_features, num_classes).to(device)

criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)
optimizer = AdamW(model.parameters(), lr=BASE_LR, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)
scaler = GradScaler(enabled=(device.type in ("mps", "cuda")))

best_val_acc = 0.0

def run_one_epoch(loader, train=True, epoch=0):
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    if train:
        optimizer.zero_grad(set_to_none=True)

    step = 0
    start = time.time()

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        if train:
            ctx = autocast(
                device_type=("mps" if device.type=="mps" else "cuda"),
                dtype=torch.float16
            ) if device.type in ("mps","cuda") else torch.enable_grad()
            with ctx:
                logits = model(imgs)
                loss = criterion(logits, labels) / ACCUM_STEPS
            if device.type in ("mps","cuda"):
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % ACCUM_STEPS == 0:
                if device.type in ("mps","cuda"):
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        else:
            with torch.no_grad():
                logits = model(imgs)
                loss = criterion(logits, labels)

        loss_sum += loss.item() * imgs.size(0) * (ACCUM_STEPS if train else 1)
        correct  += (logits.argmax(1) == labels).sum().item()
        total    += imgs.size(0)
        step += 1

    elapsed = time.time() - start
    return loss_sum/total, correct/total, elapsed

for ep in range(EPOCHS):
    train_loss, train_acc, t_time = run_one_epoch(train_loader, train=True, epoch=ep)
    val_loss,   val_acc,   v_time = run_one_epoch(val_loader,   train=False, epoch=ep)
    scheduler.step()

    print(f"Epoch {ep+1:03d}/{EPOCHS}  "
          f"train_loss={train_loss:.4f} acc={train_acc:.4f} ({t_time:.1f}s)  "
          f"val_loss={val_loss:.4f} acc={val_acc:.4f} ({v_time:.1f}s)")

    # Save last + best
    torch.save({"model": model.state_dict(),
                "epoch": ep+1,
                "val_acc": val_acc,
                "classes": train_ds.classes},
               os.path.join(OUTPUT_DIR, "last.pth"))

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({"model": model.state_dict(),
                    "epoch": ep+1,
                    "val_acc": val_acc,
                    "classes": train_ds.classes},
                   os.path.join(OUTPUT_DIR, "best.pth"))
        print(f"[✓] New best: {best_val_acc:.4f}  -> saved to best.pth")
