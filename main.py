import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

DATA_ROOT = "./Dubai/dataset"
SAVE_MODEL = "./model.pth"
PRED_DIR = "./pred"
os.makedirs(PRED_DIR, exist_ok=True)
DEVICE = "cuda"
CLASS_RGB = {
    (155,155,155):0,
    (60,16,152):1,
    (132,41,246):2,
    (110,193,228):3,
    (254,221,58):4,
    (226,169,41):5
}
NUM_CLASSES = 6




def rgb2label(mask):
    label = np.zeros((mask.shape[0], mask.shape[1]), dtype=np.uint8)
    for c, v in CLASS_RGB.items():
        label[np.all(mask == c, axis=-1)] = v
    return label

def label2rgb(mask):
    color = {
        0:(155,155,155),
        1:(60,16,152),
        2:(132,41,246),
        3:(110,193,228),
        4:(254,221,58),
        5:(226,169,41)
    }
    h,w = mask.shape
    out = np.zeros((h,w,3), dtype=np.uint8)
    for k,v in color.items():
        out[mask==k] = v
    return out

imgs = []
masks = []

for t in range(1,9):
    img_dir = f"{DATA_ROOT}/Tile {t}/images"
    mask_dir = f"{DATA_ROOT}/Tile {t}/masks"

    if not os.path.exists(img_dir):
        continue

    for f in os.listdir(img_dir):
        if not f.endswith(".jpg") and not f.endswith(".png"):
            continue

        img_path = os.path.join(img_dir, f)
        base = f.split(".")[0]

        mask_path = None
        for ext in [".png",".jpg"]:
            p = os.path.join(mask_dir, base+ext)
            if os.path.exists(p):
                mask_path = p
                break

        if mask_path:
            imgs.append(img_path)
            masks.append(mask_path)

print("数据:", len(imgs))

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    classes=NUM_CLASSES
).to(DEVICE)

loss_fn = torch.nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

loss_list = []
acc_list = []

EPOCHS = 10
BATCH = 4

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for i in range(0, len(imgs), BATCH):
        batch_imgs = []
        batch_masks = []
        for j in range(i, min(i+BATCH, len(imgs))):
            img = cv2.imread(imgs[j])
            mask = cv2.imread(masks[j])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
            mask = rgb2label(mask)
            img = torch.tensor(img).permute(2,0,1).float()/255
            mask = torch.tensor(mask).long()
            img = F.interpolate(img.unsqueeze(0),(256,256),mode="bilinear",align_corners=False).squeeze(0)
            mask = F.interpolate(mask.unsqueeze(0).unsqueeze(0).float(),(256,256),mode="nearest").squeeze().long()
            batch_imgs.append(img)
            batch_masks.append(mask)

        imgs_t = torch.stack(batch_imgs).to(DEVICE)
        masks_t = torch.stack(batch_masks).to(DEVICE)
        out = model(imgs_t)
        loss = loss_fn(out, masks_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
        pred = torch.argmax(out,1)
        correct += (pred == masks_t).sum().item()
        total += masks_t.numel()

    acc = correct / total
    loss_list.append(total_loss)
    acc_list.append(acc)
    print(f"loss={total_loss:.3f} acc={acc:.3f}")
torch.save(model.state_dict(), SAVE_MODEL)




plt.plot(loss_list)
plt.title("loss")
plt.show()

plt.plot(acc_list)
plt.title("acc")
plt.show()


model.eval()

with torch.no_grad():
    for i in range(len(imgs)):

        img = cv2.imread(imgs[i])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ori = img.copy()
        img_r = cv2.resize(img, (256, 256))
        x = torch.tensor(img_r).permute(2,0,1).float()/255
        x = x.unsqueeze(0).to(DEVICE)
        out = model(x)
        pred = torch.argmax(out,1).squeeze().cpu().numpy()
        mask_rgb = label2rgb(pred)

        cv2.imwrite(
            f"{PRED_DIR}/mask_{i}.png",
            cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR)
        )
        ori_r = cv2.resize(ori, (256, 256))
        overlay_img = (ori_r * 0.5 + mask_rgb * 0.5).astype(np.uint8)

        cv2.imwrite(
            f"{PRED_DIR}/overlay_{i}.png",
            cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR)
        )