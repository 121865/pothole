from pathlib import Path
import random
import csv
from datetime import datetime

import cv2
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# =========================
# 0) 路徑與超參數
# =========================
DATA_ROOT = Path(r"C:\Users\cj6ru8cl6\Desktop\nschool\information\Pothole_Segmentation_YOLOv8")
OUT_DIR = Path("./runs_unet_pothole")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 512
BATCH = 4
EPOCHS = 80
LR = 1e-3

# precision-friendly
THRESH = 0.50
POS_WEIGHT = 6.0
FOCAL_ALPHA = 0.6
FOCAL_GAMMA = 2.0

# threshold sweep
USE_THRESHOLD_SWEEP = True
SWEEP_THRESHOLDS = np.arange(0.20, 0.81, 0.05)   # 0.20 ~ 0.80

# bbox preview 參數
MIN_AREA = 200
MORPH_KERNEL = 0

SEED = 42
IMG_EXTS = [".jpg", ".jpeg", ".png"]

# =========================
# Resume / Logging 行為
# =========================
RESUME = True
RESUME_FROM = "best"   # "best" or "last"
RESET_LOGS_WHEN_NOT_RESUME = True

BEST_CKPT = OUT_DIR / "best_unet_polygonmask.pth"
LAST_CKPT = OUT_DIR / "last_unet_polygonmask.pth"
METRICS_CSV = OUT_DIR / "metrics.csv"
BEST_TXT = OUT_DIR / "best.txt"


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(SEED)

# =========================
# 1) Dataset
# =========================
class PotholeMaskDS(Dataset):
    """
    讀取 images + masks（polygon 真 mask）
    mask 是 0/255，轉成 0/1 float
    """
    def __init__(self, split="train", img_size=512, augment=False):
        self.split = split
        self.img_size = img_size
        self.augment = augment

        self.img_dir = DATA_ROOT / split / "images"
        self.msk_dir = DATA_ROOT / split / "masks"

        self.imgs = []
        for e in IMG_EXTS:
            self.imgs += list(self.img_dir.glob(f"*{e}"))
        self.imgs = sorted(self.imgs)

        if len(self.imgs) == 0:
            raise RuntimeError(f"[{split}] No images found in: {self.img_dir}")

        # 檢查對應 mask 是否存在（只做提示）
        missing = 0
        for p in self.imgs[:50]:
            if not (self.msk_dir / (p.stem + ".png")).exists():
                missing += 1
        if missing > 0:
            print(f"[warn] [{split}] sample check: {missing}/50 masks missing. (missing -> zeros mask)")

    def __len__(self):
        return len(self.imgs)

    def _read_img(self, p: Path):
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def _read_mask(self, p: Path, shape_hw):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            h, w = shape_hw
            return np.zeros((h, w), dtype=np.uint8)
        return m

    def _augment_pair(self, img, mask):
        """
        對 image / mask 做資料擴增
        目前只保留：
        1. 亮度 / 對比變化
        2. 模糊

        因為資料集視角固定，所以移除：
        - 左右翻轉
        - 上下翻轉
        - 旋轉
        """
        # 1) 亮度 / 對比變化（只改 image）
        if np.random.rand() < 0.7:
            alpha = np.random.uniform(0.8, 1.2)   # contrast
            beta = np.random.uniform(-25, 25)     # brightness
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        # 2) 模糊（只改 image）
        if np.random.rand() < 0.3:
            k = np.random.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)

        # mask 保持 0/1
        mask = (mask > 0.5).astype(np.float32)

        return img, mask

    def __getitem__(self, idx):
        im_path = self.imgs[idx]
        mk_path = self.msk_dir / (im_path.stem + ".png")

        img = self._read_img(im_path)
        h0, w0 = img.shape[:2]
        mask = self._read_mask(mk_path, (h0, w0))

        # resize
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        # binarize
        mask = (mask > 127).astype(np.float32)

        # augmentation
        if self.augment:
            img, mask = self._augment_pair(img, mask)

        x = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0  # [3,H,W]
        y = torch.from_numpy(mask).float().unsqueeze(0)             # [1,H,W]
        return x, y, str(im_path)


# =========================
# 2) U-Net
# =========================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super().__init__()
        self.d1 = DoubleConv(in_ch, 64);   self.p1 = nn.MaxPool2d(2)
        self.d2 = DoubleConv(64, 128);     self.p2 = nn.MaxPool2d(2)
        self.d3 = DoubleConv(128, 256);    self.p3 = nn.MaxPool2d(2)
        self.d4 = DoubleConv(256, 512);    self.p4 = nn.MaxPool2d(2)

        self.mid = DoubleConv(512, 1024)

        self.u4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.c4 = DoubleConv(1024, 512)
        self.u3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.c3 = DoubleConv(512, 256)
        self.u2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.c2 = DoubleConv(256, 128)
        self.u1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.c1 = DoubleConv(128, 64)

        self.out = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        x1 = self.d1(x)
        x2 = self.d2(self.p1(x1))
        x3 = self.d3(self.p2(x2))
        x4 = self.d4(self.p3(x3))
        xm = self.mid(self.p4(x4))

        y4 = self.u4(xm)
        y4 = self.c4(torch.cat([y4, x4], dim=1))
        y3 = self.u3(y4)
        y3 = self.c3(torch.cat([y3, x3], dim=1))
        y2 = self.u2(y3)
        y2 = self.c2(torch.cat([y2, x2], dim=1))
        y1 = self.u1(y2)
        y1 = self.c1(torch.cat([y1, x1], dim=1))
        return self.out(y1)


# =========================
# 3) Loss / Metrics
# =========================
def soft_dice_loss(prob, target, eps=1e-6):
    inter = (prob * target).sum(dim=(2, 3))
    union = prob.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * inter + eps) / (union + eps)
    return 1 - dice.mean()


class FocalLoss(nn.Module):
    """
    Binary Focal Loss for segmentation (logits input)
    """
    def __init__(self, alpha=0.6, gamma=2.0, pos_weight=6.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.register_buffer("pos_w", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=self.pos_w
        )
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class FocalDiceLoss(nn.Module):
    def __init__(self, alpha=0.6, gamma=2.0, pos_weight=6.0, dice_w=1.0, focal_w=1.0):
        super().__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma, pos_weight=pos_weight)
        self.dice_w = dice_w
        self.focal_w = focal_w

    def forward(self, logits, target):
        prob = torch.sigmoid(logits)
        loss_dice = soft_dice_loss(prob, target)
        loss_focal = self.focal(logits, target)
        return self.dice_w * loss_dice + self.focal_w * loss_focal


@torch.no_grad()
def dice_score(prob, target, thresh=0.5, eps=1e-6):
    pred = (prob > thresh).float()
    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * inter + eps) / (union + eps)
    return dice.mean().item()


# =========================
# 4) Train / Val / Preview / Logging
# =========================
@torch.no_grad()
def validate(model, loader, crit):
    model.eval()
    losses, dices = [], []
    for x, y, _ in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        logits = model(x)
        loss = crit(logits, y).item()
        prob = torch.sigmoid(logits)
        d = dice_score(prob, y, thresh=THRESH)
        losses.append(loss)
        dices.append(d)
    return float(np.mean(losses)), float(np.mean(dices))


@torch.no_grad()
def find_best_threshold(model, loader, thresholds, device=DEVICE):
    """
    在 validation set 上掃一組 thresholds，找出最佳 Dice
    回傳：
    - best_thr
    - best_dice
    - sweep_result(dict): {thr: avg_dice}
    """
    model.eval()

    all_probs = []
    all_targets = []

    for x, y, _ in loader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        prob = torch.sigmoid(logits)

        all_probs.append(prob.cpu())
        all_targets.append(y.cpu())

    all_probs = torch.cat(all_probs, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    sweep_result = {}
    best_thr = None
    best_dice = -1.0

    for thr in thresholds:
        d = dice_score(all_probs, all_targets, thresh=float(thr))
        sweep_result[float(thr)] = d

        if d > best_dice:
            best_dice = d
            best_thr = float(thr)

    return best_thr, best_dice, sweep_result


def mask_to_bboxes(bin_mask: np.ndarray, min_area: int = 200):
    """
    bin_mask: (H,W) 0/1 or 0/255
    return: list of (x1,y1,x2,y2, area)
    """
    if bin_mask.max() <= 1:
        m = (bin_mask * 255).astype(np.uint8)
    else:
        m = bin_mask.astype(np.uint8)

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((x, y, x + w, y + h, int(area)))

    boxes.sort(key=lambda x: x[-1], reverse=True)
    return boxes


def draw_bboxes(img_bgr: np.ndarray, boxes, color=(0, 0, 255), thickness=2, prefix=""):
    out = img_bgr.copy()
    for i, (x1, y1, x2, y2, area) in enumerate(boxes):
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        if prefix is not None:
            txt = f"{prefix}{i} a={area}"
            cv2.putText(out, txt, (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return out


@torch.no_grad()
def save_val_preview_bboxes(model, loader, out_png: Path, max_items=3, note="",
                            min_area=200, morph_kernel=0):
    """
    bbox 版預覽：畫出所有框
    GT: 綠框, Pred: 紅框
    """
    model.eval()
    items = []
    for x, y, paths in loader:
        x = x.to(DEVICE)
        logits = model(x)
        prob = torch.sigmoid(logits).cpu().numpy()[:, 0]  # [B,H,W]
        y_np = y.numpy()[:, 0]
        x_np = x.cpu().numpy().transpose(0, 2, 3, 1) * 255.0
        x_np = x_np.astype(np.uint8)

        for i in range(x_np.shape[0]):
            items.append((x_np[i], y_np[i], prob[i], paths[i]))
            if len(items) >= max_items:
                break
        if len(items) >= max_items:
            break

    rows = []
    for img_rgb, gt, pr, pth in items:
        gt_bin = (gt > 0.5).astype(np.uint8)
        pr_bin = (pr > THRESH).astype(np.uint8)

        if morph_kernel and morph_kernel > 0:
            k = np.ones((morph_kernel, morph_kernel), np.uint8)
            pr_bin = cv2.morphologyEx(pr_bin, cv2.MORPH_OPEN, k)
            pr_bin = cv2.morphologyEx(pr_bin, cv2.MORPH_CLOSE, k)

        gt_boxes = mask_to_bboxes(gt_bin, min_area=min_area)
        pr_boxes = mask_to_bboxes(pr_bin, min_area=min_area)

        vis = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        vis = draw_bboxes(vis, gt_boxes, color=(0, 255, 0), thickness=2, prefix="GT")
        vis = draw_bboxes(vis, pr_boxes, color=(0, 0, 255), thickness=2, prefix="PR")

        text1 = f"GT={len(gt_boxes)} | PR={len(pr_boxes)} | thr={THRESH:.2f} | minA={min_area} | morph={morph_kernel}"
        text2 = Path(pth).name
        cv2.putText(vis, text1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(vis, text2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        if note:
            cv2.putText(vis, note, (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        rows.append(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))

    if rows:
        canvas = np.concatenate(rows, axis=0)
        cv2.imwrite(str(out_png), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def init_logs(reset: bool):
    """
    reset=True: 重新訓練 -> 重置 metrics.csv / best.txt
    reset=False: resume -> 沿用舊檔（接續寫入）
    """
    if reset:
        if METRICS_CSV.exists():
            METRICS_CSV.unlink()
        if BEST_TXT.exists():
            BEST_TXT.unlink()

    if not METRICS_CSV.exists():
        with open(METRICS_CSV, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "time", "epoch",
                "train_loss", "val_loss",
                f"val_dice@{THRESH:.2f}",
                "best_dice",
                "best_thr",
                "best_thr_dice"
            ])

    if not BEST_TXT.exists():
        with open(BEST_TXT, "w", encoding="utf-8") as f:
            f.write("best_dice: -1\nbest_ckpt:\n")


def append_metrics(
    epoch: int,
    train_loss: float,
    val_loss: float,
    val_dice: float,
    best_dice: float,
    best_thr: float,
    best_thr_dice: float
):
    with open(METRICS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            datetime.now().isoformat(timespec="seconds"),
            epoch,
            f"{train_loss:.6f}",
            f"{val_loss:.6f}",
            f"{val_dice:.6f}",
            f"{best_dice:.6f}",
            f"{best_thr:.4f}",
            f"{best_thr_dice:.6f}",
        ])


def write_best(best_dice: float, ckpt: Path, best_thr: float | None = None, best_thr_dice: float | None = None):
    with open(BEST_TXT, "w", encoding="utf-8") as f:
        f.write(f"best_dice: {best_dice:.6f}\n")
        f.write(f"best_ckpt: {ckpt}\n")
        if best_thr is not None:
            f.write(f"best_thr: {best_thr:.4f}\n")
        if best_thr_dice is not None:
            f.write(f"best_thr_dice: {best_thr_dice:.6f}\n")


def read_best_from_txt():
    if not BEST_TXT.exists():
        return -1.0
    txt = BEST_TXT.read_text(encoding="utf-8", errors="ignore")
    best = -1.0
    for line in txt.splitlines():
        if line.startswith("best_dice:"):
            try:
                best = float(line.split(":", 1)[1].strip())
            except Exception:
                best = -1.0
    return best


def main():
    print("DATA_ROOT:", DATA_ROOT)
    print("DEVICE:", DEVICE)
    print("torch cuda available:", torch.cuda.is_available())

    resume_ckpt = BEST_CKPT if RESUME_FROM.lower() == "best" else LAST_CKPT
    do_resume = RESUME and resume_ckpt.exists()

    reset_logs = (not do_resume) and RESET_LOGS_WHEN_NOT_RESUME
    init_logs(reset=reset_logs)

    train_ds = PotholeMaskDS("train", img_size=IMG_SIZE, augment=True)
    val_ds = PotholeMaskDS("valid", img_size=IMG_SIZE, augment=False)
    print(f"train size={len(train_ds)}, val size={len(val_ds)}")

    train_ld = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_ld = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    model = UNet().to(DEVICE)
    crit = FocalDiceLoss(
        alpha=FOCAL_ALPHA,
        gamma=FOCAL_GAMMA,
        pos_weight=POS_WEIGHT,
        dice_w=1.0,
        focal_w=1.0
    ).to(DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=LR)

    if do_resume:
        print(f"🔁 RESUME enabled. Loading weights from: {resume_ckpt}")
        state = torch.load(resume_ckpt, map_location=DEVICE)
        model.load_state_dict(state)
        best_dice = read_best_from_txt()
        if best_dice < 0:
            best_dice = -1.0
        print(f"   loaded best_dice(from best.txt): {best_dice:.6f}")
    else:
        print("🆕 Training from scratch.")
        best_dice = -1.0
        write_best(best_dice, BEST_CKPT)

    for ep in range(1, EPOCHS + 1):
        model.train()
        pbar = tqdm(train_ld, desc=f"Epoch {ep}/{EPOCHS}")
        tr_losses = []

        for x, y, _ in pbar:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)
            loss = crit(logits, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            tr_losses.append(loss.item())
            pbar.set_postfix(loss=float(np.mean(tr_losses)))

        train_loss = float(np.mean(tr_losses))
        val_loss, val_d = validate(model, val_ld, crit)

        # threshold sweep
        if USE_THRESHOLD_SWEEP:
            best_thr, best_thr_dice, sweep_result = find_best_threshold(
                model=model,
                loader=val_ld,
                thresholds=SWEEP_THRESHOLDS,
                device=DEVICE
            )
        else:
            best_thr, best_thr_dice, sweep_result = THRESH, val_d, {}

        # Update best FIRST（仍以固定 THRESH 的 val_d 為主）
        improved = val_d > best_dice
        if improved:
            best_dice = val_d
            torch.save(model.state_dict(), BEST_CKPT)
            write_best(best_dice, BEST_CKPT, best_thr, best_thr_dice)
            print(f"✅ saved BEST -> {BEST_CKPT} (dice={best_dice:.4f})")

        # Always save last
        torch.save(model.state_dict(), LAST_CKPT)

        # Log metrics
        append_metrics(
            ep,
            train_loss,
            val_loss,
            val_d,
            best_dice,
            best_thr,
            best_thr_dice
        )

        print(f"[val] loss={val_loss:.4f}, dice@{THRESH:.2f}={val_d:.4f} (best={best_dice:.4f})")
        if USE_THRESHOLD_SWEEP:
            print(f"[sweep] best_thr={best_thr:.2f}, best_dice={best_thr_dice:.4f}")

        # Preview
        preview_path = OUT_DIR / "val_preview_bboxes.png"
        note = (
            f"epoch={ep} dice@{THRESH:.2f}={val_d:.4f} "
            f"best={best_dice:.4f} sweep_thr={best_thr:.2f} sweep_dice={best_thr_dice:.4f}"
        )
        save_val_preview_bboxes(
            model, val_ld, preview_path,
            max_items=3, note=note,
            min_area=MIN_AREA,
            morph_kernel=MORPH_KERNEL
        )
        print(f"  preview saved -> {preview_path}")

    print("\nTraining done.")
    print("Best dice:", best_dice)
    print("Best model:", BEST_CKPT)
    print("Last model:", LAST_CKPT)
    print("metrics.csv:", METRICS_CSV)
    print("best.txt:", BEST_TXT)


if __name__ == "__main__":
    main()