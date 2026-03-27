from pathlib import Path
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =========================
# 路徑設定
# =========================
DATA_ROOT = Path(r"C:\Users\cj6ru8cl6\Desktop\nschool\information\Pothole_Segmentation_YOLOv8")
IMG_EXTS = [".jpg", ".jpeg", ".png"]


def list_images(img_dir: Path):
    imgs = []
    for e in IMG_EXTS:
        imgs += list(img_dir.glob(f"*{e}"))
    return sorted(imgs)


def compute_mask_stats(split="train"):
    """
    統計：
    - 總圖片數
    - 空白 mask 數量
    - 前景比例（mean / median / max）
    """
    img_dir = DATA_ROOT / split / "images"
    msk_dir = DATA_ROOT / split / "masks"

    imgs = list_images(img_dir)
    if len(imgs) == 0:
        print(f"[{split}] 沒有找到圖片：{img_dir}")
        return

    empty = 0
    ratios = []

    for im in imgs:
        mk = msk_dir / (im.stem + ".png")
        m = cv2.imread(str(mk), cv2.IMREAD_GRAYSCALE)

        if m is None:
            print(f"[{split}] 缺少 mask: {mk}")
            empty += 1
            ratios.append(0.0)
            continue

        fg = int((m > 127).sum())
        total = m.shape[0] * m.shape[1]
        ratio = fg / total
        ratios.append(ratio)

        if fg == 0:
            empty += 1

    ratios = np.array(ratios, dtype=np.float32)

    print(f"\n===== [{split}] Mask 統計 =====")
    print(f"總圖片數: {len(imgs)}")
    print(f"空白 mask 數量: {empty}")
    print(f"空白比例: {empty / len(imgs):.3f}")
    print(f"前景比例 mean  : {ratios.mean():.6f}")
    print(f"前景比例 median: {np.median(ratios):.6f}")
    print(f"前景比例 max   : {ratios.max():.6f}")


def visualize_samples(split="train", k=3, seed=42):
    """
    隨機抽 k 張圖，顯示：
    - 原圖
    - mask
    - overlay
    """
    img_dir = DATA_ROOT / split / "images"
    msk_dir = DATA_ROOT / split / "masks"

    imgs = list_images(img_dir)
    if len(imgs) == 0:
        print(f"[{split}] 沒有找到圖片：{img_dir}")
        return

    random.seed(seed)
    k = min(k, len(imgs))
    sample = random.sample(imgs, k=k)

    print(f"\n===== [{split}] 隨機抽樣顯示 {k} 張 =====")

    for im_path in sample:
        mk_path = msk_dir / (im_path.stem + ".png")

        img = cv2.imread(str(im_path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"讀不到圖片: {im_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        msk = cv2.imread(str(mk_path), cv2.IMREAD_GRAYSCALE)
        if msk is None:
            print(f"讀不到 mask: {mk_path}")
            continue

        msk_bin = (msk > 127)

        overlay = img.copy()
        overlay[msk_bin] = (
            overlay[msk_bin] * 0.5 + np.array([255, 0, 0]) * 0.5
        ).astype(np.uint8)

        fg_ratio = msk_bin.mean() * 100

        plt.figure(figsize=(12, 4))
        plt.suptitle(f"{im_path.name} | fg%={fg_ratio:.3f}")

        plt.subplot(1, 3, 1)
        plt.title("Image")
        plt.imshow(img)
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.title("Mask")
        plt.imshow(msk_bin, cmap="gray")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.title("Overlay")
        plt.imshow(overlay)
        plt.axis("off")

        plt.tight_layout()
        plt.show()


def main():
    # 1) 統計 train / valid
    compute_mask_stats("train")
    compute_mask_stats("valid")

    # 2) 視覺化抽樣
    visualize_samples("train", k=3, seed=42)
    visualize_samples("valid", k=3, seed=42)


if __name__ == "__main__":
    main()