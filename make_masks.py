from pathlib import Path
import cv2
import numpy as np

ROOT = Path(r"C:\Users\cj6ru8cl6\Desktop\nschool\information\Pothole_Segmentation_YOLOv8")
IMG_EXTS = [".jpg", ".jpeg", ".png"]

def polygon_label_to_mask(img_h, img_w, label_path: Path):
    """
    YOLO segmentation label format:
      class x1 y1 x2 y2 ... (normalized 0~1)
    Output:
      mask uint8 0/255
    """
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    if not label_path.exists():
        return mask

    lines = label_path.read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:
            continue

        # 第一個是 class
        coords = np.array(list(map(float, parts[1:])), dtype=np.float32)
        if coords.size % 2 != 0:
            continue

        pts = coords.reshape(-1, 2)

        # 你的資料是 normalized (0~1)
        pts[:, 0] *= img_w
        pts[:, 1] *= img_h

        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)

    return mask

def convert_split(split: str):
    img_dir = ROOT / split / "images"
    lab_dir = ROOT / split / "labels"
    out_dir = ROOT / split / "masks"      #  真正的 segmentation mask
    out_dir.mkdir(parents=True, exist_ok=True)

    imgs = []
    for e in IMG_EXTS:
        imgs += list(img_dir.glob(f"*{e}"))
    imgs = sorted(imgs)

    print(f"[{split}] images: {len(imgs)}")

    saved = 0
    for im_path in imgs:
        img = cv2.imread(str(im_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        lb = lab_dir / (im_path.stem + ".txt")

        mask = polygon_label_to_mask(h, w, lb)
        out_path = out_dir / (im_path.stem + ".png")
        cv2.imwrite(str(out_path), mask)
        saved += 1

    print(f"[{split}] masks saved: {saved} -> {out_dir}")

if __name__ == "__main__":
    print("ROOT:", ROOT, "exists:", ROOT.exists())
    convert_split("train")
    convert_split("valid")
    print("✅ done")
