from pathlib import Path
import subprocess
import shutil
import cv2
import numpy as np
import torch
import torch.nn as nn

# =========================
# 0) 基本設定
# =========================
MODEL_PATH = Path("./runs_unet_pothole/best_unet_polygonmask.pth")
OUT_DIR = Path("./predict_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 512

# 建議改成你 threshold sweep 找到的最佳值
THRESH = 0.45

# 影片建議提高，減少小雜訊框
MIN_AREA = 500
MORPH_KERNEL = 5

# temporal smoothing（影片穩定化）
USE_TEMPORAL_SMOOTHING = True
TEMPORAL_ALPHA = 0.7
# 說明：
# smooth_prob = alpha * current_prob + (1-alpha) * prev_prob
# alpha 越大 -> 越偏向當前幀
# alpha 越小 -> 越平滑，但反應較慢

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}

# ffmpeg 設定
# 若 ffmpeg 不在 PATH，請改成完整路徑，例如：
# FFMPEG_BIN = r"C:\ffmpeg\bin\ffmpeg.exe"
FFMPEG_BIN = r"C:\Users\cj6ru8cl6\Desktop\nschool\information\ffmpeg-2026-03-05-git-74cfcd1c69-essentials_build\bin\ffmpeg.exe"


# =========================
# 1) U-Net 模型（需與訓練一致）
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
# 2) 載入模型
# =========================
def load_model(model_path: Path = MODEL_PATH, device: str = DEVICE):
    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型：{model_path}")

    model = UNet().to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


# =========================
# 3) 工具函數
# =========================
def list_images_in_dir(path: Path):
    imgs = []
    for ext in IMAGE_EXTS:
        imgs += list(path.glob(f"*{ext}"))
    return sorted(imgs)


def apply_morphology(bin_mask: np.ndarray, morph_kernel: int = 0):
    if morph_kernel and morph_kernel > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel))
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, k)
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k)
    return bin_mask


def adjust_brightness_bgr(img_bgr: np.ndarray, brightness: int = 0):
    """
    brightness:
        0   = 不調整
        >0  = 變亮
        <0  = 變暗
    """
    if brightness == 0:
        return img_bgr

    img = img_bgr.astype(np.int16) + int(brightness)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def mask_to_bboxes(bin_mask: np.ndarray, min_area: int = 200):
    """
    將 binary mask 轉成多個 bbox
    bin_mask: 0/1 或 0/255
    回傳:
        boxes: list of (x1, y1, x2, y2, area)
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


def draw_bboxes(img_bgr: np.ndarray, boxes, color=(0, 0, 255), thickness=2, prefix="PR"):
    out = img_bgr.copy()
    for i, (x1, y1, x2, y2, area) in enumerate(boxes):
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        txt = f"{prefix}{i} a={area}"
        cv2.putText(out, txt, (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out


def check_ffmpeg_available(ffmpeg_bin: str = FFMPEG_BIN):
    ffmpeg_path = shutil.which(ffmpeg_bin)
    return ffmpeg_path is not None or Path(ffmpeg_bin).exists()


def transcode_to_h264(input_video: Path, output_video: Path, ffmpeg_bin: str = FFMPEG_BIN):
    """
    用 ffmpeg 將影片轉為較適合瀏覽器播放的格式
    """
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", str(input_video),
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_video)
    ]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg 轉檔失敗。\n"
            f"cmd: {' '.join(cmd)}\n"
            f"stderr:\n{proc.stderr}"
        )

    if not output_video.exists():
        raise RuntimeError(f"ffmpeg 轉檔後找不到輸出影片：{output_video}")


# =========================
# 4) 核心：單一 frame 推論
# =========================
@torch.no_grad()
def infer_prob_map(
    model,
    frame_bgr: np.ndarray,
    device: str = DEVICE,
    img_size: int = IMG_SIZE,
    brightness: int = 0,
):
    """
    只做模型 forward，輸出原圖大小的 probability map
    回傳：
        prob_up: [H,W], float32, 0~1
        frame_bgr_adjusted: 套用亮度後的 BGR 圖
    """
    frame_bgr = adjust_brightness_bgr(frame_bgr, brightness)

    h0, w0 = frame_bgr.shape[:2]
    rgb0 = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    rgb_rs = cv2.resize(rgb0, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    x = torch.from_numpy(rgb_rs).float().permute(2, 0, 1) / 255.0
    x = x.unsqueeze(0).to(device)

    logits = model(x)
    prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)

    prob_up = cv2.resize(prob, (w0, h0), interpolation=cv2.INTER_LINEAR)
    return prob_up, frame_bgr


@torch.no_grad()
def prob_to_result(
    prob_up: np.ndarray,
    frame_bgr: np.ndarray,
    thresh: float = THRESH,
    min_area: int = MIN_AREA,
    morph_kernel: int = MORPH_KERNEL,
    brightness: int = 0,
):
    """
    將 probability map 轉成：
    - binary mask
    - bbox
    - overlay
    """
    bin_up = (prob_up >= thresh).astype(np.uint8)
    bin_up = apply_morphology(bin_up, morph_kernel)

    boxes = mask_to_bboxes(bin_up, min_area=min_area)

    overlay = frame_bgr.copy()

    # 畫輪廓（綠）
    cnts, _ = cv2.findContours((bin_up * 255).astype(np.uint8),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 2)

    # 畫框（紅）
    overlay = draw_bboxes(overlay, boxes, color=(0, 0, 255), thickness=2, prefix="PR")

    fg_ratio = bin_up.mean() * 100
    txt = (
        f"boxes={len(boxes)} | fg%={fg_ratio:.3f} | "
        f"thr={thresh:.2f} | minA={min_area} | morph={morph_kernel} | br={brightness}"
    )
    cv2.putText(overlay, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return bin_up, boxes, overlay


@torch.no_grad()
def predict_one_frame(
    model,
    frame_bgr: np.ndarray,
    device: str = DEVICE,
    img_size: int = IMG_SIZE,
    thresh: float = THRESH,
    min_area: int = MIN_AREA,
    morph_kernel: int = MORPH_KERNEL,
    brightness: int = 0,
):
    """
    圖片與影片共用的單幀推論
    """
    prob_up, frame_bgr_adj = infer_prob_map(
        model=model,
        frame_bgr=frame_bgr,
        device=device,
        img_size=img_size,
        brightness=brightness,
    )

    bin_up, boxes, overlay = prob_to_result(
        prob_up=prob_up,
        frame_bgr=frame_bgr_adj,
        thresh=thresh,
        min_area=min_area,
        morph_kernel=morph_kernel,
        brightness=brightness,
    )

    return prob_up, bin_up, boxes, overlay


# =========================
# 5) 圖片預測
# =========================
def predict_one_image(
    model,
    img_path: str | Path,
    out_dir: str | Path = OUT_DIR,
    device: str = DEVICE,
    img_size: int = IMG_SIZE,
    thresh: float = THRESH,
    min_area: int = MIN_AREA,
    morph_kernel: int = MORPH_KERNEL,
    brightness: int = 0,
):
    img_path = Path(img_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"讀不到圖片：{img_path}")

    prob, mask, boxes, overlay = predict_one_frame(
        model=model,
        frame_bgr=bgr,
        device=device,
        img_size=img_size,
        thresh=thresh,
        min_area=min_area,
        morph_kernel=morph_kernel,
        brightness=brightness,
    )

    overlay_path = (out_dir / f"{img_path.stem}_overlay.png").resolve()
    mask_path = (out_dir / f"{img_path.stem}_mask.png").resolve()

    cv2.imwrite(str(overlay_path), overlay)
    cv2.imwrite(str(mask_path), (mask * 255).astype(np.uint8))

    return {
        "type": "image",
        "input_path": str(img_path),
        "overlay_path": str(overlay_path),
        "mask_path": str(mask_path),
        "boxes": boxes,
    }


# =========================
# 6) 影片預測（含 temporal smoothing + ffmpeg）
# =========================
def predict_one_video(
    model,
    video_path: str | Path,
    out_dir: str | Path = OUT_DIR,
    device: str = DEVICE,
    img_size: int = IMG_SIZE,
    thresh: float = THRESH,
    min_area: int = MIN_AREA,
    morph_kernel: int = MORPH_KERNEL,
    brightness: int = 0,
    ffmpeg_bin: str = FFMPEG_BIN,
    use_temporal_smoothing: bool = USE_TEMPORAL_SMOOTHING,
    temporal_alpha: float = TEMPORAL_ALPHA,
):
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # OpenCV 暫時輸出
    temp_raw_video = (out_dir / f"{video_path.stem}_raw.mp4").resolve()
    final_video = (out_dir / f"{video_path.stem}_pred.mp4").resolve()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(temp_raw_video), fourcc, fps, (width, height))

    prev_prob_up = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 先取得當前幀 probability map
        prob_up, frame_adj = infer_prob_map(
            model=model,
            frame_bgr=frame,
            device=device,
            img_size=img_size,
            brightness=brightness,
        )

        # temporal smoothing
        if use_temporal_smoothing and prev_prob_up is not None:
            prob_up = temporal_alpha * prob_up + (1.0 - temporal_alpha) * prev_prob_up

        prev_prob_up = prob_up.copy()

        # probability -> mask / bbox / overlay
        bin_up, boxes, overlay = prob_to_result(
            prob_up=prob_up,
            frame_bgr=frame_adj,
            thresh=thresh,
            min_area=min_area,
            morph_kernel=morph_kernel,
            brightness=brightness,
        )

        cv2.putText(
            overlay,
            f"frame={frame_idx} | temporal={'on' if use_temporal_smoothing else 'off'}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        writer.write(overlay)
        frame_idx += 1

    cap.release()
    writer.release()

    if not temp_raw_video.exists():
        raise RuntimeError(f"OpenCV 影片輸出失敗：{temp_raw_video}")

    ffmpeg_ok = check_ffmpeg_available(ffmpeg_bin)
    if not ffmpeg_ok:
        raise RuntimeError(
            f"找不到 ffmpeg 指令：{ffmpeg_bin}\n"
            "請先安裝 ffmpeg，或把 FFMPEG_BIN 改成 ffmpeg.exe 的完整路徑。"
        )

    transcode_to_h264(temp_raw_video, final_video, ffmpeg_bin=ffmpeg_bin)

    return {
        "type": "video",
        "input_path": str(video_path),
        "output_video_path": str(final_video),
        "temp_raw_video_path": str(temp_raw_video),
    }


# =========================
# 7) 資料夾圖片批次推論
# =========================
def predict_image_folder(
    model,
    folder_path: str | Path,
    out_dir: str | Path = OUT_DIR,
    device: str = DEVICE,
    img_size: int = IMG_SIZE,
    thresh: float = THRESH,
    min_area: int = MIN_AREA,
    morph_kernel: int = MORPH_KERNEL,
    brightness: int = 0,
):
    folder_path = Path(folder_path)
    imgs = list_images_in_dir(folder_path)
    if len(imgs) == 0:
        raise RuntimeError(f"資料夾中沒有圖片：{folder_path}")

    results = []
    for p in imgs:
        res = predict_one_image(
            model=model,
            img_path=p,
            out_dir=out_dir,
            device=device,
            img_size=img_size,
            thresh=thresh,
            min_area=min_area,
            morph_kernel=morph_kernel,
            brightness=brightness,
        )
        results.append(res)

    return results


# =========================
# 8) 統一入口
# =========================
def predict_media(
    model,
    media_path: str | Path,
    out_dir: str | Path = OUT_DIR,
    device: str = DEVICE,
    img_size: int = IMG_SIZE,
    thresh: float = THRESH,
    min_area: int = MIN_AREA,
    morph_kernel: int = MORPH_KERNEL,
    brightness: int = 0,
    ffmpeg_bin: str = FFMPEG_BIN,
):
    media_path = Path(media_path)

    if media_path.is_dir():
        return predict_image_folder(
            model=model,
            folder_path=media_path,
            out_dir=out_dir,
            device=device,
            img_size=img_size,
            thresh=thresh,
            min_area=min_area,
            morph_kernel=morph_kernel,
            brightness=brightness,
        )

    suffix = media_path.suffix.lower()

    if suffix in IMAGE_EXTS:
        return predict_one_image(
            model=model,
            img_path=media_path,
            out_dir=out_dir,
            device=device,
            img_size=img_size,
            thresh=thresh,
            min_area=min_area,
            morph_kernel=morph_kernel,
            brightness=brightness,
        )

    elif suffix in VIDEO_EXTS:
        return predict_one_video(
            model=model,
            video_path=media_path,
            out_dir=out_dir,
            device=device,
            img_size=img_size,
            thresh=thresh,
            min_area=min_area,
            morph_kernel=morph_kernel,
            brightness=brightness,
            ffmpeg_bin=ffmpeg_bin,
        )

    else:
        raise ValueError(f"不支援的檔案格式：{media_path.suffix}")


# =========================
# 9) main（本地測試）
# =========================
def main():
    TEST_PATH = Path(r"C:\Users\cj6ru8cl6\Desktop\nschool\information\Pothole_Segmentation_YOLOv8\sample_video.mp4")

    print("MODEL_PATH:", MODEL_PATH)
    print("TEST_PATH:", TEST_PATH)
    print("DEVICE:", DEVICE)
    print("ffmpeg available:", check_ffmpeg_available())
    print("temporal smoothing:", USE_TEMPORAL_SMOOTHING, "alpha=", TEMPORAL_ALPHA)

    model = load_model(MODEL_PATH, DEVICE)

    result = predict_media(
        model=model,
        media_path=TEST_PATH,
        out_dir=OUT_DIR,
        device=DEVICE,
        img_size=IMG_SIZE,
        thresh=THRESH,
        min_area=MIN_AREA,
        morph_kernel=MORPH_KERNEL,
        brightness=0,
        ffmpeg_bin=FFMPEG_BIN,
    )

    print("\n預測完成：")
    print(result)
# =========================
# Wrapper（給 main.py / Gradio 用）
# =========================
def predict_image(img_path, thresh=THRESH, brightness=0):
    model = load_model(MODEL_PATH, DEVICE)

    result = predict_one_image(
        model=model,
        img_path=img_path,
        thresh=thresh,
        brightness=brightness
    )

    img = cv2.imread(result["overlay_path"])
    img = adjust_brightness_bgr(img, brightness)
    img =cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def predict_video(video_path, thresh=THRESH, brightness=0):
    model = load_model(MODEL_PATH, DEVICE)

    result = predict_one_video(
        model=model,
        video_path=video_path,
        thresh=thresh,
        brightness=brightness
    )

    return result["output_video_path"]

if __name__ == "__main__":
    main()
