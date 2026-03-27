from pathlib import Path
import cv2
import gradio as gr

from predict_unet import load_model, predict_media, MODEL_PATH, DEVICE

# =========================
# 1) 載入模型（只載一次）
# =========================
model = load_model(MODEL_PATH, DEVICE)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}


# =========================
# 2) 小工具：亮度調整
# =========================
def adjust_brightness_bgr(img_bgr, brightness=0):
    """
    brightness:
        0   = 不調整
        >0  = 變亮
        <0  = 變暗
    """
    if img_bgr is None:
        return None
    if brightness == 0:
        return img_bgr

    img = img_bgr.astype("int16") + int(brightness)
    img = img.clip(0, 255).astype("uint8")
    return img


# =========================
# 3) 產生預覽（圖片 / 影片第一幀）
# =========================
def make_preview(file_obj, brightness):
    """
    回傳：
    - 原始預覽圖（numpy RGB）
    - 亮度調整後預覽圖（numpy RGB）
    - 預覽文字
    """
    if file_obj is None:
        return None, None, "尚未上傳檔案。"

    path = Path(file_obj)
    suffix = path.suffix.lower()

    # ---- 圖片 ----
    if suffix in IMAGE_EXTS:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            return None, None, f"讀不到圖片：{path}"

        adj = adjust_brightness_bgr(bgr, int(brightness))

        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_adj = cv2.cvtColor(adj, cv2.COLOR_BGR2RGB)

        msg = (
            f"圖片預覽完成\n"
            f"檔案：{path.name}\n"
            f"亮度調整值：{int(brightness)}"
        )
        return rgb_orig, rgb_adj, msg

    # ---- 影片（取第一幀當預覽）----
    elif suffix in VIDEO_EXTS:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None, None, f"無法開啟影片：{path}"

        ret, frame = cap.read()
        cap.release()

        if not ret or frame is None:
            return None, None, f"無法讀取影片第一幀：{path}"

        adj = adjust_brightness_bgr(frame, int(brightness))

        rgb_orig = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_adj = cv2.cvtColor(adj, cv2.COLOR_BGR2RGB)

        msg = (
            f"影片預覽完成（顯示第一幀）\n"
            f"檔案：{path.name}\n"
            f"亮度調整值：{int(brightness)}"
        )
        return rgb_orig, rgb_adj, msg

    else:
        return None, None, f"不支援的檔案格式：{path.suffix}"


# =========================
# 4) 核心推論
# =========================
def gradio_predict(file_obj, location, threshold, brightness):
    """
    - 圖片：回傳 output_image 路徑
    - 影片：回傳 output_video 路徑
    """
    if file_obj is None:
        return None, None, "請先上傳圖片或影片。"

    input_path = Path(file_obj)

    try:
        result = predict_media(
            model=model,
            media_path=input_path,
            thresh=float(threshold),
            brightness=int(brightness),
        )

        # ---- 圖片 ----
        if isinstance(result, dict) and result.get("type") == "image":
            overlay_path = Path(result["overlay_path"]).resolve()
            boxes = result.get("boxes", [])

            msg_lines = [
                "辨識完成（圖片）",
                f"地點：{location if str(location).strip() else '未輸入'}",
                f"輸入檔案：{result['input_path']}",
                f"輸出圖片：{overlay_path}",
                f"Threshold：{threshold:.2f}",
                f"亮度調整：{int(brightness)}",
                f"偵測框數量：{len(boxes)}",
            ]

            if len(boxes) > 0:
                msg_lines.append("bbox 資訊：")
                for i, (x1, y1, x2, y2, area) in enumerate(boxes):
                    msg_lines.append(
                        f"  PR{i}: x1={x1}, y1={y1}, x2={x2}, y2={y2}, area={area}"
                    )

            return str(overlay_path), None, "\n".join(msg_lines)

        # ---- 影片 ----
        elif isinstance(result, dict) and result.get("type") == "video":
            out_video = Path(result["output_video_path"]).resolve()

            if not out_video.exists():
                return None, None, f"影片已推論完成，但找不到輸出檔案：{out_video}"

            file_size_mb = out_video.stat().st_size / (1024 * 1024)

            msg_lines = [
                "辨識完成（影片）",
                f"地點：{location if str(location).strip() else '未輸入'}",
                f"輸入檔案：{result['input_path']}",
                f"輸出影片：{out_video}",
                f"Threshold：{threshold:.2f}",
                f"亮度調整：{int(brightness)}",
                f"檔案大小：{file_size_mb:.2f} MB",
            ]

            return None, str(out_video), "\n".join(msg_lines)

        # ---- 資料夾 ----
        elif isinstance(result, list):
            msg_lines = [
                "辨識完成（圖片資料夾）",
                f"地點：{location if str(location).strip() else '未輸入'}",
                f"共處理 {len(result)} 張圖片",
                f"Threshold：{threshold:.2f}",
                f"亮度調整：{int(brightness)}",
            ]
            return None, None, "\n".join(msg_lines)

        else:
            return None, None, f"未知輸出格式：{result}"

    except Exception as e:
        return None, None, f"執行失敗：{str(e)}"


# =========================
# 5) 建立 Gradio 介面
# =========================
with gr.Blocks(title="道路坑洞辨識系統") as demo:
    gr.Markdown("# 道路坑洞辨識系統")
    gr.Markdown("請上傳一張道路圖片或一支影片，系統會自動辨識坑洞位置並輸出結果。")
    gr.Markdown("可先透過亮度預覽比較原始畫面與調整後畫面，再進行辨識。")

    # ---- 上傳 + 控制區 ----
    with gr.Row():
        with gr.Column(scale=1, min_width=260):
            input_file = gr.File(
                label="上傳圖片或影片",
                file_count="single",
                type="filepath"
            )

            location_input = gr.Textbox(
                label="輸入地點",
                placeholder="例如：台北市信義區松仁路 或 GPS 座標"
            )

        with gr.Column(scale=2, min_width=420):
            threshold_slider = gr.Slider(
                minimum=0.10,
                maximum=0.90,
                value=0.45,
                step=0.01,
                label="Threshold（左右拉桿）"
            )

            brightness_slider = gr.Slider(
                minimum=-100,
                maximum=100,
                value=0,
                step=1,
                label="亮度調整（負數變暗，正數變亮）"
            )

    # ---- 預覽區 ----
    with gr.Row():
        preview_original = gr.Image(label="原始預覽", type="numpy")
        preview_adjusted = gr.Image(label="亮度調整後預覽", type="numpy")

    preview_text = gr.Textbox(label="預覽資訊", lines=4)

    # ---- 按鈕 ----
    with gr.Row():
        run_btn = gr.Button("開始辨識")

    # ---- 輸出區 ----
    with gr.Row():
        output_image = gr.Image(label="圖片辨識結果", type="filepath")
        output_video = gr.Video(label="影片辨識結果")

    output_text = gr.Textbox(label="辨識資訊", lines=15)

    # 上傳檔案時更新預覽
    input_file.change(
        fn=make_preview,
        inputs=[input_file, brightness_slider],
        outputs=[preview_original, preview_adjusted, preview_text]
    )

    # 調整亮度時更新預覽
    brightness_slider.change(
        fn=make_preview,
        inputs=[input_file, brightness_slider],
        outputs=[preview_original, preview_adjusted, preview_text]
    )

    # 開始辨識
    run_btn.click(
        fn=gradio_predict,
        inputs=[input_file, location_input, threshold_slider, brightness_slider],
        outputs=[output_image, output_video, output_text]
    )


# =========================
# 6) 啟動
# =========================
if __name__ == "__main__":
    demo.launch()