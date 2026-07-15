import cv2
import time
import threading
import numpy as np
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))


class Detector:
    def __init__(self):
        self.is_running = False
        self.fps = 0
        self.latency = 0
        self.frame_count = 0
        self.current_frame = None
        self.model = None
        self.conf_threshold = 0.5
        self.device = "cpu"
        self.class_names = [
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
            "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
            "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
            "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
            "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
            "toothbrush"
        ]

    def load_model(self, model_path="models/yolox_s.pth"):
        """Загружает модель YOLOX"""
        print("[Детектор] Загрузка модели YOLOX...")

        try:
            from yolox.exp import get_exp
            from yolox.utils import postprocess
            import glob

            # ===== ИЩЕМ КОНФИГ В ПАПКЕ ПРОЕКТА =====
            # У нас есть папка yolox/exp/default/yolox_s.py
            exp_path = "yolox/exp/default/yolox_s.py"

            # Проверяем, есть ли файл
            if not Path(exp_path).exists():
                # Если нет — ищем рекурсивно
                files = glob.glob("**/yolox_s.py", recursive=True)
                if files:
                    exp_path = files[0]
                    print(f"[Детектор] Найден конфиг: {exp_path}")
                else:
                    print("[Детектор] ❌ Конфиг не найден!")
                    return False
            else:
                print(f"[Детектор] Конфиг найден: {exp_path}")

            # Загружаем конфиг
            exp = get_exp(exp_path)
            self.model = exp.get_model()

            # Проверяем модель
            if not Path(model_path).exists():
                print(f"[Детектор] ❌ Модель не найдена: {model_path}")
                return False

            print(f"[Детектор] Загрузка весов из {model_path}...")
            ckpt = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(ckpt["model"])
            self.model.eval()
            self.model.to(self.device)

            print("[Детектор] ✅ YOLOX загружен успешно!")
            return True

        except Exception as e:
            print(f"[Детектор] ❌ Ошибка загрузки: {e}")
            import traceback
            traceback.print_exc()
            return False

    def start(self, source=0):
        if self.is_running:
            return
        self.is_running = True
        print(f"[Детектор] Запущен! Источник: {source}")
        thread = threading.Thread(target=self._process_video, args=(source,))
        thread.daemon = True
        thread.start()

    def stop(self):
        self.is_running = False
        print("[Детектор] Остановлен!")

    def _process_video(self, source):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[Детектор] ❌ Ошибка: не удалось открыть {source}")
            return

        start_time = time.time()
        frame_count = 0

        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            frame_count += 1
            self.frame_count = frame_count

            infer_start = time.time()
            detections = self._run_inference(frame)
            self.latency = (time.time() - infer_start) * 1000

            frame = self._draw_detections(frame, detections)
            self.current_frame = frame.copy()

            for det in detections:
                if det['confidence'] > self.conf_threshold:
                    self._create_event(det, frame)

            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                self.fps = frame_count / elapsed

            try:
                from api import update_status
                update_status({"fps": self.fps, "latency": self.latency, "frame_count": self.frame_count})
            except:
                pass

            cv2.imshow("YOLOX Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def _run_inference(self, frame):
        """Реальный инференс YOLOX"""
        if self.model is None:
            print("[Детектор] Модель не загружена!")
            return []

        try:
            from yolox.utils import postprocess

            h, w = frame.shape[:2]
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (640, 640))
            img = torch.from_numpy(img).float() / 255.0
            img = img.permute(2, 0, 1).unsqueeze(0)
            img = img.to(self.device)

            with torch.no_grad():
                outputs = self.model(img)

            # ПРОВЕРКА НА None
            dets = postprocess(
                outputs,
                num_classes=80,
                conf_thre=0.3,  # ВРЕМЕННО СНИЗИЛИ ПОРОГ, ЧТОБЫ УВИДЕТЬ ХОТЬ ЧТО-ТО
                nms_thre=0.45
            )

            if dets is None:
                print("[Детектор] Модель ничего не обнаружила")
                return []

            detections = []
            dets = dets[0].cpu().numpy()

            for det in dets:
                x1, y1, x2, y2 = det[:4].astype(int)
                conf = float(det[4])
                cls = int(det[5])
                class_name = self.class_names[cls] if cls < len(self.class_names) else f"class_{cls}"

                # Масштабируем координаты обратно
                scale_x = w / 640
                scale_y = h / 640

                detections.append({
                    "class": class_name,
                    "confidence": conf,
                    "bbox": {
                        "x": int(x1 * scale_x),
                        "y": int(y1 * scale_y),
                        "width": int((x2 - x1) * scale_x),
                        "height": int((y2 - y1) * scale_y)
                    }
                })

            return detections

        except Exception as e:
            print(f"[Детектор] ❌ Ошибка инференса: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _draw_detections(self, frame, detections):
        for det in detections:
            x = det['bbox']['x']
            y = det['bbox']['y']
            w = det['bbox']['width']
            h = det['bbox']['height']
            conf = det['confidence']
            label = det['class']

            color = (0, 255, 0) if label == "person" else (255, 0, 0)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label}: {conf * 100:.1f}%",
                        (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.putText(frame, f"FPS: {self.fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return frame

    def _create_event(self, detection, frame):
        # try:
            from event_manager import create_event
            create_event(detection, frame)
        # except Exception as e:
        #     print(f"[Детектор] ❌ Ошибка события: {e}")