"""
EvoSmart LPR v82.0 - TİCARİ SÜRÜM
==================================
🚀 ULTRA HIZ - Ultralytics + OpenVINO entegrasyonu
🎯 TEK PLAKA - Sadece en iyi plaka tespiti
⚡ SIFIR KASMA - Optimize edilmiş pipeline
🔤 EasyOCR - Hızlı karakter tanıma
"""

import cv2
import time
import requests
import threading
import numpy as np
import re
import os
import warnings
import logging
import queue
import sys
import gc
from datetime import datetime
from collections import Counter, deque

# ==========================================
# 🛑 HATA SUSTURUCU
# ==========================================
warnings.simplefilter('ignore')
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ==========================================
# 🔧 YAPILANDIRMA
# ==========================================
API_URL = "http://localhost:8000"
CURRENT_FILE_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_FILE_PATH))
IMAGE_FOLDER = os.path.join(PROJECT_ROOT, 'captured_images')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
VINO_MODEL_DIR = os.path.join(os.path.dirname(CURRENT_FILE_PATH), 'vinomodel')

for d in [IMAGE_FOLDER, DATA_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

from flask import Flask, Response, send_from_directory, jsonify

app = Flask(__name__)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

# ==========================================
# 📊 GLOBAL DURUM
# ==========================================
OCR_STATUS = {
    'total_reads': 0,
    'last_ocr_result': '',
    'last_ocr_time': 0,
    'avg_read_time_ms': 0,
    'reads_per_minute': 0
}

READ_STATS = {
    'times': deque(maxlen=50),
    'last_minute_reads': deque(maxlen=60)
}

# ==========================================
# 🖥️ DONANIM
# ==========================================
class HardwareDetector:
    def __init__(self):
        self.has_cuda = False
        self.cpu_cores = os.cpu_count() or 4
        self.device = 'cpu'
        try:
            import torch
            if torch.cuda.is_available():
                self.has_cuda = True
                self.device = 'cuda'
                print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
                return
        except:
            pass
        print(f"ℹ️ CPU Modu ({self.cpu_cores} çekirdek)")
        cv2.setNumThreads(min(self.cpu_cores, 4))

HARDWARE = HardwareDetector()

# ==========================================
# ⚙️ PERFORMANS AYARLARI
# ==========================================
class PerformanceConfig:
    def __init__(self):
        self.detection_interval = 0.03  # 30ms
        self.resolution = (640, 480)
        self.jpeg_quality = 65
        self.conf_threshold = 0.25
        self.buffer_size = 10
        self.motion_threshold = 200
        self.plate_display_time = 2.0
        self.confirm_count = 2
        self.ocr_confidence = 35
        self.plate_cooldown = 5
        self._load_from_api()
    
    def _load_from_api(self):
        try:
            res = requests.get(f"{API_URL}/api/settings", timeout=2)
            if res.status_code == 200:
                data = res.json()
                self.confirm_count = int(data.get('confirm_count', 2))
                self.ocr_confidence = int(data.get('ocr_confidence', 35))
                self.plate_cooldown = int(data.get('plate_cooldown', 5))
        except:
            pass
    
    def reload(self):
        self._load_from_api()

PERF = PerformanceConfig()

# ==========================================
# 🔒 BUFFERLAR
# ==========================================
jpeg_buffers = {}
raw_frames = {}
detection_overlays = {}
buffer_lock = threading.RLock()

# ==========================================
# 📦 MODEL YÜKLEME - Ultralytics OpenVINO
# ==========================================
print("\n" + "="*60)
print("   EvoSmart LPR v82.0 - TİCARİ SÜRÜM")
print("="*60)

PLATE_MODEL = None
MODEL_TYPE = None

print("\n>> 1. Plaka Modeli Yükleniyor...")

from ultralytics import YOLO

# OpenVINO modelini dene
vino_xml = os.path.join(VINO_MODEL_DIR, 'license_plate_detector.xml')
pt_model = os.path.join(os.path.dirname(CURRENT_FILE_PATH), 'plate_model.pt')

if os.path.exists(vino_xml):
    try:
        PLATE_MODEL = YOLO(vino_xml, task='detect')
        MODEL_TYPE = "OpenVINO"
        print(f"   ✅ OpenVINO Model Yüklendi")
    except Exception as e:
        print(f"   ⚠️ OpenVINO yüklenemedi: {e}")
        PLATE_MODEL = None

if PLATE_MODEL is None and os.path.exists(pt_model):
    try:
        PLATE_MODEL = YOLO(pt_model)
        MODEL_TYPE = "PyTorch"
        if HARDWARE.has_cuda:
            PLATE_MODEL.to('cuda')
        print(f"   ✅ PyTorch Model Yüklendi")
    except Exception as e:
        print(f"   ❌ Model yüklenemedi: {e}")

if PLATE_MODEL is None:
    print("   ❌ HİÇBİR MODEL BULUNAMADI!")
else:
    print(f"   📊 Model Tipi: {MODEL_TYPE}")

# ==========================================
# 🔤 EasyOCR
# ==========================================
GLOBAL_READER = None

print("\n>> 2. EasyOCR Yükleniyor...")
try:
    import easyocr
    EASYOCR_DIR = os.path.join(MODELS_DIR, 'easyocr')
    os.makedirs(EASYOCR_DIR, exist_ok=True)
    
    GLOBAL_READER = easyocr.Reader(
        ['en'],
        gpu=HARDWARE.has_cuda,
        verbose=False,
        quantize=True,
        model_storage_directory=EASYOCR_DIR
    )
    print("   ✅ EasyOCR Hazır")
except Exception as e:
    print(f"   ❌ EasyOCR Hata: {e}")

# ==========================================
# 🧹 PLAKA TEMİZLEYİCİ
# ==========================================
class TRPlateCleaner:
    LETTER_TO_NUM = {'O':'0','Q':'0','D':'0','I':'1','L':'1','J':'1','Z':'2','E':'3','A':'4','H':'4','S':'5','G':'6','C':'6','B':'8','P':'9','R':'9'}
    NUM_TO_LETTER = {'0':'O','1':'I','2':'Z','4':'A','5':'S','6':'G','8':'B','9':'P'}
    VALID_CITIES = set([str(i).zfill(2) for i in range(1, 82)])
    
    @staticmethod
    def clean(text):
        if not text:
            return None
        raw = re.sub(r'[^A-Z0-9]', '', text.upper())
        if len(raw) < 7 or len(raw) > 9:
            return None
        
        # Gürültü temizle
        while len(raw) > 7 and raw[-1] in '1IJL7T|':
            raw = raw[:-1]
        while len(raw) > 7 and raw[0] in 'IJL|T':
            raw = raw[1:]
        
        if len(raw) < 7 or len(raw) > 8:
            return None
        
        chars = list(raw)
        
        # İl kodu düzelt
        for i in range(2):
            if chars[i] in TRPlateCleaner.LETTER_TO_NUM:
                chars[i] = TRPlateCleaner.LETTER_TO_NUM[chars[i]]
            elif not chars[i].isdigit():
                return None
        
        city = ''.join(chars[:2])
        if city not in TRPlateCleaner.VALID_CITIES:
            return None
        
        # Harf bölümü
        letter_end = 2
        while letter_end < len(chars) and letter_end < 5:
            if chars[letter_end].isdigit():
                break
            if chars[letter_end] in TRPlateCleaner.NUM_TO_LETTER:
                chars[letter_end] = TRPlateCleaner.NUM_TO_LETTER[chars[letter_end]]
            letter_end += 1
        
        # Son rakamlar
        for i in range(letter_end, len(chars)):
            if chars[i] in TRPlateCleaner.LETTER_TO_NUM:
                chars[i] = TRPlateCleaner.LETTER_TO_NUM[chars[i]]
        
        final = ''.join(chars)
        if re.match(r'^(\d{2})([A-Z]{1,3})(\d{2,4})$', final):
            return final
        return None

# ==========================================
# 🖼️ GÖRÜNTÜ İYİLEŞTİRME
# ==========================================
def enhance_plate(crop):
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if w < 30 or h < 8:
        return None
    
    # Büyüt
    scale = max(2.0, 150 / w)
    img = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    
    # Gri
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Kontrast
    gray = cv2.convertScaleAbs(gray, alpha=1.3, beta=5)
    
    # Kenarlık
    gray = cv2.copyMakeBorder(gray, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    
    return gray

# ==========================================
# 🎨 PLAKA ÇİZİCİ
# ==========================================
def draw_plate_box(img, x1, y1, x2, y2):
    """Sadece plaka kutusunu çiz"""
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

def draw_plate_text(img, text, y_pos):
    """Okunan plakayı göster"""
    if not text:
        return
    h, w = img.shape[:2]
    
    # Arka plan
    box_w, box_h = 220, 45
    x = (w - box_w) // 2
    y = y_pos
    
    cv2.rectangle(img, (x, y), (x + box_w, y + box_h), (255, 255, 255), -1)
    cv2.rectangle(img, (x, y), (x + box_w, y + box_h), (0, 0, 0), 2)
    
    # TR şerit
    cv2.rectangle(img, (x, y), (x + 22, y + box_h), (180, 50, 40), -1)
    
    # Metin
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, 0.9, 2)
    tx = x + 22 + (box_w - 22 - tw) // 2
    ty = y + (box_h + th) // 2
    cv2.putText(img, text, (tx, ty), font, 0.9, (0, 0, 0), 2)

# ==========================================
# 📹 RTSP OKUYUCU
# ==========================================
class RTSPReader:
    def __init__(self, url, cam_id):
        self.url = url
        self.cam_id = cam_id
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self.connected = False
        self.fps = 0
    
    def start(self):
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()
    
    def _loop(self):
        while self.running:
            if not self.connected or self.cap is None:
                try:
                    if self.cap:
                        self.cap.release()
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|buffer_size;1048576|fflags;nobuffer"
                    self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
                    if self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        ret, f = self.cap.read()
                        if ret:
                            self.connected = True
                            with self.lock:
                                self.frame = f
                            print(f"✅ [{self.cam_id}] Bağlandı")
                except:
                    pass
                time.sleep(1)
                continue
            
            try:
                self.cap.grab()
                ret, f = self.cap.read()
                if ret and f is not None:
                    with self.lock:
                        self.frame = f
                else:
                    self.connected = False
            except:
                self.connected = False
            time.sleep(0.01)
    
    def get_frame(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None, self.connected
    
    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()

# ==========================================
# 🔍 OCR WORKER
# ==========================================
class OCRWorker(threading.Thread):
    def __init__(self, wid):
        super().__init__(daemon=True)
        self.wid = wid
    
    def run(self):
        while True:
            try:
                task = ocr_queue.get(timeout=1)
                if task is None:
                    break
                self.process(*task)
                ocr_queue.task_done()
            except queue.Empty:
                continue
            except:
                try:
                    ocr_queue.task_done()
                except:
                    pass
    
    def process(self, camera, crop, full_frame, box):
        try:
            # Görüntü iyileştir
            enhanced = enhance_plate(crop)
            if enhanced is None:
                return
            
            if GLOBAL_READER is None:
                return
            
            # OCR
            results = GLOBAL_READER.readtext(
                enhanced,
                detail=1,
                batch_size=1,
                allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
            )
            
            if not results:
                return
            
            # Sonuçları birleştir
            texts = []
            min_conf = PERF.ocr_confidence / 100.0
            for (_, text, conf) in results:
                if conf >= min_conf:
                    texts.append(text)
            
            merged = ''.join(texts)
            if len(merged) < 5:
                return
            
            # Temizle
            cleaned = TRPlateCleaner.clean(merged)
            if not cleaned:
                return
            
            now = time.time()
            
            # Spam kontrolü
            if cleaned == camera.last_plate and now - camera.last_time < PERF.plate_cooldown:
                return
            
            # Oylama
            camera.plate_buffer.append(cleaned)
            
            if len(camera.plate_buffer) >= PERF.confirm_count:
                most_common, count = Counter(camera.plate_buffer).most_common(1)[0]
                
                if count >= PERF.confirm_count:
                    # PLAKA OKUNDU!
                    print(f"\n🚀 [{camera.cam_id}] PLAKA: {most_common}")
                    
                    OCR_STATUS['total_reads'] += 1
                    OCR_STATUS['last_ocr_result'] = most_common
                    OCR_STATUS['last_ocr_time'] = now
                    
                    # Kaydet
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"{most_common}_{ts}_{camera.cam_id}.jpg"
                    try:
                        cv2.imwrite(os.path.join(IMAGE_FOLDER, filename), full_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    except:
                        pass
                    
                    # API
                    threading.Thread(target=camera.send_to_api, args=(most_common, filename), daemon=True).start()
                    
                    # Güncelle
                    camera.last_plate = most_common
                    camera.last_time = now
                    camera.plate_buffer.clear()
                    
                    # Overlay
                    with buffer_lock:
                        if camera.cam_id in detection_overlays:
                            detection_overlays[camera.cam_id]['plate_text'] = most_common
                            detection_overlays[camera.cam_id]['text_timer'] = now + PERF.plate_display_time
                else:
                    if len(camera.plate_buffer) > 4:
                        camera.plate_buffer = camera.plate_buffer[-2:]
        except:
            pass

ocr_queue = queue.Queue(maxsize=PERF.buffer_size)

# ==========================================
# 📷 KAMERA STREAM
# ==========================================
class CameraStream(threading.Thread):
    def __init__(self, slot):
        super().__init__(daemon=True)
        self.slot = slot
        self.cam_id = f"CAM-0{slot}"
        self.config = None
        self.cap = None
        self.rtsp = None
        self.running = True
        self.connected = False
        
        self.plate_buffer = []
        self.last_plate = ""
        self.last_time = 0
        
        self.fps = 0
        self.frame_count = 0
        self.fps_time = time.time()
        
        self._set_status("BAŞLATILIYOR")
    
    def _set_status(self, text):
        img = np.zeros((PERF.resolution[1], PERF.resolution[0], 3), dtype=np.uint8)
        cv2.putText(img, text, (PERF.resolution[0]//4, PERF.resolution[1]//2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100,100,100), 2)
        cv2.putText(img, self.cam_id, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)
        _, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 50])
        with buffer_lock:
            jpeg_buffers[self.cam_id] = jpg.tobytes()
    
    def update_config(self, cfg):
        if self.config == cfg:
            return
        if self.rtsp:
            self.rtsp.stop()
            self.rtsp = None
        if self.cap:
            self.cap.release()
            self.cap = None
        self.config = cfg
        self.connected = False
        if cfg:
            print(f"[{self.cam_id}] {cfg['name']}")
        else:
            self._set_status("SLOT BOŞ")
    
    def _connect(self):
        try:
            src = self.config['source']
            ctype = self.config['type']
            
            if ctype == 'WEBCAM':
                idx = int(src) if str(src).isdigit() else src
                self.cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(idx)
                if self.cap.isOpened():
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.connected = True
                    return True
            else:
                url = src
                if self.config.get('rtsp_user'):
                    url = src.replace("rtsp://", f"rtsp://{self.config['rtsp_user']}:{self.config['rtsp_pass']}@")
                self.rtsp = RTSPReader(url, self.cam_id)
                self.rtsp.start()
                for _ in range(30):
                    time.sleep(0.1)
                    if self.rtsp.connected:
                        self.connected = True
                        return True
        except Exception as e:
            print(f"❌ [{self.cam_id}] {e}")
        return False
    
    def send_to_api(self, plate, filename):
        try:
            requests.post(f"{API_URL}/api/log-plate", json={
                "plate": plate, "confidence": 0.99,
                "camera_id": self.cam_id,
                "image_path": f"{API_URL}/images/{filename}"
            }, timeout=2)
        except:
            pass
    
    def run(self):
        while self.running:
            if not self.config:
                time.sleep(0.5)
                continue
            
            if self.rtsp and self.rtsp.connected and not self.connected:
                self.connected = True
                with buffer_lock:
                    detection_overlays[self.cam_id] = {'box': None, 'plate_text': '', 'text_timer': 0}
            
            if not self.connected and not self.rtsp:
                self._set_status("BAĞLANIYOR...")
                if not self._connect():
                    time.sleep(1)
                    continue
                with buffer_lock:
                    detection_overlays[self.cam_id] = {'box': None, 'plate_text': '', 'text_timer': 0}
            
            # Frame al
            frame = None
            if self.rtsp:
                frame, conn = self.rtsp.get_frame()
                if not conn:
                    self._set_status("BAĞLANTI KESİLDİ")
                    self.connected = False
                    time.sleep(0.1)
                    continue
            elif self.cap:
                ret, frame = self.cap.read()
                if not ret:
                    self.connected = False
                    continue
            
            if frame is None:
                time.sleep(0.01)
                continue
            
            # FPS
            self.frame_count += 1
            if time.time() - self.fps_time >= 1.0:
                self.fps = self.frame_count
                self.frame_count = 0
                self.fps_time = time.time()
            
            # Resize
            frame = cv2.resize(frame, PERF.resolution, interpolation=cv2.INTER_NEAREST)
            
            with buffer_lock:
                raw_frames[self.cam_id] = frame.copy()
                
                display = frame.copy()
                overlay = detection_overlays.get(self.cam_id, {})
                
                # Plaka kutusu çiz
                box = overlay.get('box')
                if box:
                    draw_plate_box(display, *box)
                
                # Plaka metni
                plate_text = overlay.get('plate_text', '')
                text_timer = overlay.get('text_timer', 0)
                if plate_text and time.time() < text_timer:
                    draw_plate_text(display, plate_text, PERF.resolution[1] - 60)
                
                # Bilgi
                cv2.putText(display, f"{self.config['name']} | {self.fps} FPS", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1)
                cv2.putText(display, MODEL_TYPE or "N/A", (PERF.resolution[0]-80, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,200,0), 1)
                
                _, jpg = cv2.imencode('.jpg', display, [cv2.IMWRITE_JPEG_QUALITY, PERF.jpeg_quality])
                jpeg_buffers[self.cam_id] = jpg.tobytes()
            
            time.sleep(0.005)

# ==========================================
# 🔍 MERKEZ DEDEKTÖR
# ==========================================
class CentralDetector(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.prev_frames = {}
        self.roi_cache = {}
        self.last_roi_check = 0
    
    def load_roi(self):
        try:
            res = requests.get(f"{API_URL}/api/camera/roi-all", timeout=1)
            if res.status_code == 200:
                self.roi_cache = {int(k): v for k, v in res.json().items()}
        except:
            pass
    
    def get_roi(self, cam_id):
        try:
            slot = int(cam_id.split("-")[1])
            if slot in self.roi_cache:
                rd = self.roi_cache[slot]
                if rd.get('enabled') and rd.get('roi'):
                    r = rd['roi']
                    if r.get('x2', 0) > r.get('x1', 0):
                        return r
        except:
            pass
        return None
    
    def run(self):
        print(f">> Dedektör Başlatıldı ({MODEL_TYPE})")
        self.load_roi()
        
        while True:
            time.sleep(PERF.detection_interval)
            
            with buffer_lock:
                cams = list(raw_frames.items())
            
            if not cams:
                continue
            
            # ROI güncelle
            if time.time() - self.last_roi_check > 10:
                self.load_roi()
                self.last_roi_check = time.time()
            
            for cam_id, frame in cams:
                self._process(cam_id, frame)
    
    def _process(self, cam_id, frame):
        if PLATE_MODEL is None:
            return
        
        # Hareket algılama
        small = cv2.resize(frame, (160, 120))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        
        if cam_id not in self.prev_frames:
            self.prev_frames[cam_id] = gray
            return
        
        diff = cv2.absdiff(self.prev_frames[cam_id], gray)
        motion = np.sum(diff > 25)
        self.prev_frames[cam_id] = gray
        
        # Hareket yoksa temizle
        if motion < PERF.motion_threshold:
            with buffer_lock:
                if cam_id in detection_overlays:
                    detection_overlays[cam_id]['box'] = None
            return
        
        # ROI
        det_frame = frame
        offset = (0, 0)
        roi = self.get_roi(cam_id)
        if roi:
            fh, fw = frame.shape[:2]
            sx, sy = fw / 640, fh / 480
            x1 = int(max(0, roi['x1'] * sx))
            y1 = int(max(0, roi['y1'] * sy))
            x2 = int(min(fw, roi['x2'] * sx))
            y2 = int(min(fh, roi['y2'] * sy))
            if x2 > x1 + 50 and y2 > y1 + 20:
                det_frame = frame[y1:y2, x1:x2]
                offset = (x1, y1)
        
        # TESPİT - Ultralytics ile
        try:
            results = PLATE_MODEL(
                det_frame,
                conf=PERF.conf_threshold,
                imgsz=640,
                verbose=False,
                classes=[0]
            )
        except:
            return
        
        best_box = None
        best_conf = 0
        best_crop = None
        
        for r in results:
            if r.boxes is None or len(r.boxes) == 0:
                continue
            
            for i, box in enumerate(r.boxes.xyxy.cpu().numpy()):
                conf = float(r.boxes.conf[i].cpu().numpy())
                x1, y1, x2, y2 = map(int, box[:4])
                
                # Offset ekle
                x1 += offset[0]
                y1 += offset[1]
                x2 += offset[0]
                y2 += offset[1]
                
                # Boyut kontrolü
                w, h = x2 - x1, y2 - y1
                if w < 40 or h < 12 or w > 400 or h > 150:
                    continue
                
                # En iyi kutuyu seç
                if conf > best_conf:
                    best_conf = conf
                    best_box = (x1, y1, x2, y2)
                    
                    # Crop al
                    pad = 2
                    cy1 = max(0, y1 - pad)
                    cy2 = min(frame.shape[0], y2 + pad)
                    cx1 = max(0, x1 - pad)
                    cx2 = min(frame.shape[1], x2 + pad)
                    best_crop = frame[cy1:cy2, cx1:cx2].copy()
        
        # Overlay güncelle
        with buffer_lock:
            if cam_id in detection_overlays:
                detection_overlays[cam_id]['box'] = best_box
        
        # OCR kuyruğuna ekle
        if best_crop is not None and best_crop.size > 0:
            cam_obj = None
            for e in engines:
                if e.cam_id == cam_id:
                    cam_obj = e
                    break
            
            if cam_obj and ocr_queue.qsize() < PERF.buffer_size:
                try:
                    ocr_queue.put_nowait((cam_obj, best_crop, frame.copy(), best_box))
                except:
                    pass

# ==========================================
# 🌐 FLASK API
# ==========================================
def gen_mjpeg(cam_id):
    while True:
        with buffer_lock:
            data = jpeg_buffers.get(cam_id)
        if data:
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + data + b'\r\n'
        time.sleep(0.03)

@app.route('/video_feed/<cam_id>')
def video_feed(cam_id):
    return Response(gen_mjpeg(cam_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/images/<path:fn>')
def serve_img(fn):
    return send_from_directory(IMAGE_FOLDER, fn)

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'version': 'v82.0', 'model': MODEL_TYPE})

@app.route('/ocr-status')
def ocr_status():
    return jsonify(OCR_STATUS)

@app.route('/stats')
def stats():
    return jsonify({
        'model': MODEL_TYPE,
        'total_reads': OCR_STATUS['total_reads'],
        'cameras': {e.cam_id: {'connected': e.connected, 'fps': e.fps} for e in engines}
    })

# ==========================================
# 🔄 CONFIG LISTENER
# ==========================================
def config_listener():
    last_perf = 0
    while True:
        try:
            res = requests.get(f"{API_URL}/api/cameras", timeout=2)
            if res.status_code == 200:
                cams = res.json()
                slot_map = {1: None, 2: None, 3: None, 4: None}
                for c in cams:
                    slot_map[c['slot']] = c
                for e in engines:
                    e.update_config(slot_map[e.slot])
            
            if time.time() - last_perf > 10:
                PERF.reload()
                last_perf = time.time()
        except:
            pass
        time.sleep(3)

# ==========================================
# 🚀 BAŞLAT
# ==========================================
engines = []

if __name__ == "__main__":
    print("\n>> 3. OCR Workers...")
    for i in range(3):
        OCRWorker(i+1).start()
    print("   ✅ 3 Worker Hazır")
    
    print("\n>> 4. Kameralar...")
    for i in range(4):
        cam = CameraStream(i+1)
        cam.start()
        engines.append(cam)
    print("   ✅ 4 Slot Hazır")
    
    print("\n>> 5. Dedektör...")
    CentralDetector().start()
    
    print("\n>> 6. Config Listener...")
    threading.Thread(target=config_listener, daemon=True).start()
    
    print("\n" + "="*60)
    print("   ✅ EvoSmart LPR v82.0 HAZIR")
    print(f"   🎯 Model: {MODEL_TYPE}")
    print(f"   ⚡ Interval: {int(PERF.detection_interval*1000)}ms")
    print("="*60 + "\n")
    
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False, threaded=True)
