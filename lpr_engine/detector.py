"""
EvoSmart LPR v81.1 - OpenVINO ULTRA HIZLI SÜRÜM
================================================
🚀 ULTRA HIZ - Saniyede 30+ plaka okuma kapasitesi
🎯 YÜKSEK DOĞRULUK - Gelişmiş Türk plaka algoritması
⚡ SIFIR GECİKME - Optimize edilmiş OpenVINO inference
🔧 OpenVINO - Yüksek performanslı plaka tespiti
🔤 EasyOCR - Karakter tanıma motoru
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
# 📊 GLOBAL DURUM DEĞİŞKENLERİ
# ==========================================
OCR_STATUS = {
    'current_engine': 'easyocr',
    'easyocr_status': 'not_loaded',
    'openvino_status': 'not_loaded',
    'last_ocr_time': 0,
    'last_ocr_result': '',
    'total_reads': 0,
    'easyocr_reads': 0,
    'engine_loaded': None,
    'avg_read_time_ms': 0,
    'reads_per_minute': 0
}

READ_STATS = {
    'times': deque(maxlen=100),
    'last_minute_reads': deque(maxlen=60)
}

# ==========================================
# 🖥️ DONANIM TESPİT
# ==========================================
class HardwareDetector:
    def __init__(self):
        self.has_cuda = False
        self.cpu_cores = os.cpu_count() or 4
        self.device = 'cpu'
        self._detect()
    
    def _detect(self):
        try:
            import torch
            if torch.cuda.is_available():
                self.has_cuda = True
                self.device = 'cuda'
                print(f"✅ NVIDIA GPU: {torch.cuda.get_device_name(0)}")
                return
        except:
            pass
        print(f"ℹ️ CPU Modu ({self.cpu_cores} çekirdek)")
        cv2.setNumThreads(min(self.cpu_cores, 8))
    
    def get_ocr_gpu_setting(self):
        return self.has_cuda

HARDWARE = HardwareDetector()

# ==========================================
# ⚙️ PERFORMANS AYARLARI - ULTRA HIZLI
# ==========================================
class PerformanceConfig:
    PRESETS = {
        'low': {
            'frame_skip': 1,
            'detection_interval': 0.04,
            'ocr_workers': 2,
            'resolution': (640, 480),
            'jpeg_quality': 50,
            'vino_conf': 0.25,
            'buffer_size': 8,
            'motion_threshold': 300,
            'plate_display_time': 1.5,
        },
        'medium': {
            'frame_skip': 0,
            'detection_interval': 0.025,
            'ocr_workers': 3,
            'resolution': (640, 480),
            'jpeg_quality': 60,
            'vino_conf': 0.20,
            'buffer_size': 10,
            'motion_threshold': 200,
            'plate_display_time': 1.5,
        },
        'high': {
            'frame_skip': 0,
            'detection_interval': 0.015,
            'ocr_workers': 4,
            'resolution': (640, 480),
            'jpeg_quality': 70,
            'vino_conf': 0.15,
            'buffer_size': 15,
            'motion_threshold': 150,
            'plate_display_time': 1.5,
        }
    }
    
    def __init__(self):
        self.current_mode = 'high'
        self.confirm_count = 3
        self.ocr_confidence = 40
        self.plate_cooldown = 8
        self.night_mode = True
        self._load_from_api()
    
    def _load_from_api(self):
        try:
            res = requests.get(f"{API_URL}/api/settings", timeout=2)
            if res.status_code == 200:
                data = res.json()
                mode = data.get('mode', 'high')
                if mode in self.PRESETS:
                    self.current_mode = mode
                self.confirm_count = int(data.get('confirm_count', 3))
                self.ocr_confidence = int(data.get('ocr_confidence', 40))
                self.plate_cooldown = int(data.get('plate_cooldown', 8))
                self.night_mode = data.get('night_mode', True)
        except:
            pass
        print(f"📊 Performans: {self.current_mode.upper()}")
    
    def get(self, key):
        return self.PRESETS[self.current_mode].get(key)
    
    def reload(self):
        self._load_from_api()

PERF = PerformanceConfig()

# ==========================================
# 🔒 THREAD-SAFE BUFFERLAR
# ==========================================
jpeg_buffers = {}
raw_frames = {}
detection_overlays = {}
buffer_lock = threading.RLock()

# ==========================================
# 📦 OpenVINO MODEL - OPTİMİZE
# ==========================================
print("\n" + "="*60)
print("   EvoSmart LPR v81.1 - OpenVINO ULTRA HIZLI")
print("="*60)

OPENVINO_COMPILED = None
OPENVINO_AVAILABLE = False
OPENVINO_INPUT_SHAPE = None

print("\n>> 1. OpenVINO Model Yükleniyor...")
try:
    from openvino import Core
    
    vino_xml = os.path.join(VINO_MODEL_DIR, 'license_plate_detector.xml')
    vino_bin = os.path.join(VINO_MODEL_DIR, 'license_plate_detector.bin')
    
    if os.path.exists(vino_xml) and os.path.exists(vino_bin):
        ie = Core()
        model = ie.read_model(model=vino_xml, weights=vino_bin)
        
        # CPU optimizasyonları
        config = {
            "PERFORMANCE_HINT": "LATENCY",
            "NUM_STREAMS": "1",
            "INFERENCE_NUM_THREADS": str(min(HARDWARE.cpu_cores, 4))
        }
        
        OPENVINO_COMPILED = ie.compile_model(model=model, device_name="CPU", config=config)
        
        # Input shape'i cache'le
        input_layer = OPENVINO_COMPILED.input(0)
        OPENVINO_INPUT_SHAPE = input_layer.shape  # [1, 3, 640, 640]
        
        OPENVINO_AVAILABLE = True
        OCR_STATUS['openvino_status'] = 'ready'
        print(f"   ✅ OpenVINO Hazır (Input: {OPENVINO_INPUT_SHAPE})")
    else:
        print(f"   ⚠️ Model dosyaları bulunamadı")
        OCR_STATUS['openvino_status'] = 'model_not_found'
        
except ImportError:
    print("   ❌ OpenVINO kurulu değil")
    OCR_STATUS['openvino_status'] = 'not_installed'
except Exception as e:
    print(f"   ❌ OpenVINO hatası: {e}")
    OCR_STATUS['openvino_status'] = f'error'

# Fallback YOLO
GLOBAL_YOLO = None
if not OPENVINO_AVAILABLE:
    print("\n>> 1b. YOLO Fallback Yükleniyor...")
    try:
        from ultralytics import YOLO
        MODEL_PATH = os.path.join(PROJECT_ROOT, 'lpr_engine', 'plate_model.pt')
        if os.path.exists(MODEL_PATH):
            GLOBAL_YOLO = YOLO(MODEL_PATH)
            if HARDWARE.has_cuda:
                GLOBAL_YOLO.to('cuda')
            print("   ✅ YOLO Hazır")
    except Exception as e:
        print(f"   ❌ YOLO hatası: {e}")

# ==========================================
# 🔤 EasyOCR
# ==========================================
GLOBAL_READER = None
OCR_LOCK = threading.Lock()

def load_easyocr():
    global GLOBAL_READER
    if GLOBAL_READER is not None:
        return True
    
    with OCR_LOCK:
        if GLOBAL_READER is not None:
            return True
        
        print("\n>> [EasyOCR] Yükleniyor...", flush=True)
        OCR_STATUS['easyocr_status'] = 'loading'
        
        try:
            import easyocr
            EASYOCR_MODELS_DIR = os.path.join(MODELS_DIR, 'easyocr')
            os.makedirs(EASYOCR_MODELS_DIR, exist_ok=True)
            
            GLOBAL_READER = easyocr.Reader(
                ['en'], 
                gpu=HARDWARE.get_ocr_gpu_setting(),
                verbose=False,
                quantize=True,
                model_storage_directory=EASYOCR_MODELS_DIR,
                download_enabled=True
            )
            OCR_STATUS['easyocr_status'] = 'ready'
            OCR_STATUS['engine_loaded'] = 'easyocr'
            print("   ✅ EasyOCR Hazır")
            return True
        except Exception as e:
            OCR_STATUS['easyocr_status'] = f'error'
            print(f"   ❌ EasyOCR Hata: {e}")
            return False

# EasyOCR yükle
print("\n>> 2. OCR Motoru Yükleniyor...")
try:
    import easyocr
    load_easyocr()
except ImportError:
    print("   ❌ EasyOCR kurulu değil!")

# ==========================================
# 🔍 OpenVINO HIZLI TESPİT
# ==========================================
def detect_plates_openvino_fast(frame, conf_threshold=0.20):
    """Ultra hızlı OpenVINO plaka tespiti"""
    if not OPENVINO_AVAILABLE or OPENVINO_COMPILED is None:
        return []
    
    try:
        orig_h, orig_w = frame.shape[:2]
        n, c, h, w = OPENVINO_INPUT_SHAPE
        
        # Hızlı resize - INTER_LINEAR daha hızlı
        resized = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # Normalize ve transpose - optimize
        input_image = resized.astype(np.float32)
        input_image /= 255.0
        input_image = input_image.transpose(2, 0, 1)
        input_image = input_image[np.newaxis, ...]
        
        # Inference
        result = OPENVINO_COMPILED([input_image])
        output = result[OPENVINO_COMPILED.output(0)]
        
        predictions = output[0]
        if predictions.shape[0] < predictions.shape[1]:
            predictions = predictions.T
        
        boxes = []
        scale_x = orig_w / w
        scale_y = orig_h / h
        
        for pred in predictions:
            if len(pred) >= 5:
                conf = pred[4] if len(pred) == 5 else float(np.max(pred[4:]))
                
                if conf > conf_threshold:
                    x_c, y_c, bw, bh = pred[:4]
                    
                    x1 = int((x_c - bw/2) * scale_x)
                    y1 = int((y_c - bh/2) * scale_y)
                    x2 = int((x_c + bw/2) * scale_x)
                    y2 = int((y_c + bh/2) * scale_y)
                    
                    # Sınır kontrolü
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(orig_w, x2), min(orig_h, y2)
                    
                    # Minimum boyut kontrolü
                    if (x2 - x1) > 30 and (y2 - y1) > 10:
                        boxes.append((x1, y1, x2, y2, conf))
        
        # Basit NMS
        if len(boxes) > 1:
            boxes = sorted(boxes, key=lambda x: x[4], reverse=True)
            keep = []
            while boxes:
                best = boxes.pop(0)
                keep.append(best)
                boxes = [b for b in boxes if iou_fast(best, b) < 0.5]
            boxes = keep
        
        return boxes
        
    except Exception as e:
        return []

def iou_fast(b1, b2):
    """Hızlı IoU hesaplama"""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    
    inter = max(0, x2-x1) * max(0, y2-y1)
    if inter == 0:
        return 0
    
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    
    return inter / (a1 + a2 - inter)

# ==========================================
# 🧹 PLAKA TEMİZLEYİCİ
# ==========================================
class TRPlateCleaner:
    LETTER_TO_NUM = {
        'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1', 'J': '1',
        'Z': '2', 'E': '3', 'A': '4', 'H': '4', 'S': '5', 'G': '6',
        'C': '6', 'B': '8', 'P': '9', 'R': '9'
    }
    NUM_TO_LETTER = {'0': 'O', '1': 'I', '2': 'Z', '4': 'A', '5': 'S', '6': 'G', '8': 'B', '9': 'P'}
    VALID_CITY_CODES = set([str(i).zfill(2) for i in range(1, 82)])
    
    @staticmethod
    def clean(text):
        if not text:
            return None
        
        raw = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        if len(raw) < 7 or len(raw) > 9:
            return None
        
        while len(raw) > 7 and raw[-1] in ['1', 'I', 'J', 'L', '7', 'T', '|']:
            raw = raw[:-1]
        while len(raw) > 7 and raw[0] in ['I', 'J', 'L', '|', 'T']:
            raw = raw[1:]
        
        if len(raw) < 7 or len(raw) > 8:
            return None
        
        chars = list(raw)
        
        for i in range(2):
            if chars[i] in TRPlateCleaner.LETTER_TO_NUM:
                chars[i] = TRPlateCleaner.LETTER_TO_NUM[chars[i]]
            elif not chars[i].isdigit():
                return None
        
        city_code = ''.join(chars[:2])
        if city_code not in TRPlateCleaner.VALID_CITY_CODES:
            return None
        
        letter_end = 2
        while letter_end < len(chars) and letter_end < 5:
            c = chars[letter_end]
            if c.isdigit():
                break
            if c in TRPlateCleaner.NUM_TO_LETTER:
                chars[letter_end] = TRPlateCleaner.NUM_TO_LETTER[c]
            letter_end += 1
        
        for i in range(letter_end, len(chars)):
            if chars[i] in TRPlateCleaner.LETTER_TO_NUM:
                chars[i] = TRPlateCleaner.LETTER_TO_NUM[chars[i]]
        
        final = ''.join(chars)
        
        pattern = r'^(\d{2})([A-Z]{1,3})(\d{2,4})$'
        if re.match(pattern, final) and len(final) >= 7 and len(final) <= 8:
            return final
        return None
    
    @staticmethod
    def similarity(p1, p2):
        if not p1 or not p2:
            return 0
        if p1 == p2:
            return 1.0
        return sum(c1 == c2 for c1, c2 in zip(p1, p2)) / max(len(p1), len(p2))

# ==========================================
# 🌙 GÖRÜNTÜ İYİLEŞTİRME
# ==========================================
def enhance_plate_crop(crop_img):
    """Hızlı plaka görüntü iyileştirme"""
    if crop_img is None or crop_img.size == 0:
        return crop_img
    
    h, w = crop_img.shape[:2]
    if w < 20 or h < 10:
        return crop_img
    
    # Boyut artır
    scale = max(2.0, 180 / w)
    img = cv2.resize(crop_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    
    # Gri tonlama
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Kontrast
    gray = cv2.convertScaleAbs(gray, alpha=1.3, beta=10)
    
    # Hafif blur
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    
    # Kenarlık
    result = cv2.copyMakeBorder(gray, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    
    return result

# ==========================================
# 🎨 DİJİTAL PLAKA ÇİZİCİ - HIZLI
# ==========================================
def draw_digital_plate(img, text, center_x, center_y, scale=1.0):
    """Ekrana dijital plaka çizer - hızlı versiyon"""
    if not text:
        return
    
    w = int(240 * scale)
    h = int(50 * scale)
    x = int(center_x - w // 2)
    y = int(center_y - h // 2)
    
    # Basit çerçeve
    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 255, 255), -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 0), 2)
    
    # TR Şerit
    blue_w = int(w * 0.1)
    cv2.rectangle(img, (x, y), (x+blue_w, y+h), (180, 50, 40), -1)
    
    # Metin
    font_scale = 1.1 * scale
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    tx = x + blue_w + (w - blue_w - tw) // 2
    ty = y + (h + th) // 2 - 2
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2)

# ==========================================
# 📹 RTSP STREAM OKUYUCU
# ==========================================
class RTSPStreamReader:
    def __init__(self, url, camera_id):
        self.url = url
        self.camera_id = camera_id
        self.cap = None
        self.frame = None
        self.frame_lock = threading.Lock()
        self.running = False
        self.connected = False
        self.last_frame_time = 0
        self.fps = 0
        self.frame_count = 0
        self.fps_start_time = time.time()
    
    def _build_capture(self):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|buffer_size;2097152|max_delay;100000|"
            "stimeout;3000000|fflags;nobuffer+discardcorrupt|flags;low_delay"
        )
        try:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
        except:
            pass
        return None
    
    def _reader_loop(self):
        reconnect_delay = 1
        errors = 0
        
        while self.running:
            if not self.connected or self.cap is None:
                if self.cap:
                    try: self.cap.release()
                    except: pass
                self.cap = self._build_capture()
                
                if self.cap and self.cap.isOpened():
                    ret, f = self.cap.read()
                    if ret and f is not None:
                        self.connected = True
                        errors = 0
                        reconnect_delay = 1
                        with self.frame_lock:
                            self.frame = f
                        self.last_frame_time = time.time()
                        print(f"✅ [{self.camera_id}] RTSP Bağlandı!")
                    else:
                        time.sleep(reconnect_delay)
                        reconnect_delay = min(reconnect_delay * 1.5, 10)
                        continue
                else:
                    time.sleep(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 1.5, 10)
                    continue
            
            try:
                self.cap.grab()
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    errors += 1
                    if errors > 5:
                        self.connected = False
                        errors = 0
                    time.sleep(0.01)
                    continue
                
                errors = 0
                with self.frame_lock:
                    self.frame = frame
                    self.last_frame_time = time.time()
                
                self.frame_count += 1
                elapsed = time.time() - self.fps_start_time
                if elapsed >= 1.0:
                    self.fps = self.frame_count / elapsed
                    self.frame_count = 0
                    self.fps_start_time = time.time()
                
                time.sleep(0.005)
                
            except:
                errors += 1
                if errors > 5:
                    self.connected = False
                time.sleep(0.05)
    
    def start(self):
        self.running = True
        threading.Thread(target=self._reader_loop, daemon=True).start()
    
    def stop(self):
        self.running = False
        if self.cap:
            try: self.cap.release()
            except: pass
    
    def get_frame(self):
        with self.frame_lock:
            if self.frame is not None:
                return self.frame.copy(), self.connected
            return None, self.connected
    
    def is_stale(self, max_age=2.0):
        return time.time() - self.last_frame_time > max_age if self.last_frame_time else True

# ==========================================
# 🔍 OCR WORKER - HIZLI
# ==========================================
class OCRWorker(threading.Thread):
    def __init__(self, worker_id):
        super().__init__()
        self.daemon = True
        self.worker_id = worker_id
    
    def run(self):
        print(f"   >> OCR Worker #{self.worker_id} Hazır")
        
        while True:
            try:
                task = ocr_queue.get(timeout=0.5)
                if task is None:
                    break
                
                start = time.time()
                self.process(*task)
                READ_STATS['times'].append((time.time() - start) * 1000)
                ocr_queue.task_done()
                
            except queue.Empty:
                continue
            except:
                try: ocr_queue.task_done()
                except: pass
    
    def process(self, camera, crop_img, full_frame):
        """Hızlı OCR işlemi"""
        try:
            h, w = crop_img.shape[:2]
            if w < 40 or h < 12:
                return
            
            # Görüntü iyileştir
            enhanced = enhance_plate_crop(crop_img)
            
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
            
            texts = []
            confs = []
            min_conf = PERF.ocr_confidence / 100.0
            
            for (_, text, conf) in results:
                if conf >= min_conf:
                    texts.append(text)
                    confs.append(conf)
            
            merged = ''.join(texts)
            if len(merged) < 4:
                return
            
            # Temizle
            cleaned = TRPlateCleaner.clean(merged)
            if not cleaned:
                return
            
            current_time = time.time()
            
            # Spam kontrolü
            cooldown = PERF.plate_cooldown
            if cleaned == camera.last_sent_plate and current_time - camera.last_sent_time < cooldown:
                return
            
            # Benzerlik kontrolü
            if camera.last_sent_plate:
                sim = TRPlateCleaner.similarity(cleaned, camera.last_sent_plate)
                if sim > 0.85 and current_time - camera.last_sent_time < (cooldown / 2):
                    return
            
            # Oylama
            camera.plate_buffer.append(cleaned)
            confirm = PERF.confirm_count
            
            if len(camera.plate_buffer) >= confirm:
                most_common, count = Counter(camera.plate_buffer).most_common(1)[0]
                
                if count >= confirm:
                    # PLAKA OKUNDU!
                    avg_conf = sum(confs) / len(confs) if confs else 0
                    print(f"\n🚀 [{camera.camera_id}] PLAKA: {most_common} | Güven: %{int(avg_conf*100)}")
                    
                    OCR_STATUS['total_reads'] += 1
                    OCR_STATUS['easyocr_reads'] += 1
                    OCR_STATUS['last_ocr_result'] = most_common
                    OCR_STATUS['last_ocr_time'] = current_time
                    
                    if READ_STATS['times']:
                        OCR_STATUS['avg_read_time_ms'] = int(sum(READ_STATS['times']) / len(READ_STATS['times']))
                    
                    READ_STATS['last_minute_reads'].append(current_time)
                    OCR_STATUS['reads_per_minute'] = len([t for t in READ_STATS['last_minute_reads'] if current_time - t < 60])
                    
                    # Kaydet
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"{most_common}_{ts}_{camera.camera_id}.jpg"
                    try:
                        cv2.imwrite(os.path.join(IMAGE_FOLDER, filename), full_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    except:
                        pass
                    
                    # API'ye gönder
                    threading.Thread(target=camera.send_to_api, args=(most_common, filename), daemon=True).start()
                    
                    # State güncelle
                    camera.last_sent_plate = most_common
                    camera.last_sent_time = current_time
                    camera.plate_buffer.clear()
                    
                    # Overlay - KISA SÜRE
                    with buffer_lock:
                        if camera.camera_id in detection_overlays:
                            detection_overlays[camera.camera_id]['text'] = most_common
                            detection_overlays[camera.camera_id]['timer'] = current_time + PERF.get('plate_display_time')
                else:
                    if len(camera.plate_buffer) > 5:
                        camera.plate_buffer = camera.plate_buffer[-2:]
                    
        except:
            pass

ocr_queue = queue.Queue(maxsize=PERF.get('buffer_size') or 15)

# ==========================================
# 📷 KAMERA STREAM
# ==========================================
class CameraStream(threading.Thread):
    def __init__(self, slot):
        super().__init__()
        self.daemon = True
        self.slot_id = slot
        self.camera_id = f"CAM-0{slot}"
        self.config = None
        self.cap = None
        self.rtsp_reader = None
        self.running = True
        self.is_connected = False
        self.cap_lock = threading.Lock()
        
        self.plate_buffer = []
        self.last_sent_plate = ""
        self.last_sent_time = 0
        
        self.frame_count = 0
        self.skip_counter = 0
        self.fps = 0
        self.fps_start_time = time.time()
        
        self._update_status_frame("BAŞLATILIYOR")
    
    def _update_status_frame(self, text):
        res = PERF.get('resolution')
        img = np.zeros((res[1], res[0], 3), dtype=np.uint8)
        cv2.putText(img, text, (res[0]//4, res[1]//2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
        cv2.putText(img, self.camera_id, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        _, jpeg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, PERF.get('jpeg_quality')])
        with buffer_lock:
            jpeg_buffers[self.camera_id] = jpeg.tobytes()
    
    def update_config(self, new_config):
        if self.config == new_config:
            return
        
        with self.cap_lock:
            if self.rtsp_reader:
                self.rtsp_reader.stop()
                self.rtsp_reader = None
            if self.cap:
                self.cap.release()
                self.cap = None
            
            self.config = new_config
            self.is_connected = False
        
        if new_config:
            print(f"[{self.camera_id}] Yapılandırıldı: {new_config['name']}")
        else:
            self._update_status_frame("SLOT BOŞ")
    
    def _connect(self):
        with self.cap_lock:
            try:
                src = self.config['source']
                cam_type = self.config['type']
                
                if cam_type == 'WEBCAM':
                    src = int(src) if str(src).isdigit() else src
                    self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if sys.platform == 'win32' else cv2.VideoCapture(src)
                    
                    if self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        self.cap.set(cv2.CAP_PROP_FPS, 30)
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        self.is_connected = True
                        return True
                else:
                    url = src
                    if self.config.get('rtsp_user'):
                        url = src.replace("rtsp://", f"rtsp://{self.config['rtsp_user']}:{self.config['rtsp_pass']}@")
                    
                    self.rtsp_reader = RTSPStreamReader(url, self.camera_id)
                    self.rtsp_reader.start()
                    
                    for _ in range(50):
                        time.sleep(0.1)
                        if self.rtsp_reader.connected:
                            self.is_connected = True
                            return True
                    return False
                    
            except Exception as e:
                print(f"❌ [{self.camera_id}] Bağlantı hatası: {e}")
            
            self.is_connected = False
            return False
    
    def send_to_api(self, plate, filename):
        try:
            requests.post(f"{API_URL}/api/log-plate", json={
                "plate": plate, "confidence": 0.99,
                "camera_id": self.camera_id,
                "image_path": f"{API_URL}/images/{filename}"
            }, timeout=2)
        except:
            pass
    
    def run(self):
        frame_skip = PERF.get('frame_skip')
        target_res = PERF.get('resolution')
        jpeg_quality = PERF.get('jpeg_quality')
        
        while self.running:
            if not self.config:
                time.sleep(0.5)
                continue
            
            if self.rtsp_reader:
                if self.rtsp_reader.connected and not self.is_connected:
                    self.is_connected = True
                    with buffer_lock:
                        detection_overlays[self.camera_id] = {'boxes': [], 'text': '', 'timer': 0}
            
            if not self.is_connected and not self.rtsp_reader:
                self._update_status_frame("BAĞLANIYOR...")
                if not self._connect():
                    time.sleep(1)
                    continue
                with buffer_lock:
                    detection_overlays[self.camera_id] = {'boxes': [], 'text': '', 'timer': 0}
            
            frame = None
            
            if self.rtsp_reader:
                frame, connected = self.rtsp_reader.get_frame()
                if not connected:
                    self._update_status_frame("BAĞLANTI KESİLDİ")
                    self.is_connected = False
                    time.sleep(0.05)
                    continue
                if frame is None:
                    time.sleep(0.01)
                    continue
            elif self.cap:
                with self.cap_lock:
                    if self.cap and self.cap.isOpened():
                        ret, frame = self.cap.read()
                        if not ret:
                            self.is_connected = False
                            continue
            
            if frame is None:
                continue
            
            self.frame_count += 1
            
            elapsed = time.time() - self.fps_start_time
            if elapsed >= 1.0:
                self.fps = self.frame_count / elapsed
                self.frame_count = 0
                self.fps_start_time = time.time()
            
            if frame_skip > 0:
                self.skip_counter += 1
                if self.skip_counter < frame_skip:
                    continue
                self.skip_counter = 0
            
            frame = cv2.resize(frame, target_res, interpolation=cv2.INTER_NEAREST)
            
            with buffer_lock:
                raw_frames[self.camera_id] = frame.copy()
                
                display_frame = frame.copy()
                
                overlay_data = detection_overlays.get(self.camera_id, {})
                boxes = overlay_data.get('boxes', [])
                plate_text = overlay_data.get('text', '')
                timer = overlay_data.get('timer', 0)
                
                # SADECE tespit edilen plaka kutularını çiz
                for (x1, y1, x2, y2) in boxes:
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Plaka metni göster - KISA SÜRE
                if plate_text and time.time() < timer:
                    h, w = display_frame.shape[:2]
                    draw_digital_plate(display_frame, plate_text, w // 2, h - 50)
                
                # Kamera bilgisi
                if self.config:
                    cv2.putText(display_frame, f"{self.config['name']} | {int(self.fps)} FPS", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # Motor göstergesi
                det_text = "VINO" if OPENVINO_AVAILABLE else "YOLO"
                cv2.putText(display_frame, det_text, (target_res[0] - 60, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 0), 1)
                
                _, jpeg = cv2.imencode('.jpg', display_frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                jpeg_buffers[self.camera_id] = jpeg.tobytes()
            
            time.sleep(0.001)

# ==========================================
# 🔍 MERKEZ DEDEKTÖR - ULTRA HIZLI
# ==========================================
class CentralDetector(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.last_detection = 0
        self.prev_frames = {}
        self.roi_cache = {}
        self.roi_last_check = 0
    
    def load_roi_settings(self):
        try:
            res = requests.get(f"{API_URL}/api/camera/roi-all", timeout=1)
            if res.status_code == 200:
                data = res.json()
                self.roi_cache = {int(k): v for k, v in data.items()} if data else {}
        except:
            pass
    
    def get_roi(self, cam_id):
        try:
            slot = int(cam_id.split("-")[1])
            if slot in self.roi_cache:
                roi_data = self.roi_cache[slot]
                if roi_data.get('enabled') and roi_data.get('roi'):
                    roi = roi_data['roi']
                    if roi.get('x2', 0) > roi.get('x1', 0) and roi.get('y2', 0) > roi.get('y1', 0):
                        return roi
        except:
            pass
        return None
    
    def run(self):
        det_type = "OpenVINO" if OPENVINO_AVAILABLE else "YOLO"
        print(f">> Merkez Dedektör Başlatıldı ({det_type})")
        
        detection_interval = PERF.get('detection_interval')
        motion_threshold = PERF.get('motion_threshold')
        vino_conf = PERF.get('vino_conf')
        
        self.load_roi_settings()
        
        while True:
            now = time.time()
            
            if now - self.last_detection < detection_interval:
                time.sleep(0.001)
                continue
            
            self.last_detection = now
            
            with buffer_lock:
                active_cams = list(raw_frames.items())
            
            if not active_cams:
                time.sleep(0.005)
                continue
            
            # ROI yenile
            if now - self.roi_last_check > 15:
                self.load_roi_settings()
                self.roi_last_check = now
            
            for cam_id, frame in active_cams:
                try:
                    self._process_camera(cam_id, frame, motion_threshold, vino_conf)
                except:
                    pass
            
            # Bellek temizliği
            if int(now) % 60 == 0:
                gc.collect()
    
    def _process_camera(self, cam_id, frame, motion_threshold, vino_conf):
        # Hareket algılama
        small = cv2.resize(frame, (128, 96), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        if cam_id not in self.prev_frames:
            self.prev_frames[cam_id] = gray
            return
        
        delta = cv2.absdiff(self.prev_frames[cam_id], gray)
        thresh = cv2.threshold(delta, 20, 255, cv2.THRESH_BINARY)[1]
        motion = np.count_nonzero(thresh)
        self.prev_frames[cam_id] = gray
        
        # Hareket yoksa kutuları temizle
        if motion < motion_threshold // 12:
            with buffer_lock:
                if cam_id in detection_overlays:
                    detection_overlays[cam_id]['boxes'] = []
            return
        
        # ROI
        roi = self.get_roi(cam_id)
        det_frame = frame
        roi_offset = (0, 0)
        
        if roi:
            fh, fw = frame.shape[:2]
            sx, sy = fw / 640.0, fh / 480.0
            rx1 = int(max(0, roi['x1'] * sx))
            ry1 = int(max(0, roi['y1'] * sy))
            rx2 = int(min(fw, roi['x2'] * sx))
            ry2 = int(min(fh, roi['y2'] * sy))
            
            if rx2 > rx1 + 40 and ry2 > ry1 + 20:
                det_frame = frame[ry1:ry2, rx1:rx2]
                roi_offset = (rx1, ry1)
        
        # PLAKA TESPİTİ
        boxes_found = []
        
        if OPENVINO_AVAILABLE:
            detections = detect_plates_openvino_fast(det_frame, conf_threshold=vino_conf)
            for det in detections:
                x1, y1, x2, y2, conf = det
                x1 += roi_offset[0]
                y1 += roi_offset[1]
                x2 += roi_offset[0]
                y2 += roi_offset[1]
                
                if (x2 - x1) < 30 or (y2 - y1) < 10:
                    continue
                
                boxes_found.append((x1, y1, x2, y2))
                
                # Crop ve OCR kuyruğuna ekle
                pad = 3
                cy1, cy2 = max(0, y1-pad), min(frame.shape[0], y2+pad)
                cx1, cx2 = max(0, x1-pad), min(frame.shape[1], x2+pad)
                crop = frame[cy1:cy2, cx1:cx2].copy()
                
                if crop.size > 0 and ocr_queue.qsize() < PERF.get('buffer_size'):
                    cam_obj = None
                    for e in engines:
                        if e.camera_id == cam_id:
                            cam_obj = e
                            break
                    if cam_obj:
                        try:
                            ocr_queue.put_nowait((cam_obj, crop, frame.copy()))
                        except queue.Full:
                            pass
        
        elif GLOBAL_YOLO is not None:
            results = GLOBAL_YOLO(det_frame, conf=vino_conf, classes=[0], imgsz=640, verbose=False)
            for r in results:
                for box in r.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = map(int, box[:4])
                    x1 += roi_offset[0]
                    y1 += roi_offset[1]
                    x2 += roi_offset[0]
                    y2 += roi_offset[1]
                    
                    if (x2 - x1) < 30 or (y2 - y1) < 10:
                        continue
                    
                    boxes_found.append((x1, y1, x2, y2))
                    
                    pad = 3
                    cy1, cy2 = max(0, y1-pad), min(frame.shape[0], y2+pad)
                    cx1, cx2 = max(0, x1-pad), min(frame.shape[1], x2+pad)
                    crop = frame[cy1:cy2, cx1:cx2].copy()
                    
                    if crop.size > 0 and ocr_queue.qsize() < PERF.get('buffer_size'):
                        cam_obj = None
                        for e in engines:
                            if e.camera_id == cam_id:
                                cam_obj = e
                                break
                        if cam_obj:
                            try:
                                ocr_queue.put_nowait((cam_obj, crop, frame.copy()))
                            except queue.Full:
                                pass
        
        # Kutuları güncelle - SADECE tespit varsa
        with buffer_lock:
            if cam_id in detection_overlays:
                detection_overlays[cam_id]['boxes'] = boxes_found

# ==========================================
# 🌐 FLASK API
# ==========================================
def generate_mjpeg(camera_id):
    while True:
        with buffer_lock:
            data = jpeg_buffers.get(camera_id)
        if data:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + data + b'\r\n')
        time.sleep(0.025)

@app.route('/video_feed/<camera_id>')
def video_feed(camera_id):
    return Response(generate_mjpeg(camera_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/images/<path:filename>')
def serve_image(filename):
    return send_from_directory(IMAGE_FOLDER, filename)

@app.route('/health')
def health_check():
    return jsonify({
        'status': 'ok', 'version': 'v81.1',
        'detector': 'openvino' if OPENVINO_AVAILABLE else 'yolo',
        'cameras': len([e for e in engines if e.is_connected])
    })

@app.route('/ocr-status')
def ocr_status():
    return jsonify({
        'current_engine': 'easyocr',
        'easyocr_status': OCR_STATUS['easyocr_status'],
        'openvino_status': OCR_STATUS['openvino_status'],
        'openvino_available': OPENVINO_AVAILABLE,
        'total_reads': OCR_STATUS['total_reads'],
        'avg_read_time_ms': OCR_STATUS['avg_read_time_ms'],
        'reads_per_minute': OCR_STATUS['reads_per_minute']
    })

@app.route('/stats')
def system_stats():
    return jsonify({
        'detector': 'openvino' if OPENVINO_AVAILABLE else 'yolo',
        'total_reads': OCR_STATUS['total_reads'],
        'cameras': {e.camera_id: {'connected': e.is_connected, 'fps': round(e.fps, 1)} for e in engines}
    })

# ==========================================
# 🔄 KONFİGÜRASYON DİNLEYİCİ
# ==========================================
def config_listener(streams):
    last_perf = 0
    while True:
        try:
            res = requests.get(f"{API_URL}/api/cameras", timeout=2)
            if res.status_code == 200:
                cams = res.json()
                slot_map = {1: None, 2: None, 3: None, 4: None}
                for cam in cams:
                    slot_map[cam['slot']] = cam
                for stream in streams:
                    stream.update_config(slot_map[stream.slot_id])
            
            if time.time() - last_perf > 15:
                PERF.reload()
                last_perf = time.time()
        except:
            pass
        time.sleep(3)

# ==========================================
# 🚀 BAŞLATICI
# ==========================================
engines = []

if __name__ == "__main__":
    print("\n>> 3. OCR Workers Başlatılıyor...")
    ocr_workers = PERF.get('ocr_workers')
    for i in range(ocr_workers):
        OCRWorker(i + 1).start()
    
    print("\n>> 4. Kamera Streamleri Başlatılıyor...")
    for i in range(4):
        cam = CameraStream(i + 1)
        cam.start()
        engines.append(cam)
    
    print("\n>> 5. Merkez Dedektör Başlatılıyor...")
    CentralDetector().start()
    
    print("\n>> 6. Konfigürasyon Dinleyici...")
    threading.Thread(target=config_listener, args=(engines,), daemon=True).start()
    
    det_type = "OpenVINO" if OPENVINO_AVAILABLE else "YOLO"
    
    print("\n" + "="*60)
    print("   ✅ EvoSmart LPR v81.1 - ULTRA HIZLI SÜRÜM HAZIR")
    print(f"   🎯 Tespit: {det_type}")
    print(f"   🔤 OCR: EasyOCR")
    print(f"   ⚡ Interval: {int(PERF.get('detection_interval')*1000)}ms")
    print(f"   📊 Mod: {PERF.current_mode.upper()}")
    print("="*60 + "\n")
    
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False, threaded=True)
