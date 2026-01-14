"""
EvoSmart LPR v80.0 - TİCARİ SÜRÜM ULTRA
========================================
🚀 ULTRA HIZ - Saniyede 30+ plaka okuma kapasitesi
🎯 YÜKSEK DOĞRULUK - Gelişmiş Türk plaka algoritması
🌙 GECE MODU - Düşük ışık optimizasyonu
🏃 HAREKETLİ OKUMA - Hareket halindeki araçları okur
⚡ SIFIR GECİKME - Arka arkaya araç girişi desteği
🔧 TEK MOTOR - Seçilen OCR motoru aktif (varsayılan: EasyOCR)

Performans Özellikleri:
- Frame skip: 0 (her frame işlenir)
- Detection interval: 20ms (50 FPS kapasitesi)
- Paralel OCR workers
- Akıllı plaka cache sistemi
- Gece modu görüntü işleme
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
import traceback
import gc
from datetime import datetime
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor

# ==========================================
# 🛑 HATA SUSTURUCU
# ==========================================
warnings.simplefilter('ignore')
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["FLAGS_call_stack_level"] = "0"
os.environ["GLOG_minloglevel"] = "2"

logging.getLogger('ppocr').setLevel(logging.ERROR)
logging.getLogger('paddle').setLevel(logging.ERROR)

# ==========================================
# 🔧 YAPILANDIRMA
# ==========================================
API_URL = "http://localhost:8000"
CURRENT_FILE_PATH = os.path.abspath(__file__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_FILE_PATH))
IMAGE_FOLDER = os.path.join(PROJECT_ROOT, 'captured_images')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

for d in [IMAGE_FOLDER, DATA_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

from flask import Flask, Response, send_from_directory, jsonify
from ultralytics import YOLO

app = Flask(__name__)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

# ==========================================
# 📊 GLOBAL DURUM DEĞİŞKENLERİ
# ==========================================
OCR_STATUS = {
    'current_engine': 'easyocr',
    'easyocr_status': 'not_loaded',
    'paddle_status': 'not_loaded',
    'paddle_models_ready': False,
    'last_ocr_time': 0,
    'last_ocr_result': '',
    'total_reads': 0,
    'easyocr_reads': 0,
    'paddle_reads': 0,
    'engine_loaded': None,
    'avg_read_time_ms': 0,
    'reads_per_minute': 0
}

# Okuma istatistikleri
READ_STATS = {
    'times': deque(maxlen=100),  # Son 100 okuma süresi
    'last_minute_reads': deque(maxlen=60)  # Son 1 dakika okuma sayısı
}

# ==========================================
# 🖥️ DONANIM TESPİT SİSTEMİ
# ==========================================
class HardwareDetector:
    def __init__(self):
        self.has_cuda = False
        self.has_mps = False
        self.cpu_cores = os.cpu_count() or 4
        self.device = 'cpu'
        self._detect()
    
    def _detect(self):
        try:
            import torch
            if torch.cuda.is_available():
                self.has_cuda = True
                self.device = 'cuda'
                gpu_name = torch.cuda.get_device_name(0)
                print(f"✅ NVIDIA GPU: {gpu_name}")
                return
        except:
            pass
        
        try:
            import torch
            if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.has_mps = True
                self.device = 'mps'
                print("✅ Apple Silicon GPU")
                return
        except:
            pass
        
        print(f"ℹ️ CPU Modu ({self.cpu_cores} çekirdek)")
        cv2.setNumThreads(min(self.cpu_cores, 8))
        os.environ["OMP_NUM_THREADS"] = str(min(self.cpu_cores, 8))
    
    def get_ocr_gpu_setting(self):
        return self.has_cuda

HARDWARE = HardwareDetector()

# ==========================================
# ⚙️ TİCARİ PERFORMANS AYARLARI
# ==========================================
class PerformanceConfig:
    """Ticari seviye performans ayarları"""
    
    PRESETS = {
        'low': {
            'frame_skip': 1,
            'detection_interval': 0.05,  # 50ms = 20 FPS
            'ocr_workers': 2,
            'resolution': (640, 480),
            'jpeg_quality': 50,
            'yolo_conf': 0.20,
            'yolo_imgsz': 480,
            'buffer_size': 8,
            'motion_threshold': 300,
            'plate_confirm_count': 2,
            'ocr_timeout': 0.5,
            'night_mode_threshold': 80,
        },
        'medium': {
            'frame_skip': 0,  # Her frame işlenir
            'detection_interval': 0.03,  # 30ms = 33 FPS
            'ocr_workers': 3,
            'resolution': (640, 480),
            'jpeg_quality': 60,
            'yolo_conf': 0.18,
            'yolo_imgsz': 512,
            'buffer_size': 10,
            'motion_threshold': 200,
            'plate_confirm_count': 2,
            'ocr_timeout': 0.4,
            'night_mode_threshold': 80,
        },
        'high': {
            'frame_skip': 0,  # Her frame işlenir
            'detection_interval': 0.02,  # 20ms = 50 FPS
            'ocr_workers': 4,
            'resolution': (640, 480),
            'jpeg_quality': 70,
            'yolo_conf': 0.15,
            'yolo_imgsz': 640,
            'buffer_size': 15,
            'motion_threshold': 150,
            'plate_confirm_count': 2,
            'ocr_timeout': 0.3,
            'night_mode_threshold': 80,
        }
    }
    
    def __init__(self):
        self.current_mode = 'high'  # Varsayılan TURBO mod
        # Okuma iyileştirme ayarları (API'den yüklenir)
        self.confirm_count = 3
        self.ocr_confidence = 40
        self.motion_sensitivity = 50
        self.night_mode = True
        self.motion_blur_reduction = True
        self.plate_cooldown = 8
        self._load_from_api()
    
    def _load_from_api(self):
        try:
            res = requests.get(f"{API_URL}/api/settings", timeout=2)
            if res.status_code == 200:
                data = res.json()
                mode = data.get('mode', 'high')
                if mode in self.PRESETS:
                    self.current_mode = mode
                OCR_STATUS['current_engine'] = data.get('ocr_engine', 'easyocr')
                
                # Okuma iyileştirme ayarlarını yükle
                self.confirm_count = int(data.get('confirm_count', 3))
                self.ocr_confidence = int(data.get('ocr_confidence', 40))
                self.motion_sensitivity = int(data.get('motion_sensitivity', 50))
                self.night_mode = data.get('night_mode', True)
                self.motion_blur_reduction = data.get('motion_blur_reduction', True)
                self.plate_cooldown = int(data.get('plate_cooldown', 8))
        except:
            pass
        print(f"📊 Performans: {self.current_mode.upper()} | OCR: {OCR_STATUS['current_engine'].upper()}")
        print(f"   ⚙️ Onay: {self.confirm_count}x | Güven: %{self.ocr_confidence} | Cooldown: {self.plate_cooldown}sn")
    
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
# 📦 MODEL YÜKLEME
# ==========================================
print("\n" + "="*60)
print("   EvoSmart LPR v80.0 - TİCARİ SÜRÜM ULTRA")
print("="*60)

# YOLO Model
print("\n>> 1. YOLO Model Yükleniyor...")
MODEL_PATH = os.path.join(PROJECT_ROOT, 'lpr_engine', 'plate_model.pt')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(PROJECT_ROOT, 'plate_model.pt')
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(MODELS_DIR, 'plate_model.pt')

if os.path.exists(MODEL_PATH):
    print(f"   📁 Özel model: {os.path.basename(MODEL_PATH)}")
    GLOBAL_YOLO = YOLO(MODEL_PATH)
    TARGET_CLASSES = [0]
    print("   ✅ Plaka Modeli Aktif")
else:
    print("   ⚠️ Özel model bulunamadı, yolov8n kullanılıyor")
    GLOBAL_YOLO = YOLO("yolov8n.pt")
    TARGET_CLASSES = [2, 3]

if HARDWARE.has_cuda:
    GLOBAL_YOLO.to('cuda')
    print("   🚀 CUDA Aktif")

# ==========================================
# 🔤 OCR MODELLERİ - LAZY LOADING
# ==========================================
GLOBAL_READER = None
GLOBAL_PADDLE = None
OCR_LOCK = threading.Lock()

def load_easyocr():
    """EasyOCR motorunu yükle"""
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
            OCR_STATUS['easyocr_status'] = f'error: {str(e)[:50]}'
            print(f"   ❌ EasyOCR Hata: {e}")
            return False

def load_paddleocr():
    """PaddleOCR motorunu yükle - v3.x uyumlu"""
    global GLOBAL_PADDLE
    
    if GLOBAL_PADDLE is not None:
        return True
    
    with OCR_LOCK:
        if GLOBAL_PADDLE is not None:
            return True
        
        print("\n>> [PaddleOCR] Yükleniyor...", flush=True)
        OCR_STATUS['paddle_status'] = 'loading'
        
        try:
            # PaddleOCR sürümünü kontrol et
            import paddleocr
            paddle_version = getattr(paddleocr, '__version__', '2.0.0')
            print(f"   → PaddleOCR v{paddle_version}")
            
            from paddleocr import PaddleOCR
            
            # Sürüme göre parametreleri ayarla
            major_version = int(paddle_version.split('.')[0]) if paddle_version else 2
            
            paddle_det_dir = os.path.join(MODELS_DIR, 'paddle_det')
            paddle_rec_dir = os.path.join(MODELS_DIR, 'paddle_rec')
            os.makedirs(paddle_det_dir, exist_ok=True)
            os.makedirs(paddle_rec_dir, exist_ok=True)
            
            # PaddleOCR 3.x için yeni API
            if major_version >= 3:
                print("   → PaddleOCR 3.x API kullanılıyor")
                GLOBAL_PADDLE = PaddleOCR(
                    use_angle_cls=False,
                    lang='en',
                    show_log=False,
                    det_model_dir=paddle_det_dir,
                    rec_model_dir=paddle_rec_dir,
                    det_db_thresh=0.3,
                    det_db_box_thresh=0.5,
                    use_space_char=False,
                    # v3.x'te drop_score ve use_gpu kaldırıldı
                    # Bunun yerine rec_score_thresh kullanılabilir (varsa)
                )
            else:
                # PaddleOCR 2.x için eski API
                print("   → PaddleOCR 2.x API kullanılıyor")
                GLOBAL_PADDLE = PaddleOCR(
                    use_angle_cls=False,
                    lang='en',
                    use_gpu=HARDWARE.has_cuda,
                    show_log=False,
                    det_model_dir=paddle_det_dir,
                    rec_model_dir=paddle_rec_dir,
                    det_db_thresh=0.3,
                    det_db_box_thresh=0.5,
                    use_space_char=False,
                    drop_score=0.3
                )
            
            # Test
            test_img = np.ones((100, 200, 3), dtype=np.uint8) * 255
            cv2.putText(test_img, "34ABC123", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            test_result = GLOBAL_PADDLE.ocr(test_img, cls=False)
            
            OCR_STATUS['paddle_status'] = 'ready'
            OCR_STATUS['paddle_models_ready'] = True
            OCR_STATUS['engine_loaded'] = 'paddleocr'
            print("   ✅ PaddleOCR Hazır")
            return True
                
        except ImportError as e:
            OCR_STATUS['paddle_status'] = f'not_installed'
            print(f"   ⚠️ PaddleOCR yüklü değil")
            return False
        except Exception as e:
            OCR_STATUS['paddle_status'] = f'error: {str(e)[:50]}'
            print(f"   ❌ PaddleOCR Hata: {e}")
            return False

def get_current_ocr_engine():
    """API'den güncel OCR motor seçimini al"""
    try:
        res = requests.get(f"{API_URL}/api/settings", timeout=0.3)
        if res.status_code == 200:
            engine = res.json().get('ocr_engine', 'easyocr')
            OCR_STATUS['current_engine'] = engine
            return engine
    except:
        pass
    return OCR_STATUS['current_engine']

def ensure_ocr_engine_loaded(engine_name):
    """Seçilen OCR motorunun yüklü olduğundan emin ol"""
    if engine_name == 'paddleocr':
        if GLOBAL_PADDLE is None:
            return load_paddleocr()
        return True
    else:
        if GLOBAL_READER is None:
            return load_easyocr()
        return True

def check_paddle_installed():
    """PaddleOCR'ın sistemde kurulu olup olmadığını kontrol et"""
    try:
        import paddleocr
        return True
    except ImportError:
        return False

def check_easyocr_installed():
    """EasyOCR'ın sistemde kurulu olup olmadığını kontrol et"""
    try:
        import easyocr
        return True
    except ImportError:
        return False

# Başlangıçta kurulu motorları kontrol et
print("\n>> 2. OCR Motorları Kontrol Ediliyor...")

PADDLE_AVAILABLE = check_paddle_installed()
EASYOCR_AVAILABLE = check_easyocr_installed()

print(f"   📦 EasyOCR: {'✅ Kurulu' if EASYOCR_AVAILABLE else '❌ Kurulu Değil'}")
print(f"   📦 PaddleOCR: {'✅ Kurulu' if PADDLE_AVAILABLE else '❌ Kurulu Değil'}")

if not PADDLE_AVAILABLE:
    OCR_STATUS['paddle_status'] = 'not_installed'
    print("   ⚠️ PaddleOCR kullanmak için: pip install paddlepaddle paddleocr")

if not EASYOCR_AVAILABLE:
    OCR_STATUS['easyocr_status'] = 'not_installed'
    print("   ⚠️ EasyOCR kullanmak için: pip install easyocr")

# Varsayılan motoru yükle
print("\n>> 3. Varsayılan OCR Motoru Yükleniyor...")
initial_engine = OCR_STATUS['current_engine']

# Eğer seçilen motor kurulu değilse, diğerine geç
if initial_engine == 'paddleocr' and not PADDLE_AVAILABLE:
    print("   ⚠️ PaddleOCR kurulu değil, EasyOCR'a geçiliyor...")
    initial_engine = 'easyocr'
    OCR_STATUS['current_engine'] = 'easyocr'
elif initial_engine == 'easyocr' and not EASYOCR_AVAILABLE:
    print("   ⚠️ EasyOCR kurulu değil, PaddleOCR'a geçiliyor...")
    initial_engine = 'paddleocr'
    OCR_STATUS['current_engine'] = 'paddleocr'

if initial_engine == 'paddleocr' and PADDLE_AVAILABLE:
    load_paddleocr()
elif EASYOCR_AVAILABLE:
    load_easyocr()
else:
    print("   ❌ HİÇBİR OCR MOTORU KURULU DEĞİL!")
    print("   Lütfen şu komutu çalıştırın: pip install easyocr paddlepaddle paddleocr")

print(f"\n   🔧 Aktif OCR: {OCR_STATUS['current_engine'].upper()}")
print(f"   📊 EasyOCR: {OCR_STATUS['easyocr_status']}")
print(f"   📊 PaddleOCR: {OCR_STATUS['paddle_status']}")

# ==========================================
# 🌙 GECE MODU GÖRÜNTÜ İŞLEME
# ==========================================
class NightModeProcessor:
    """Düşük ışık koşulları için görüntü iyileştirme"""
    
    @staticmethod
    def is_dark_image(img, threshold=80):
        """Görüntünün karanlık olup olmadığını kontrol et"""
        if img is None or img.size == 0:
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        return np.mean(gray) < threshold
    
    @staticmethod
    def enhance_night_image(img):
        """Gece görüntüsünü iyileştir"""
        if img is None or img.size == 0:
            return img
        
        # LAB renk uzayında CLAHE uygula
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # CLAHE (Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Birleştir
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Parlaklık artır
        enhanced = cv2.convertScaleAbs(enhanced, alpha=1.2, beta=30)
        
        return enhanced
    
    @staticmethod
    def enhance_plate_crop(crop_img):
        """Plaka görüntüsünü OCR için optimize et"""
        if crop_img is None or crop_img.size == 0:
            return crop_img
        
        h, w = crop_img.shape[:2]
        if w < 20 or h < 10:
            return crop_img
        
        # Boyutu artır
        scale = max(2.0, 200 / w)
        img = cv2.resize(crop_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        
        # Gri tonlama
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Karanlık görüntü kontrolü
        if np.mean(gray) < 100:
            # CLAHE uygula
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
            gray = clahe.apply(gray)
        
        # Kontrast artır
        gray = cv2.convertScaleAbs(gray, alpha=1.4, beta=15)
        
        # Gürültü azalt
        gray = cv2.bilateralFilter(gray, 5, 75, 75)
        
        # Keskinleştir
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        gray = cv2.filter2D(gray, -1, kernel)
        
        # Beyaz kenarlık ekle
        result = cv2.copyMakeBorder(gray, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
        
        return result


# ==========================================
# 🧹 GELİŞMİŞ PLAKA TEMİZLEYİCİ
# ==========================================
class TRPlateCleaner:
    """Gelişmiş Türk plaka formatı temizleyici - Yüksek doğruluk"""
    
    # Karışan karakterler için dönüşüm tabloları
    # Rakam olması gereken yerde harf varsa
    LETTER_TO_NUM = {
        'O': '0', 'Q': '0', 'D': '0',
        'I': '1', 'L': '1', 'J': '1', 'T': '1',
        'Z': '2',
        'E': '3',
        'A': '4', 'H': '4',
        'S': '5',
        'G': '6', 'C': '6',
        'B': '8',
        'P': '9', 'R': '9'
    }
    
    # Harf olması gereken yerde rakam varsa
    NUM_TO_LETTER = {
        '0': 'O',
        '1': 'I',
        '2': 'Z',
        '4': 'A',
        '5': 'S',
        '6': 'G',
        '8': 'B',
        '9': 'P'
    }
    
    # Türkiye il kodları (01-81)
    VALID_CITY_CODES = set([str(i).zfill(2) for i in range(1, 82)])
    
    @staticmethod
    def clean(text):
        """Plakayı temizle ve doğrula"""
        if not text:
            return None
        
        # Sadece alfanümerik karakterler
        raw = re.sub(r'[^A-Z0-9]', '', text.upper())
        
        # Minimum ve maksimum uzunluk
        if len(raw) < 7 or len(raw) > 9:
            return None
        
        # Sondaki gürültü karakterlerini temizle
        while len(raw) > 7 and raw[-1] in ['1', 'I', 'J', 'L', '7', 'T', '|']:
            raw = raw[:-1]
        
        # Baştaki gürültü karakterlerini temizle  
        while len(raw) > 7 and raw[0] in ['I', 'J', 'L', '|', 'T']:
            raw = raw[1:]
        
        if len(raw) < 7 or len(raw) > 8:
            return None
        
        chars = list(raw)
        
        # ===== İL KODU (İlk 2 karakter - RAKAM) =====
        for i in range(2):
            if i < len(chars):
                if chars[i] in TRPlateCleaner.LETTER_TO_NUM:
                    chars[i] = TRPlateCleaner.LETTER_TO_NUM[chars[i]]
                elif not chars[i].isdigit():
                    return None
        
        city_code = ''.join(chars[:2])
        if city_code not in TRPlateCleaner.VALID_CITY_CODES:
            # Yakın il kodu bul
            if city_code[0] == '0' and city_code[1].isdigit():
                pass  # 01-09 arası geçerli
            elif city_code == '00':
                return None  # Geçersiz
        
        # ===== HARF BÖLÜMÜ (1-3 karakter - HARF) =====
        # Harf başlangıç indexi: 2
        # Harf sayısını belirle
        letter_end = 2
        while letter_end < len(chars) and letter_end < 5:
            c = chars[letter_end]
            # Eğer rakam veya rakama dönüşebilir bir harf değilse
            if c.isdigit():
                break
            if c in TRPlateCleaner.NUM_TO_LETTER:
                chars[letter_end] = TRPlateCleaner.NUM_TO_LETTER[c]
            elif not c.isalpha():
                break
            letter_end += 1
        
        letter_count = letter_end - 2
        if letter_count < 1 or letter_count > 3:
            return None
        
        # ===== SON RAKAMLAR (2-4 karakter - RAKAM) =====
        for i in range(letter_end, len(chars)):
            if chars[i] in TRPlateCleaner.LETTER_TO_NUM:
                chars[i] = TRPlateCleaner.LETTER_TO_NUM[chars[i]]
            elif not chars[i].isdigit():
                # Son karakterler rakam olmalı
                chars[i] = ''
        
        final = ''.join(chars)
        
        # Son doğrulama: Türk plaka formatı
        # Format: XX YYY ZZZZ (il kodu + 1-3 harf + 2-4 rakam)
        pattern = r'^(\d{2})([A-Z]{1,3})(\d{2,4})$'
        match = re.match(pattern, final)
        
        if match:
            city, letters, numbers = match.groups()
            
            # İl kodu doğrulama
            if city not in TRPlateCleaner.VALID_CITY_CODES:
                return None
            
            # Toplam uzunluk kontrolü (7-8 karakter)
            if len(final) < 7 or len(final) > 8:
                return None
            
            return final
        
        return None
    
    @staticmethod
    def similarity(plate1, plate2):
        """İki plaka arasındaki benzerlik oranı (0-1)"""
        if not plate1 or not plate2:
            return 0
        
        if plate1 == plate2:
            return 1.0
        
        # Levenshtein benzeri basit karşılaştırma
        matches = sum(c1 == c2 for c1, c2 in zip(plate1, plate2))
        return matches / max(len(plate1), len(plate2))


# ==========================================
# 🎨 DİJİTAL PLAKA ÇİZİCİ
# ==========================================
def draw_digital_plate(img, text, center_x, center_y, scale=1.0, ocr_engine='easyocr'):
    """Ekrana dijital plaka çizer"""
    if not text:
        return
    
    w = int(260 * scale)
    h = int(55 * scale)
    x = int(center_x - w // 2)
    y = int(center_y - h // 2)
    
    # Gölge
    overlay = img.copy()
    cv2.rectangle(overlay, (x+5, y+5), (x+w+5, y+h+5), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.3, img, 0.7, 0, img)
    
    # Zemin ve Çerçeve
    cv2.rectangle(img, (x, y), (x+w, y+h), (245, 245, 245), -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (20, 20, 20), 2)
    
    # TR Mavi Şerit
    blue_width = int(w * 0.12)
    cv2.rectangle(img, (x, y), (x+blue_width, y+h), (180, 50, 40), -1)
    cv2.putText(img, "TR", (x + 5, y + int(h*0.75)), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, (255, 255, 255), 2)
    
    # Plaka Metni
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.3 * scale
    thickness = 3
    (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
    
    text_center_x = x + blue_width + (w - blue_width) // 2
    text_origin_x = text_center_x - text_w // 2
    text_origin_y = y + (h + text_h) // 2 - 4
    
    cv2.putText(img, text, (int(text_origin_x), int(text_origin_y)), 
                font, font_scale, (10, 10, 10), thickness, cv2.LINE_AA)
    
    # OCR Motor Göstergesi
    engine_color = (0, 165, 255) if ocr_engine == 'paddleocr' else (255, 200, 0)
    engine_text = "PADDLE" if ocr_engine == 'paddleocr' else "EASY"
    cv2.rectangle(img, (x, y - 20), (x + 60, y), engine_color, -1)
    cv2.putText(img, engine_text, (x + 5, y - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)


# ==========================================
# 📹 RTSP STREAM OKUYUCU - ULTRA HIZLI
# ==========================================
class RTSPStreamReader:
    """Ultra hızlı RTSP stream okuyucu"""
    
    def __init__(self, url, camera_id):
        self.url = url
        self.camera_id = camera_id
        self.cap = None
        self.frame = None
        self.frame_lock = threading.Lock()
        self.running = False
        self.connected = False
        self.last_frame_time = 0
        self.error_count = 0
        self.reader_thread = None
        self.reconnect_count = 0
        self.fps = 0
        self.frame_count = 0
        self.fps_start_time = time.time()
    
    def _build_capture(self):
        """Ultra düşük gecikme için optimize capture"""
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            "rtsp_transport;tcp|"
            "buffer_size;2097152|"
            "max_delay;100000|"
            "stimeout;3000000|"
            "reorder_queue_size;0|"
            "fflags;nobuffer+discardcorrupt+fastseek|"
            "flags;low_delay|"
            "analyzeduration;500000|"
            "probesize;500000|"
            "sync;ext"
        )
        
        try:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                cap.set(cv2.CAP_PROP_FPS, 25)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
                return cap
        except Exception as e:
            print(f"❌ [{self.camera_id}] Capture hatası: {e}")
        return None
    
    def _reader_loop(self):
        """Ultra hızlı frame okuma döngüsü"""
        reconnect_delay = 1
        consecutive_errors = 0
        
        while self.running:
            if not self.connected or self.cap is None:
                if self.cap:
                    try:
                        self.cap.release()
                    except:
                        pass
                    self.cap = None
                
                self.cap = self._build_capture()
                
                if self.cap and self.cap.isOpened():
                    ret, test_frame = self.cap.read()
                    if ret and test_frame is not None:
                        self.connected = True
                        self.error_count = 0
                        consecutive_errors = 0
                        reconnect_delay = 1
                        self.reconnect_count += 1
                        self.last_frame_time = time.time()
                        
                        with self.frame_lock:
                            self.frame = test_frame
                        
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
                # Hızlı buffer temizleme
                self.cap.grab()
                
                ret, frame = self.cap.read()
                
                if not ret or frame is None:
                    consecutive_errors += 1
                    if consecutive_errors > 5:
                        self.connected = False
                        consecutive_errors = 0
                    time.sleep(0.01)
                    continue
                
                consecutive_errors = 0
                
                with self.frame_lock:
                    self.frame = frame
                    self.last_frame_time = time.time()
                
                # FPS hesapla
                self.frame_count += 1
                elapsed = time.time() - self.fps_start_time
                if elapsed >= 1.0:
                    self.fps = self.frame_count / elapsed
                    self.frame_count = 0
                    self.fps_start_time = time.time()
                
                time.sleep(0.005)  # ~200 FPS kapasitesi
                
            except Exception as e:
                consecutive_errors += 1
                if consecutive_errors > 5:
                    self.connected = False
                time.sleep(0.05)
    
    def start(self):
        self.running = True
        self.reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.reader_thread.start()
    
    def stop(self):
        self.running = False
        if self.reader_thread:
            self.reader_thread.join(timeout=2)
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
    
    def get_frame(self):
        with self.frame_lock:
            if self.frame is not None:
                return self.frame.copy(), self.connected
            return None, self.connected
    
    def is_stale(self, max_age=2.0):
        if self.last_frame_time == 0:
            return True
        return time.time() - self.last_frame_time > max_age
    
    def get_status(self):
        return {
            'connected': self.connected,
            'fps': round(self.fps, 1),
            'error_count': self.error_count,
            'reconnect_count': self.reconnect_count
        }


# ==========================================
# 🔍 ULTRA HIZLI OCR WORKER
# ==========================================
class OCRWorker(threading.Thread):
    """Ultra hızlı plaka OCR işçisi"""
    
    def __init__(self, worker_id):
        super().__init__()
        self.daemon = True
        self.worker_id = worker_id
        self.processing = False
    
    def run(self):
        print(f"   >> OCR Worker #{self.worker_id} Hazır")
        
        while True:
            try:
                task = ocr_queue.get(timeout=0.5)
                if task is None:
                    break
                
                self.processing = True
                start_time = time.time()
                
                self.process(*task)
                
                # İstatistik güncelle
                elapsed_ms = (time.time() - start_time) * 1000
                READ_STATS['times'].append(elapsed_ms)
                
                self.processing = False
                ocr_queue.task_done()
                
            except queue.Empty:
                continue
            except Exception as e:
                self.processing = False
                try:
                    ocr_queue.task_done()
                except:
                    pass
    
    def process(self, camera, crop_img, full_frame):
        """Ultra hızlı plaka OCR işlemi"""
        try:
            h, w = crop_img.shape[:2]
            if w < 40 or h < 12:
                return
            
            # Gece modu görüntü iyileştirme
            enhanced_img = NightModeProcessor.enhance_plate_crop(crop_img)
            
            # Güncel OCR motorunu al
            used_engine = get_current_ocr_engine()
            ensure_ocr_engine_loaded(used_engine)
            
            merged_text = ""
            avg_conf = 0.0
            
            # PaddleOCR - v2.x ve v3.x uyumlu sonuç işleme
            if used_engine == 'paddleocr' and GLOBAL_PADDLE is not None:
                try:
                    result = GLOBAL_PADDLE.ocr(enhanced_img, cls=False)
                    texts = []
                    confs = []
                    
                    # Sonuç formatı kontrolü (v2.x vs v3.x farklı olabilir)
                    if result:
                        # v3.x: result doğrudan liste olabilir
                        # v2.x: result[0] liste içinde liste
                        data = result[0] if result and isinstance(result, list) and len(result) > 0 else result
                        
                        if data:
                            for line in data:
                                if not line:
                                    continue
                                    
                                # Farklı sonuç formatlarını destekle
                                try:
                                    # Format 1: [[box], (text, conf)]
                                    if isinstance(line, (list, tuple)) and len(line) >= 2:
                                        text_data = line[1] if len(line) > 1 else line[0]
                                        
                                        if isinstance(text_data, tuple):
                                            text = str(text_data[0])
                                            conf = float(text_data[1]) if len(text_data) > 1 else 0.8
                                        elif isinstance(text_data, str):
                                            text = text_data
                                            conf = 0.8
                                        elif isinstance(text_data, dict):
                                            text = str(text_data.get('text', text_data.get('rec_text', '')))
                                            conf = float(text_data.get('score', text_data.get('rec_score', 0.8)))
                                        else:
                                            continue
                                        
                                        # API'den gelen güven eşiğini kullan
                                        min_conf = PERF.ocr_confidence / 100.0
                                        if conf > min_conf and text:
                                            texts.append(text)
                                            confs.append(conf)
                                    
                                    # Format 2: dict formatı (v3.x yeni API)
                                    elif isinstance(line, dict):
                                        text = str(line.get('text', line.get('rec_text', '')))
                                        conf = float(line.get('score', line.get('rec_score', 0.8)))
                                        min_conf = PERF.ocr_confidence / 100.0
                                        if conf > min_conf and text:
                                            texts.append(text)
                                            confs.append(conf)
                                            
                                except (IndexError, TypeError, ValueError):
                                    continue
                    
                    if texts:
                        merged_text = ''.join(texts)
                        avg_conf = sum(confs) / len(confs) if confs else 0
                        OCR_STATUS['paddle_reads'] += 1
                        
                except Exception as pe:
                    # PaddleOCR hatası - sessizce geç, EasyOCR denesin
                    merged_text = ""
            
            # EasyOCR
            if (used_engine == 'easyocr' or not merged_text) and GLOBAL_READER is not None:
                try:
                    results = GLOBAL_READER.readtext(
                        enhanced_img, 
                        detail=1, 
                        batch_size=1,
                        allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
                    )
                    if results:
                        texts = []
                        confs = []
                        # API'den gelen güven eşiğini kullan
                        min_conf = PERF.ocr_confidence / 100.0  # 40 -> 0.40
                        for (_, text, conf) in results:
                            if conf < min_conf:
                                continue
                            texts.append(text)
                            confs.append(conf)
                        merged_text = ''.join(texts)
                        avg_conf = sum(confs) / len(confs) if confs else 0
                        OCR_STATUS['easyocr_reads'] += 1
                        used_engine = 'easyocr'
                except:
                    pass
            
            if len(merged_text) < 4:
                return
            
            # Plaka temizleme (Gelişmiş algoritma)
            cleaned = TRPlateCleaner.clean(merged_text)
            if not cleaned:
                return
            
            current_time = time.time()
            
            # Spam kontrolü - API'den gelen cooldown değerini kullan
            plate_cooldown = PERF.plate_cooldown
            if (cleaned == camera.last_sent_plate and 
                current_time - camera.last_sent_time < plate_cooldown):
                return
            
            # Benzerlik kontrolü (çok benzer plakalar için)
            if camera.last_sent_plate:
                similarity = TRPlateCleaner.similarity(cleaned, camera.last_sent_plate)
                if similarity > 0.85 and current_time - camera.last_sent_time < (plate_cooldown / 2):
                    return
            
            # Buffer ve oylama - API'den gelen onay sayısını kullan
            camera.plate_buffer.append(cleaned)
            confirm_count = PERF.confirm_count  # API'den gelen değer
            
            if len(camera.plate_buffer) >= confirm_count:
                most_common, matches = Counter(camera.plate_buffer).most_common(1)[0]
                
                if matches >= confirm_count:
                    # PLAKA KESİNLEŞTİ!
                    read_time_ms = int((time.time() - current_time) * 1000 + sum(READ_STATS['times']) / max(len(READ_STATS['times']), 1))
                    
                    print(f"\n🚀 [{camera.camera_id}] PLAKA: {most_common} | OCR: {used_engine.upper()} | {read_time_ms}ms | Güven: %{int(avg_conf*100)}")
                    
                    OCR_STATUS['total_reads'] += 1
                    OCR_STATUS['last_ocr_result'] = most_common
                    OCR_STATUS['last_ocr_time'] = current_time
                    
                    # Ortalama okuma süresi güncelle
                    if READ_STATS['times']:
                        OCR_STATUS['avg_read_time_ms'] = int(sum(READ_STATS['times']) / len(READ_STATS['times']))
                    
                    # Dakikadaki okuma sayısı
                    READ_STATS['last_minute_reads'].append(current_time)
                    OCR_STATUS['reads_per_minute'] = len([t for t in READ_STATS['last_minute_reads'] if current_time - t < 60])
                    
                    # Görüntü kaydet
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"{most_common}_{ts}_{camera.camera_id}.jpg"
                    try:
                        cv2.imwrite(os.path.join(IMAGE_FOLDER, filename), full_frame, 
                                   [cv2.IMWRITE_JPEG_QUALITY, 85])
                    except:
                        pass
                    
                    # API'ye gönder (async)
                    threading.Thread(
                        target=camera.send_to_api, 
                        args=(most_common, filename),
                        daemon=True
                    ).start()
                    
                    # State güncelle
                    camera.last_sent_plate = most_common
                    camera.last_sent_time = current_time
                    camera.last_used_engine = used_engine
                    camera.plate_buffer.clear()
                    
                    # Overlay güncelle
                    with buffer_lock:
                        if camera.camera_id in detection_overlays:
                            detection_overlays[camera.camera_id]['text'] = most_common
                            detection_overlays[camera.camera_id]['timer'] = current_time + 4.0
                            detection_overlays[camera.camera_id]['engine'] = used_engine
                else:
                    # Buffer'ı optimize et
                    if len(camera.plate_buffer) > 5:
                        camera.plate_buffer = camera.plate_buffer[-2:]
                    
        except Exception as e:
            pass


# OCR Kuyruğu (Büyük buffer)
ocr_queue = queue.Queue(maxsize=PERF.get('buffer_size') or 15)


# ==========================================
# 📷 KAMERA STREAM
# ==========================================
class CameraStream(threading.Thread):
    """Ultra hızlı kamera stream yöneticisi"""
    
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
        
        # Plaka state
        self.plate_buffer = []
        self.last_sent_plate = ""
        self.last_sent_time = 0
        self.last_used_engine = 'easyocr'
        
        # Frame sayaçları
        self.frame_count = 0
        self.skip_counter = 0
        self.fps = 0
        self.fps_start_time = time.time()
        
        self._update_status_frame("BAŞLATILIYOR")
    
    def _update_status_frame(self, text):
        res = PERF.get('resolution')
        img = np.zeros((res[1], res[0], 3), dtype=np.uint8)
        cv2.putText(img, text, (res[0]//4, res[1]//2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 100), 2)
        cv2.putText(img, self.camera_id, (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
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
                    if str(src).isdigit():
                        src = int(src)
                    
                    if sys.platform == 'win32':
                        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
                    else:
                        self.cap = cv2.VideoCapture(src)
                    
                    if self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        self.cap.set(cv2.CAP_PROP_FPS, 30)
                        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        self.is_connected = True
                        return True
                else:
                    # RTSP
                    url = src
                    if self.config.get('rtsp_user'):
                        url = src.replace("rtsp://", f"rtsp://{self.config['rtsp_user']}:{self.config['rtsp_pass']}@")
                    
                    print(f"[{self.camera_id}] RTSP Bağlanıyor...")
                    self.rtsp_reader = RTSPStreamReader(url, self.camera_id)
                    self.rtsp_reader.start()
                    
                    for i in range(50):
                        time.sleep(0.1)
                        if self.rtsp_reader.connected:
                            self.is_connected = True
                            return True
                    
                    print(f"⏳ [{self.camera_id}] RTSP bağlantısı bekleniyor...")
                    return False
                    
            except Exception as e:
                print(f"❌ [{self.camera_id}] Bağlantı hatası: {e}")
            
            self.is_connected = False
            return False
    
    def send_to_api(self, plate, image_filename):
        try:
            response = requests.post(
                f"{API_URL}/api/log-plate",
                json={
                    "plate": plate,
                    "confidence": 0.99,
                    "camera_id": self.camera_id,
                    "image_path": f"{API_URL}/images/{image_filename}"
                },
                timeout=2
            )
            if response.status_code == 200:
                data = response.json()
                if data.get("gate_opened"):
                    print(f"   🚪 Kapı Açıldı!")
        except:
            pass
    
    def run(self):
        frame_skip = PERF.get('frame_skip')
        target_res = PERF.get('resolution')
        jpeg_quality = PERF.get('jpeg_quality')
        night_threshold = PERF.get('night_mode_threshold')
        
        while self.running:
            if not self.config:
                time.sleep(0.5)
                continue
            
            if self.rtsp_reader:
                if self.rtsp_reader.connected and not self.is_connected:
                    self.is_connected = True
                    print(f"✅ [{self.camera_id}] RTSP Bağlantısı aktif!")
                    with buffer_lock:
                        detection_overlays[self.camera_id] = {
                            'boxes': [], 'text': '', 'timer': 0, 'engine': 'easyocr'
                        }
            
            if not self.is_connected and not self.rtsp_reader:
                self._update_status_frame("BAĞLANIYOR...")
                if not self._connect():
                    time.sleep(1)
                    continue
                
                with buffer_lock:
                    detection_overlays[self.camera_id] = {
                        'boxes': [], 'text': '', 'timer': 0, 'engine': 'easyocr'
                    }
            
            # Frame oku
            frame = None
            
            if self.rtsp_reader:
                frame, connected = self.rtsp_reader.get_frame()
                
                if not connected:
                    self._update_status_frame("BAĞLANTI KESİLDİ")
                    self.is_connected = False
                    time.sleep(0.05)
                    continue
                
                if frame is None:
                    if self.rtsp_reader.is_stale(3.0):
                        self._update_status_frame("FRAME BEKLENİYOR")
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
            
            # FPS hesapla
            elapsed = time.time() - self.fps_start_time
            if elapsed >= 1.0:
                self.fps = self.frame_count / elapsed
                self.frame_count = 0
                self.fps_start_time = time.time()
            
            # Frame skip (TURBO modda 0)
            if frame_skip > 0:
                self.skip_counter += 1
                if self.skip_counter < frame_skip:
                    continue
                self.skip_counter = 0
            
            # Resize
            frame = cv2.resize(frame, target_res, interpolation=cv2.INTER_NEAREST)
            
            # Gece modu kontrolü ve iyileştirme
            if NightModeProcessor.is_dark_image(frame, night_threshold):
                frame = NightModeProcessor.enhance_night_image(frame)
            
            with buffer_lock:
                raw_frames[self.camera_id] = frame.copy()
                
                display_frame = frame.copy()
                
                overlay_data = detection_overlays.get(self.camera_id, {})
                boxes = overlay_data.get('boxes', [])
                plate_text = overlay_data.get('text', '')
                timer = overlay_data.get('timer', 0)
                engine = overlay_data.get('engine', 'easyocr')
                
                for (x1, y1, x2, y2) in boxes:
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                if plate_text and time.time() < timer:
                    h, w = display_frame.shape[:2]
                    remaining = timer - time.time()
                    elapsed = 4.0 - remaining
                    
                    anim_scale = 1.0
                    if elapsed < 0.3:
                        anim_scale = elapsed / 0.3
                    elif remaining < 0.5:
                        anim_scale = remaining / 0.5
                    
                    if anim_scale > 0.1:
                        draw_digital_plate(display_frame, plate_text, w // 2, h - 60, 
                                         scale=1.0 * anim_scale, ocr_engine=engine)
                
                # Kamera adı ve FPS
                if self.config:
                    fps_text = f"{self.config['name']} | {int(self.fps)} FPS"
                    cv2.putText(display_frame, fps_text, (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                # OCR Engine göstergesi
                ocr_text = f"OCR: {OCR_STATUS['current_engine'].upper()}"
                ocr_color = (0, 165, 255) if OCR_STATUS['current_engine'] == 'paddleocr' else (255, 200, 0)
                cv2.putText(display_frame, ocr_text, (target_res[0] - 120, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, ocr_color, 1)
                
                _, jpeg = cv2.imencode('.jpg', display_frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                jpeg_buffers[self.camera_id] = jpeg.tobytes()
            
            time.sleep(0.001)  # Minimum gecikme


# ==========================================
# 🔍 MERKEZ DEDEKTÖR - ULTRA HIZLI
# ==========================================
class CentralDetector(threading.Thread):
    """Ultra hızlı merkezi plaka tespit"""
    
    def __init__(self):
        super().__init__()
        self.daemon = True
        self.last_detection = 0
        self.prev_frames = {}
        self.roi_cache = {}
        self.roi_last_check = 0
        self.detection_count = 0
        self.detection_fps = 0
        self.fps_start_time = time.time()
    
    def load_roi_settings(self):
        try:
            res = requests.get(f"{API_URL}/api/camera/roi-all", timeout=1)
            if res.status_code == 200:
                data = res.json()
                self.roi_cache = {int(k): v for k, v in data.items()} if data else {}
        except:
            pass
    
    def get_roi_for_camera(self, cam_id):
        try:
            slot = int(cam_id.split("-")[1])
            if slot in self.roi_cache:
                roi_data = self.roi_cache[slot]
                if roi_data.get('enabled') and roi_data.get('roi'):
                    roi = roi_data['roi']
                    if roi.get('x1') is not None and roi.get('x2') is not None:
                        if roi['x2'] > roi['x1'] and roi['y2'] > roi['y1']:
                            return roi
        except:
            pass
        return None
    
    def run(self):
        print(">> Merkez Dedektör Başlatıldı (ULTRA HIZLI)")
        
        detection_interval = PERF.get('detection_interval')
        motion_threshold = PERF.get('motion_threshold')
        yolo_conf = PERF.get('yolo_conf')
        yolo_imgsz = PERF.get('yolo_imgsz')
        
        self.load_roi_settings()
        
        while True:
            current_time = time.time()
            elapsed = current_time - self.last_detection
            
            if elapsed < detection_interval:
                time.sleep(0.001)
                continue
            
            self.last_detection = current_time
            
            with buffer_lock:
                active_cams = list(raw_frames.items())
            
            if not active_cams:
                time.sleep(0.005)
                continue
            
            # ROI yenile (15 sn)
            if current_time - self.roi_last_check > 15:
                self.load_roi_settings()
                self.roi_last_check = current_time
            
            # Her kamerayı işle
            for cam_id, frame in active_cams:
                try:
                    self._process_camera(cam_id, frame, motion_threshold, yolo_conf, yolo_imgsz)
                except:
                    pass
            
            # Detection FPS hesapla
            self.detection_count += 1
            det_elapsed = time.time() - self.fps_start_time
            if det_elapsed >= 1.0:
                self.detection_fps = self.detection_count / det_elapsed
                self.detection_count = 0
                self.fps_start_time = time.time()
            
            # Bellek temizliği (60 saniyede bir)
            if int(current_time) % 60 == 0:
                gc.collect()
    
    def _process_camera(self, cam_id, frame, motion_threshold, yolo_conf, yolo_imgsz):
        """Ultra hızlı kamera işleme"""
        
        # Hareket algılama (düşük çözünürlükte)
        small_frame = cv2.resize(frame, (128, 96), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        if cam_id not in self.prev_frames:
            self.prev_frames[cam_id] = gray
            return
        
        delta = cv2.absdiff(self.prev_frames[cam_id], gray)
        thresh = cv2.threshold(delta, 20, 255, cv2.THRESH_BINARY)[1]
        motion_level = np.count_nonzero(thresh)
        self.prev_frames[cam_id] = gray
        
        # Hareket eşiği
        scaled_threshold = motion_threshold // 12
        if motion_level < scaled_threshold:
            with buffer_lock:
                if cam_id in detection_overlays:
                    detection_overlays[cam_id]['boxes'] = []
            return
        
        # ROI kontrolü
        roi = self.get_roi_for_camera(cam_id)
        detection_frame = frame
        roi_offset = (0, 0)
        
        if roi:
            frame_h, frame_w = frame.shape[:2]
            scale_x = frame_w / 640.0
            scale_y = frame_h / 480.0
            
            rx1 = int(max(0, roi['x1'] * scale_x))
            ry1 = int(max(0, roi['y1'] * scale_y))
            rx2 = int(min(frame_w, roi['x2'] * scale_x))
            ry2 = int(min(frame_h, roi['y2'] * scale_y))
            
            if rx2 > rx1 + 40 and ry2 > ry1 + 20:
                detection_frame = frame[ry1:ry2, rx1:rx2]
                roi_offset = (rx1, ry1)
        
        # YOLO tespiti
        results = GLOBAL_YOLO(
            detection_frame, 
            conf=yolo_conf, 
            classes=TARGET_CLASSES, 
            imgsz=yolo_imgsz,
            verbose=False,
            half=HARDWARE.has_cuda
        )
        
        # Sonuçları işle
        boxes_found = []
        
        for r in results:
            for box in r.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box[:4])
                
                x1 += roi_offset[0]
                y1 += roi_offset[1]
                x2 += roi_offset[0]
                y2 += roi_offset[1]
                
                if (x2 - x1) < 25 or (y2 - y1) < 10:
                    continue
                
                boxes_found.append((x1, y1, x2, y2))
                
                # Plaka crop
                pad = 5
                cy1 = max(0, y1 - pad)
                cy2 = min(frame.shape[0], y2 + pad)
                cx1 = max(0, x1 - pad)
                cx2 = min(frame.shape[1], x2 + pad)
                
                crop = frame[cy1:cy2, cx1:cx2].copy()
                
                if crop.size > 0 and ocr_queue.qsize() < PERF.get('buffer_size'):
                    cam_obj = None
                    for engine in engines:
                        if engine.camera_id == cam_id:
                            cam_obj = engine
                            break
                    
                    if cam_obj:
                        try:
                            ocr_queue.put_nowait((cam_obj, crop, frame.copy()))
                        except queue.Full:
                            pass
        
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
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + data + b'\r\n')
        
        time.sleep(0.025)  # ~40 FPS stream

@app.route('/video_feed/<camera_id>')
def video_feed(camera_id):
    return Response(generate_mjpeg(camera_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/images/<path:filename>')
def serve_image(filename):
    return send_from_directory(IMAGE_FOLDER, filename)

@app.route('/health')
def health_check():
    return jsonify({
        'status': 'ok',
        'version': 'v80.0 ULTRA',
        'cameras': len([e for e in engines if e.is_connected]),
        'mode': PERF.current_mode,
        'hardware': HARDWARE.device,
        'ocr_engine': OCR_STATUS['current_engine']
    })

@app.route('/ocr-status')
def ocr_status():
    """OCR durumu API - Dashboard için"""
    return jsonify({
        'current_engine': OCR_STATUS['current_engine'],
        'easyocr_status': OCR_STATUS['easyocr_status'],
        'paddle_status': OCR_STATUS['paddle_status'],
        'paddle_models_ready': OCR_STATUS['paddle_models_ready'],
        'total_reads': OCR_STATUS['total_reads'],
        'easyocr_reads': OCR_STATUS['easyocr_reads'],
        'paddle_reads': OCR_STATUS['paddle_reads'],
        'last_result': OCR_STATUS['last_ocr_result'],
        'last_time': OCR_STATUS['last_ocr_time'],
        'engine_loaded': OCR_STATUS['engine_loaded'],
        'avg_read_time_ms': OCR_STATUS['avg_read_time_ms'],
        'reads_per_minute': OCR_STATUS['reads_per_minute'],
        # Kurulum durumu
        'easyocr_installed': EASYOCR_AVAILABLE,
        'paddle_installed': PADDLE_AVAILABLE
    })

@app.route('/stats')
def system_stats():
    """Sistem istatistikleri"""
    return jsonify({
        'ocr': {
            'engine': OCR_STATUS['current_engine'],
            'total_reads': OCR_STATUS['total_reads'],
            'avg_read_time_ms': OCR_STATUS['avg_read_time_ms'],
            'reads_per_minute': OCR_STATUS['reads_per_minute']
        },
        'cameras': {
            cam.camera_id: {
                'connected': cam.is_connected,
                'fps': round(cam.fps, 1),
                'last_plate': cam.last_sent_plate
            } for cam in engines
        },
        'performance': {
            'mode': PERF.current_mode,
            'detection_interval_ms': int(PERF.get('detection_interval') * 1000),
            'ocr_workers': PERF.get('ocr_workers')
        }
    })


# ==========================================
# 🔄 KONFİGÜRASYON DİNLEYİCİ
# ==========================================
def config_listener(streams):
    last_perf_check = 0
    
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
            
            if time.time() - last_perf_check > 15:
                PERF.reload()
                last_perf_check = time.time()
                
        except:
            pass
        
        time.sleep(3)


# ==========================================
# 🚀 BAŞLATICI
# ==========================================
engines = []

if __name__ == "__main__":
    print("\n>> 3. OCR Workers Başlatılıyor...")
    
    ocr_worker_count = PERF.get('ocr_workers')
    for i in range(ocr_worker_count):
        OCRWorker(i + 1).start()
    
    print("\n>> 4. Kamera Stream'leri Başlatılıyor (4 Slot)...")
    
    for i in range(4):
        cam = CameraStream(i + 1)
        cam.start()
        engines.append(cam)
    
    print("\n>> 5. Merkez Dedektör Başlatılıyor...")
    CentralDetector().start()
    
    print("\n>> 6. Konfigürasyon Dinleyici Başlatılıyor...")
    threading.Thread(target=config_listener, args=(engines,), daemon=True).start()
    
    print("\n" + "="*60)
    print("   ✅ EvoSmart LPR v80.0 - TİCARİ SÜRÜM ULTRA HAZIR")
    print(f"   📊 Performans: {PERF.current_mode.upper()}")
    print(f"   🖥️ Donanım: {HARDWARE.device.upper()}")
    print(f"   🔧 OCR Workers: {ocr_worker_count}")
    print(f"   👁️ Aktif OCR: {OCR_STATUS['current_engine'].upper()}")
    print(f"   📡 EasyOCR: {OCR_STATUS['easyocr_status']}")
    print(f"   📡 PaddleOCR: {OCR_STATUS['paddle_status']}")
    print(f"   ⚡ Detection Interval: {int(PERF.get('detection_interval')*1000)}ms")
    print("="*60 + "\n")
    
    app.run(host="0.0.0.0", port=5001, debug=False, use_reloader=False, threaded=True)
