@echo off
setlocal EnableDelayedExpansion
title EVO TEKNOLOJI - LPR SISTEM BASLATICI (DEBUG MODU)
color 0B
cls

echo ======================================================
echo   EVO SMART TEKNOLOJI - SISTEM KURULUM VE BASLATMA
echo ======================================================
echo.

:: ADIM 1: Python Kontrolü
echo [1/4] Python surumu kontrol ediliyor...
python --version >nul 2>&1
if errorlevel 1 (
    color 0C
    echo [HATA] Python yuklu degil veya PATH'e eklenmemis!
    echo https://www.python.org adresinden Python 3.10+ kurun.
    pause
    exit /b
)
echo Python bulundu.
echo.

:: ADIM 2: requirements.txt Kontrolü
echo [2/4] Gerekli kutuphaneler yukleniyor (requirements.txt)...
echo ------------------------------------------------------
if not exist requirements.txt (
    color 0C
    echo [HATA] requirements.txt bulunamadi!
    echo Bat dosyasi ile ayni klasorde olmali.
    pause
    exit /b
)

:: pip VAR MI?
python -m pip --version >nul 2>&1
if errorlevel 1 (
    echo [BILGI] pip bulunamadi, otomatik yukleniyor...
    python -m ensurepip --upgrade
    if errorlevel 1 (
        color 0C
        echo [KRITIK] pip kurulumu basarisiz!
        pause
        exit /b
    )
)

:: KUTUPHANELERI YUKLE
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if errorlevel 1 (
    color 0C
    echo.
    echo ======================================================
    echo [KRITIK HATA] Kutuphaneler yuklenemedi!
    echo ======================================================
    echo GERCEKCI Sebepler:
    echo - Internet yok
    echo - Python surumu uyumsuz
    echo - requirements.txt icinde gecersiz paket var
    pause
    exit /b
)

echo.
echo [BASARILI] Tum kutuphaneler hazir.
echo ------------------------------------------------------
echo.

:: ADIM 3: Klasor Kontrolu
echo [3/4] Klasorler kontrol ediliyor...
if not exist captured_images (
    mkdir captured_images
    echo [BILGI] captured_images olusturuldu.
) else (
    echo [BILGI] captured_images zaten mevcut.
)
echo.

:: ADIM 4: Sistem Baslatma
echo [4/4] Sistem baslatiliyor...
echo.

if exist backend\main.py (
    echo - Backend baslatiliyor...
    start "LPR BACKEND (API)" cmd /k python backend\main.py
) else (
    color 0E
    echo [UYARI] backend\main.py bulunamadi!
)

timeout /t 3 >nul

if exist lpr_engine\detector.py (
    echo - Yapay Zeka Motoru baslatiliyor...
    start "LPR ENGINE (AI)" cmd /k python lpr_engine\detector.py
) else (
    color 0E
    echo [UYARI] lpr_engine\detector.py bulunamadi!
)

timeout /t 5 >nul

echo - Tarayici aciliyor...
start http://localhost:8000

echo.
echo ======================================================
echo [BILGI] Sistem calisiyor. Bu pencereyi kapatmayin.
echo ======================================================
pause
