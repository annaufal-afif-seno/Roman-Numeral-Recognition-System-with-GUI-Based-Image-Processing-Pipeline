@echo off
setlocal EnableDelayedExpansion

:: =============================================================================
:: build_windows.bat  -  Vision Prep v1.0  (Fase 7 Build Script)
:: =============================================================================
:: Jalankan dari root folder proyek:
::     cd "Vision Prep"
::     fase7_packaging\build_windows.bat
::
:: Hasil: dist\VisionPrep.exe  (single-file, siap distribusi)
:: =============================================================================

set APP_NAME=VisionPrep
set APP_VERSION=1.0.0
set PYTHON=python
set PIP=pip

echo.
echo ============================================================
echo   %APP_NAME%  v%APP_VERSION%  --  Fase 7 Build Script
echo ============================================================
echo.

:: Cek Python tersedia
%PYTHON% --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python tidak ditemukan. Install Python 3.10+ dari python.org
    pause & exit /b 1
)
echo [OK] Python ditemukan:
%PYTHON% --version

:: Install dependencies
echo.
echo [STEP 1/5] Menginstall dependencies...
%PIP% install numpy>=1.24.0 matplotlib>=3.7.0 pyinstaller>=5.13.0 --quiet
if errorlevel 1 (
    echo [ERROR] Gagal install dependencies.
    pause & exit /b 1
)
echo [OK] Dependencies terinstall.

:: Jalankan unit test sebelum build
echo.
echo [STEP 2/5] Menjalankan unit test...
%PYTHON% -m pytest tests\ -q --tb=short 2>nul
if errorlevel 1 (
    echo [WARN] Beberapa test gagal. Build tetap dilanjutkan.
) else (
    echo [OK] Semua test lulus.
)

:: Bersihkan artefak build lama
echo.
echo [STEP 3/5] Membersihkan build lama...
if exist dist\%APP_NAME% rmdir /s /q dist\%APP_NAME%
if exist dist\%APP_NAME%.exe del /q dist\%APP_NAME%.exe
if exist build rmdir /s /q build
echo [OK] Build lama dibersihkan.

:: Jalankan PyInstaller
echo.
echo [STEP 4/5] Menjalankan PyInstaller...
%PYTHON% -m PyInstaller VisionPrep.spec --clean --noconfirm
if errorlevel 1 (
    echo [ERROR] PyInstaller gagal. Periksa output di atas.
    pause & exit /b 1
)

:: Verifikasi output
echo.
echo [STEP 5/5] Memverifikasi output...
if exist dist\%APP_NAME%.exe (
    echo [OK] Build berhasil!
    for %%F in (dist\%APP_NAME%.exe) do echo      Size: %%~zF bytes
    echo.
    echo ============================================================
    echo   BUILD SELESAI: dist\%APP_NAME%.exe siap distribusi
    echo ============================================================
) else if exist dist\%APP_NAME%\%APP_NAME%.exe (
    echo [OK] Build berhasil! (folder mode)
    echo ============================================================
    echo   BUILD SELESAI: dist\%APP_NAME%\ siap distribusi
    echo ============================================================
) else (
    echo [ERROR] File output tidak ditemukan di dist\
    pause & exit /b 1
)

echo.
pause
