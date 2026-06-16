@echo off
title Butterfly Classifier

echo ============================================
echo   Butterfly Species Classifier - Starting
echo ============================================
echo.

REM Check if virtual environment exists
IF NOT EXIST "venv\Scripts\activate.bat" (
    echo [SETUP] Creating virtual environment...
    python -m venv venv
    echo [SETUP] Done.
    echo.
)

REM Activate virtual environment
call venv\Scripts\activate.bat

REM Install dependencies if needed
echo [SETUP] Checking dependencies...
pip install -r requirements.txt --quiet
echo [SETUP] Dependencies ready.
echo.

REM Check model file exists
IF NOT EXIST "butterfly_cnn.keras" (
    echo [ERROR] butterfly_cnn.keras not found!
    echo         Please run model.ipynb first to train and save the model.
    pause
    exit /b 1
)

echo [INFO] Model found: butterfly_cnn.keras
echo [INFO] Starting Flask server at http://localhost:5000
echo.
echo  Open your browser and go to:
echo     http://localhost:5000
echo.
echo  Press Ctrl+C to stop the server.
echo ============================================
echo.

python app.py

pause
