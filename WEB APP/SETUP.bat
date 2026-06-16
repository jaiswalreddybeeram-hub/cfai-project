@echo off
title AI Exam Proctoring - Setup
color 0A
echo.
echo  ============================================
echo   AI Exam Proctoring System - SETUP
echo  ============================================
echo.
echo  Checking Python 3.12...
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    color 0C
    echo.
    echo  ERROR: Python 3.12 is not installed!
    echo.
    echo  Please install it from:
    echo  https://www.python.org/downloads/release/python-3129/
    echo.
    echo  Make sure to check "Add Python to PATH" during install.
    echo.
    pause
    exit
)

echo  Python 3.12 found!
echo.
echo  Creating virtual environment...
py -3.12 -m venv venv
echo  Done!
echo.
echo  Installing required libraries (this may take a few minutes)...
echo.
venv\Scripts\pip.exe install opencv-python mediapipe==0.10.14 ultralytics pandas numpy
echo.
echo  ============================================
echo   Setup Complete! 
echo   Now double-click RUN.bat to start the app.
echo  ============================================
echo.
pause
