@echo off
title AI Proctored Mock Test Launcher
color 0B
echo.
echo  ╔══════════════════════════════════════════════════╗
echo  ║      AI PROCTORED MOCK TEST — CSE ^& AIDS         ║
echo  ║              CFAI Project  2025                  ║
echo  ╚══════════════════════════════════════════════════╝
echo.

if not exist "venv\Scripts\python.exe" (
    color 0C
    echo  [ERROR] Virtual environment not found!
    echo  Please run SETUP.bat first.
    pause & exit
)

if not exist "mock_test.html" (
    color 0C
    echo  [ERROR] mock_test.html not found!
    pause & exit
)

echo  Enter your details:
echo.
set /p STUDENT_NAME="  Student Name   : "
if "%STUDENT_NAME%"=="" set STUDENT_NAME=Student

set /p EXAM_NAME="  Exam / Subject : "
if "%EXAM_NAME%"=="" set EXAM_NAME=CSE and AIDS Mock Test

echo.
echo  ──────────────────────────────────────────────────
echo   Starting for: %STUDENT_NAME%
echo   Exam: %EXAM_NAME%
echo  ──────────────────────────────────────────────────
echo.
echo  [1/2] Opening Mock Test in browser...
start "" "%cd%\mock_test.html"
timeout /t 2 /nobreak >nul

echo  [2/2] Starting AI Proctoring webcam monitor...
echo.
echo  ┌─────────────────────────────────────────────┐
echo  │  PROCTORING IS ACTIVE                       │
echo  │  Your webcam is being monitored.            │
echo  │  Phone usage will be flagged!               │
echo  │                                             │
echo  │  Hotkeys in proctoring window:              │
echo  │    F = Fullscreen  │  S = Screenshot        │
echo  │    Q / ESC = Quit and save report           │
echo  └─────────────────────────────────────────────┘
echo.

venv\Scripts\python.exe proctoring.py --student "%STUDENT_NAME%" --exam "%EXAM_NAME%"

echo.
echo  ╔══════════════════════════════════════════════════╗
echo  ║  Exam session ended!                             ║
echo  ║  Proctoring report → Proctoring_Report.csv       ║
echo  ║  Screenshots       → violations\ folder          ║
echo  ╚══════════════════════════════════════════════════╝
echo.
pause
