@echo off
title SkyForge-87 Drone Computer Vision Pipeline
echo ==============================================================================
echo    Team SkyForge-87 | AI-Assisted ESP32 Tiny Drone CV Pipeline
echo ==============================================================================
echo.

python main.py %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [Notice] Default python command failed, trying direct Python path...
    "%LOCALAPPDATA%\Python\bin\python.exe" main.py %*
)

echo.
pause

