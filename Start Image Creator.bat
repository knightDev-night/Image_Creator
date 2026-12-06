@echo off
rem Double-click to start Image Creator. Keep the window open while you use the app; close it to stop.
title Image Creator
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start.ps1" %*
if errorlevel 1 (
  echo.
  pause
)
