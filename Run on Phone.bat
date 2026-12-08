@echo off
rem Run a game or 3D app on your iPhone's GPU.
rem Drag the game's .exe onto this file, or double-click it and pick the .exe.
rem Steam: set the game's Launch Options to   "C:\path\to\Run on Phone.bat" %command%
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\run-on-phone.ps1" %*
