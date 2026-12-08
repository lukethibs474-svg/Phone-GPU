@echo off
rem Undo what "Run on Phone" changed in a DirectX game's folder: removes DXVK and puts the
rem original DLLs back. Drag the game's .exe onto this file, or double-click it and pick the .exe.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\run-on-phone.ps1" -Restore %*
