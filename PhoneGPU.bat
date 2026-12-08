@echo off
rem Starts the PhoneGPU app. Works from wherever this folder lives.
cd /d "%~dp0"

where node >nul 2>nul
if errorlevel 1 (
  echo PhoneGPU needs Node.js. Install it from https://nodejs.org then run this again.
  pause
  exit /b 1
)

if not exist "node_modules\electron\package.json" (
  echo First run: installing PhoneGPU's parts, this takes a minute...
  call npm install
  if errorlevel 1 (
    echo Install failed. Check your internet connection and try again.
    pause
    exit /b 1
  )
)

rem npm can skip Electron's own download step; run it directly if the program is missing.
if not exist "node_modules\electron\dist\electron.exe" (
  echo Downloading the app engine...
  node node_modules\electron\install.js
  if not exist "node_modules\electron\dist\electron.exe" (
    echo Could not download the app engine. Check your internet connection and try again.
    pause
    exit /b 1
  )
)

rem Start the app with no console window left open.
start "" "node_modules\electron\dist\electron.exe" .
