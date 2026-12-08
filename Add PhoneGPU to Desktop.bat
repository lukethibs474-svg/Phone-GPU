@echo off
rem Puts a PhoneGPU button on your Desktop. Run this once.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$s = (New-Object -ComObject WScript.Shell).CreateShortcut([IO.Path]::Combine([Environment]::GetFolderPath('Desktop'),'PhoneGPU.lnk'));" ^
  "$s.TargetPath = '%~dp0PhoneGPU.bat'; $s.WorkingDirectory = '%~dp0'; $s.WindowStyle = 7;" ^
  "$s.IconLocation = '%~dp0node_modules\electron\dist\electron.exe,0'; $s.Description = 'Use your iPhone as a GPU'; $s.Save()"
if errorlevel 1 (
  echo Could not create the shortcut.
  pause
  exit /b 1
)
echo Done. Look for "PhoneGPU" on your Desktop.
pause
