@echo off
setlocal
if "%~1"=="" (
  echo Usage: run_measurement.bat "C:\path\to\project" ["C:\path\checkpoint_mapping.json"] [scratch]
  echo Run from the existing CUDA Python environment. This package never starts training.
  exit /b 2
)
set "SRDF_MEASURE_MAXVIT_OPTION="
if "%~3"=="scratch" set "SRDF_MEASURE_MAXVIT_OPTION=-MaxvitScratch"
if not "%~3"=="" if not "%~3"=="scratch" (
  echo The third argument may only be scratch. Default is pretrained MaxViT.
  exit /b 2
)
if "%~2"=="" (
  powershell.exe -NoProfile -File "%~dp0run_measurement.ps1" -ProjectRoot "%~1" %SRDF_MEASURE_MAXVIT_OPTION%
) else (
  powershell.exe -NoProfile -File "%~dp0run_measurement.ps1" -ProjectRoot "%~1" -Mapping "%~2" %SRDF_MEASURE_MAXVIT_OPTION%
)
exit /b %errorlevel%
