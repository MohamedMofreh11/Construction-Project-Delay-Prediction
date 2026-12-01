@echo off
setlocal
cd /d "%~dp0"
title Final Project - Statistical Analysis

if not exist "venv\Scripts\python.exe" (
    echo [1/3] Creating project virtual environment...
    py -3 -m venv venv 2>nul
    if errorlevel 1 python -m venv venv
    if errorlevel 1 goto :error
)

set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"

"%PYTHON_EXE%" -c "import numpy, pandas, scipy, openpyxl, matplotlib, notebook" >nul 2>&1
if errorlevel 1 (
    echo [2/3] Installing required packages. Internet connection may be needed...
    "%PYTHON_EXE%" -m pip install --upgrade pip
    if errorlevel 1 goto :error
    "%PYTHON_EXE%" -m pip install -r requirements.txt
    if errorlevel 1 goto :error
) else (
    echo [2/3] Required packages are already installed.
)

echo [3/3] Running the full 4,000-project / 50-feature analysis...
"%PYTHON_EXE%" -m src.run_analysis
if errorlevel 1 goto :error

echo.
echo Completed. Main Excel report:
echo %~dp0data\processed\FINAL_PROJECT_RESULTS.xlsx
echo.
pause
exit /b 0

:error
echo.
echo The setup or analysis did not complete. Please send a screenshot of this window.
pause
exit /b 1
