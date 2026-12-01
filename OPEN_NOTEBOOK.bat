@echo off
setlocal
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Please run RUN_FINAL_ANALYSIS.bat first to create the environment.
    pause
    exit /b 1
)
"%~dp0venv\Scripts\python.exe" -m notebook "%~dp0notebooks\01_Final_Statistical_Analysis_50_Features.ipynb"
if errorlevel 1 (
    echo Could not open Jupyter Notebook. Run RUN_FINAL_ANALYSIS.bat to install requirements.
    pause
)
