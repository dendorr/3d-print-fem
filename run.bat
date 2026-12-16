@echo off
cd /d "%~dp0"
set "OPENBLAS_NUM_THREADS=1"
if exist ".venv\printer.txt" set /p "REA_PRINTER=" < ".venv\printer.txt"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m fdmfem
) else (
  python -m fdmfem
)
if errorlevel 1 pause
