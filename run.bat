@echo off
cd /d "%~dp0"
set "OPENBLAS_NUM_THREADS=1"
if exist ".venv\tcl8.6\init.tcl" set "TCL_LIBRARY=./.venv/tcl8.6"
if exist ".venv\tk8.6\tk.tcl" set "TK_LIBRARY=./.venv/tk8.6"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m fdmfem
) else (
  python -m fdmfem
)
if errorlevel 1 pause
