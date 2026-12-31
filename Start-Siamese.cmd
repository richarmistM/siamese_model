@echo off
setlocal
cd /d "%~dp0"
"%USERPROFILE%\miniconda3\Scripts\conda.exe" run --no-capture-output -n siamese_model python desktop.py
if errorlevel 1 pause
