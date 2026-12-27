@echo off
rem Starts the dashboard. Uses the .venv folder if there is one.
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python app.py %*
