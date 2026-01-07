@echo off
echo ==========================================
echo       Launching RegionSense... 🛰️
echo ==========================================
echo.
cd /d "%~dp0"
streamlit run app/app.py
echo.
echo If the app closed unexpectedly, check the errors above.
pause
