@echo off
echo Creating virtual environment for Eyes Analysis Service...

REM Create virtual environment
python -m venv feng_shui_env

REM Activate virtual environment
call feng_shui_env\Scripts\activate.bat

echo Installing dependencies...

REM Upgrade pip first
python -m pip install --upgrade pip

REM Install PyTorch first (often needs special handling)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

REM Install other requirements
pip install -r requirements.txt

echo.
echo Environment setup complete!
echo.
echo To activate the environment, run:
echo    feng_shui_env\Scripts\activate.bat
echo.
echo To test the modules, run:
echo    python test_integration.py
echo.
pause
