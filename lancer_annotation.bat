@echo off
REM Lance Outil d'annotation : app/annoter.py sur http://localhost:8503
REM Toujours "python -m streamlit" : sur cette machine, la commande "streamlit" seule
REM appartient a Python 3.13, ou OpenCV n'est pas installe (le projet utilise Python 3.11).
cd /d "%~dp0"

python -c "import cv2, streamlit" 2>nul
if errorlevel 1 (
    echo ERREUR : la commande "python" ne trouve pas OpenCV ou Streamlit.
    echo Installez les dependances avec : python -m pip install -r requirements.txt
    pause
    exit /b 1
)

REM Ouvre le navigateur des que le serveur repond (attente de 60 s au plus).
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 60; $i++) { try { Invoke-WebRequest -UseBasicParsing http://localhost:8503/_stcore/health -TimeoutSec 2 | Out-Null; Start-Process 'http://localhost:8503'; break } catch { Start-Sleep -Seconds 1 } }"

echo Outil d'annotation : http://localhost:8503   (fermer cette fenetre ou Ctrl+C pour arreter)
python -m streamlit run app/annoter.py --server.port 8503 --server.headless true
pause
