@echo off
chcp 65001 >nul
title Veidrodeliu AI - programos kurimas
cd /d "%~dp0"
if exist "requirements.txt" goto ok_aplankas
echo.
echo Sis failas paleistas tiesiai is ZIP archyvo - taip neveiks.
echo Spustelekite ZIP desiniu peles klavisu - "Isskleisti viska" (Extract All),
echo tada atidarykite isskleista aplanka ir paleiskite si faila is ten.
pause
exit /b 1
:ok_aplankas
echo Kuriama programa VeidrodeliuAI.exe. Tai uztruks 3-10 minuciu, langa palikite atidaryta.
echo.

if exist ".venv\Scripts\python.exe" goto diegti

rem ---- surandamas Python (3.10-3.13); jei nera - idiegiamas automatiskai ----
set "PYEXE="
py -V:3.12 -c "import sys" >nul 2>&1 && set "PYEXE=py -V:3.12"
if not defined PYEXE py -3.12 -c "import sys" >nul 2>&1 && set "PYEXE=py -3.12"
if not defined PYEXE if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYEXE="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PYEXE python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,13)" >nul 2>&1 && set "PYEXE=python"
if defined PYEXE goto rastas
echo Python nerastas. Diegiamas Python 3.12 (reikia interneto, gali paklausti leidimo)...
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYEXE="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined PYEXE goto nera_python
:rastas
%PYEXE% -m venv .venv
if errorlevel 1 goto klaida

:diegti
".venv\Scripts\python.exe" -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto klaida

".venv\Scripts\python.exe" -m PyInstaller --noconfirm --windowed --name VeidrodeliuAI ^
  --paths "%CD%\src" --collect-all mediapipe --collect-data cv2 --collect-submodules sklearn ^
  --distpath "%CD%\programa" --workpath "%CD%\build_tmp" --specpath "%CD%\build_tmp" ^
  "%CD%\src\demo_camera.py"
if errorlevel 1 goto klaida

xcopy /e /i /y "models" "programa\VeidrodeliuAI\models" >nul
xcopy /e /i /y "data" "programa\VeidrodeliuAI\data" >nul
rmdir /s /q build_tmp

powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\Veidrodeliu AI.lnk'); $s.TargetPath='%CD%\programa\VeidrodeliuAI\VeidrodeliuAI.exe'; $s.WorkingDirectory='%CD%\programa\VeidrodeliuAI'; $s.Save()"

echo.
echo Baigta! Darbalaukyje atsirado nuoroda "Veidrodeliu AI" - paleiskite programa du kartus spustelej.
echo Pati programa yra aplanke: programa\VeidrodeliuAI\VeidrodeliuAI.exe
pause
exit /b 0

:nera_python
echo.
echo Nepavyko rasti ar idiegti Python.
echo Atsisiuskite Python 3.12 is https://www.python.org/downloads/ ,
echo diegiant pazymekite "Add python.exe to PATH", ir paleiskite si faila dar karta.
pause
exit /b 1

:klaida
echo.
echo Nepavyko. Nukopijuokite klaidos teksta ir atsiuskite.
if exist build_tmp rmdir /s /q build_tmp
pause
exit /b 1
