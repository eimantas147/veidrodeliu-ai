@echo off
chcp 65001 >nul
title Veidrodeliu AI
cd /d "%~dp0"
if exist "requirements.txt" goto ok_aplankas
echo.
echo Sis failas paleistas tiesiai is ZIP archyvo - taip neveiks.
echo Spustelekite ZIP desiniu peles klavisu - "Isskleisti viska" (Extract All),
echo tada atidarykite isskleista aplanka ir paleiskite si faila is ten.
pause
exit /b 1
:ok_aplankas

if exist ".venv\Scripts\pythonw.exe" goto paleisti

echo Pirmas paleidimas: diegiamos reikalingos bibliotekos, tai uztruks kelias minutes...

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
if errorlevel 1 goto nepavyko
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto nepavyko

:paleisti
start "" ".venv\Scripts\pythonw.exe" "src\demo_camera.py"
exit /b 0

:nera_python
echo.
echo Nepavyko rasti ar idiegti Python.
echo Atsisiuskite Python 3.12 is https://www.python.org/downloads/ ,
echo diegiant pazymekite "Add python.exe to PATH", ir paleiskite si faila dar karta.
pause
exit /b 1

:nepavyko
echo.
echo Bibliotekos neisidiegia. Patikrinkite interneto rysi ir bandykite dar karta.
if exist .venv rmdir /s /q .venv
pause
exit /b 1
