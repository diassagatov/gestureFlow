@echo off
REM ======================================================================
REM  GestureFlow - touchless presentation control
REM
REM  run.bat                 start the app (double-click)
REM  run.bat setup           only install and self-check, do not start
REM  run.bat dry             start without sending keys (rehearsal)
REM  run.bat collect ...     record your own samples
REM  run.bat livetest ...    guided live test (30 triggers per gesture)
REM  run.bat test            run unit tests
REM  run.bat research        re-run the full research pipeline (~1-2 h)
REM  run.bat report          rebuild report + slides from results
REM ======================================================================
setlocal EnableExtensions
set "ROOT=%~dp0"
cd /d "%ROOT%"
set "PYTHONPATH=%ROOT%src"
set "PYTHONIOENCODING=utf-8"
set "GLOG_minloglevel=2"
set "TF_CPP_MIN_LOG_LEVEL=2"

REM ---- where the Python environment lives (outside the project / OneDrive)
if not "%GESTUREFLOW_VENV%"=="" goto venv_chosen
set "GESTUREFLOW_VENV=%LOCALAPPDATA%\GestureFlow\venv"
if exist "C:\gestureflow_data\.venv\Scripts\python.exe" set "GESTUREFLOW_VENV=C:\gestureflow_data\.venv"
:venv_chosen
set "PY=%GESTUREFLOW_VENV%\Scripts\python.exe"
if exist "%PY%" goto check_deps

REM ---- first start: find a Python that MediaPipe supports (3.10 - 3.13)
echo.
echo [GestureFlow] First start: setting up. This takes a few minutes, only once.
call :find_python
if defined BASEPY goto make_venv
echo [GestureFlow] No suitable Python 3.10-3.13 found.
where winget >nul 2>nul
if errorlevel 1 goto no_python
echo [GestureFlow] Installing Python 3.12 with winget ...
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
call :find_python
if defined BASEPY goto make_venv
:no_python
echo.
echo   Please install Python 3.12 from https://www.python.org/downloads/
echo   and tick "Add python.exe to PATH". Then run run.bat again.
pause
exit /b 1

:make_venv
echo [GestureFlow] Using %BASEPY%
%BASEPY% -m venv "%GESTUREFLOW_VENV%"
if errorlevel 1 goto venv_failed
"%PY%" -m pip install --disable-pip-version-check -q --upgrade pip

:check_deps
REM ---- (re)install app dependencies when requirements.txt changed
fc /b "%ROOT%requirements.txt" "%GESTUREFLOW_VENV%\installed_requirements.txt" >nul 2>nul
if not errorlevel 1 goto deps_ok
echo [GestureFlow] Installing dependencies ...
"%PY%" -m pip install --disable-pip-version-check -r "%ROOT%requirements.txt"
if errorlevel 1 goto deps_failed
copy /y "%ROOT%requirements.txt" "%GESTUREFLOW_VENV%\installed_requirements.txt" >nul
:deps_ok

if exist "%ROOT%models\hand_landmarker.task" goto model_ok
echo [GestureFlow] Downloading MediaPipe hand model ...
curl.exe -L -s -o "%ROOT%models\hand_landmarker.task" https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
:model_ok

set "CMD=%~1"
if "%CMD%"=="" goto app
if /I "%CMD%"=="setup" goto setup
if /I "%CMD%"=="dry" goto dry
if /I "%CMD%"=="collect" goto collect
if /I "%CMD%"=="livetest" goto livetest
if /I "%CMD%"=="test" goto test
if /I "%CMD%"=="research" goto research
if /I "%CMD%"=="report" goto report
echo Unknown command "%CMD%". See the header of run.bat.
exit /b 1

:app
"%PY%" -m gestureflow.app %2 %3 %4 %5
goto end
:setup
"%PY%" -c "import cv2, mediapipe, lightgbm, pynput, yaml; from gestureflow.pipeline import load_best; m, meta = load_best('models/best'); import numpy as np; p = m.predict_proba(np.zeros((1, 42), np.float32)); print('[GestureFlow] setup OK -', meta.get('model'), '- output', p.shape)"
goto end
:dry
"%PY%" -m gestureflow.app --dry-run %2 %3 %4
goto end
:collect
"%PY%" -m gestureflow.collect %2 %3 %4 %5
goto end
:livetest
"%PY%" -m gestureflow.livetest %2 %3 %4 %5
goto end
:test
"%PY%" -m pip install --disable-pip-version-check -q -r "%ROOT%requirements-research.txt"
"%PY%" -m pytest "%ROOT%tests" -q -p no:cacheprovider
goto end
:research
"%PY%" -m pip install --disable-pip-version-check -q -r "%ROOT%requirements-research.txt"
"%PY%" -m pip install --disable-pip-version-check -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
for %%S in (01_build_dataset 02_verify_landmarks 03_train_landmark_models 04_build_image_subset 05_image_experiments 06_select_best 08_make_report) do (
    echo ==== %%S
    "%PY%" -u "%ROOT%scripts\%%S.py" || goto step_failed
)
goto end
:report
"%PY%" -m pip install --disable-pip-version-check -q -r "%ROOT%requirements-research.txt"
"%PY%" -u "%ROOT%scripts\08_make_report.py"
goto end

:step_failed
echo A research step failed, see the output above.
pause
exit /b 1
:venv_failed
echo [GestureFlow] Could not create the Python environment in %GESTUREFLOW_VENV%
pause
exit /b 1
:deps_failed
echo [GestureFlow] Dependency installation failed. Check the internet connection / proxy and run again.
pause
exit /b 1

:end
if errorlevel 1 pause
endlocal
exit /b

REM ---- sets BASEPY to a Python 3.10-3.13 command, or leaves it empty
:find_python
set "BASEPY="
for %%V in (3.12 3.11 3.13 3.10) do (
    if not defined BASEPY (
        py -%%V -c "import sys" >nul 2>nul && set "BASEPY=py -%%V"
    )
)
if defined BASEPY exit /b 0
for %%P in (python python3) do (
    if not defined BASEPY (
        %%P -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul && set "BASEPY=%%P"
    )
)
if defined BASEPY exit /b 0
for %%D in ("%LOCALAPPDATA%\Programs\Python\Python312" "%LOCALAPPDATA%\Programs\Python\Python311" "%ProgramFiles%\Python312" "%ProgramFiles%\Python313") do (
    if not defined BASEPY if exist "%%~D\python.exe" set BASEPY="%%~D\python.exe"
)
exit /b 0
