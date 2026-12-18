@echo off
REM ======================================================================
REM  GestureFlow - touchless presentation control
REM
REM  run.bat                 start the app (double-click)
REM  run.bat dry             start without sending keys (rehearsal)
REM  run.bat collect ...     record your own samples
REM  run.bat livetest ...    guided live test (30 triggers per gesture)
REM  run.bat test            run unit tests
REM  run.bat research        re-run the full research pipeline (~1-2 h)
REM  run.bat report          rebuild report + slides from results
REM ======================================================================
setlocal
set "ROOT=%~dp0"
if "%GESTUREFLOW_VENV%"=="" set "GESTUREFLOW_VENV=C:\gestureflow_data\.venv"
set "PY=%GESTUREFLOW_VENV%\Scripts\python.exe"
set "PYTHONPATH=%ROOT%src"
set "PYTHONIOENCODING=utf-8"
set "GLOG_minloglevel=2"
set "TF_CPP_MIN_LOG_LEVEL=2"

if not exist "%PY%" (
    echo [GestureFlow] First start: creating Python environment in %GESTUREFLOW_VENV% ...
    where python >nul 2>nul || (echo Python 3.10+ not found. Install it from https://www.python.org/downloads/ & pause & exit /b 1)
    python -m venv "%GESTUREFLOW_VENV%" || (pause & exit /b 1)
    "%PY%" -m pip install --upgrade pip
    "%PY%" -m pip install -r "%ROOT%requirements.txt" || (echo Dependency install failed. & pause & exit /b 1)
)

if not exist "%ROOT%models\hand_landmarker.task" (
    echo [GestureFlow] Downloading MediaPipe hand model ...
    curl.exe -L -s -o "%ROOT%models\hand_landmarker.task" https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
)

set "CMD=%~1"
if "%CMD%"=="" goto app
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
"%PY%" -m pytest "%ROOT%tests" -q -p no:cacheprovider
goto end
:research
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
for %%S in (01_build_dataset 02_verify_landmarks 03_train_landmark_models 04_build_image_subset 05_image_experiments 06_select_best 08_make_report) do (
    echo ==== %%S
    "%PY%" -u "%ROOT%scripts\%%S.py" || (echo step %%S failed & pause & exit /b 1)
)
goto end
:report
"%PY%" -u "%ROOT%scripts\08_make_report.py"
goto end

:end
if errorlevel 1 pause
endlocal
