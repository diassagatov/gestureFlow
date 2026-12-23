# GestureFlow

Touchless presentation control from a webcam. Four gestures, CPU only, Windows.

| Gesture | Command | Key |
|---|---|---|
| ☝️ one finger | Next | → |
| ✌️ V sign | Previous | ← |
| 👌 OK | Start presentation | F5 |
| 🤘 rock | End presentation | Esc |

## Run

1. Double-click `run.bat`. The first start creates a Python environment in `C:\gestureflow_data\.venv` and installs dependencies (needs Python 3.10+).
2. Click into PowerPoint / Google Slides / a PDF viewer so it is the active window.
3. Hold a gesture for 0.5 s (Next/Previous) or 0.8 s (Start/End). Lower your hand before repeating.

Pause: `Ctrl+Alt+P` (global) or `P` in the preview window. Quit: `Q` in the preview window.

**Add-on: open-palm swipes.** Move an open palm ✋ quickly to the left for Next or to the right for Previous.
How it works and how to tune it: [docs/swipe_gestures.md](docs/swipe_gestures.md).

| Command | What it does |
|---|---|
| `run.bat` | live control |
| `run.bat dry` | rehearsal: shows commands, sends no keys |
| `run.bat livetest` | guided test: 30 prompts per gesture + 3 min free talk |
| `run.bat collect --session NAME` | record your own samples |
| `run.bat test` | unit tests |
| `run.bat research` | full research pipeline (dataset, all models, report) |
| `run.bat report` | rebuild report and slides from saved results |

Settings (key mapping, thresholds, camera) are in `config.yaml`. For Google Slides use `modifiers: [ctrl]` on F5.

## Results

See `reports/report.pdf` (full write-up) and `reports/GestureFlow_final.pptx` (slides).
Raw numbers: `reports/results/**/*.json`, live test: `reports/live_test.json`.

## Layout

```
src/gestureflow/   app, pipeline, landmarks, trigger FSM, keys, models/, data/
scripts/           01-09 research pipeline (numbered in run order)
tests/             pytest suite
models/            hand_landmarker.task, best/ (model used by the app), landmark/, image/
reports/           report.md/.pdf, slides, figures/, results/
```
Large data (HaGRID annotations, image crops, venv) lives in `C:\gestureflow_data`, outside OneDrive.
