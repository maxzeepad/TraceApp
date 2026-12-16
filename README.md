# Trace (TraceApp)

Trace is a prototype web app that helps older adults look after their voice, eyes and hands with a few friendly minutes a day. It compares each person only with their own personal baseline, and gives a cheerful weekly check-in that says when a lasting change may be worth mentioning to a doctor.

**Trace is a student research prototype. It is not a medical device and cannot diagnose or rule out any condition.**

Built by the Silent Signs team: Max Zee, Ryan Chen, Ellen Zhao and Kamil Rana.

## What it does

| Area | Activities | How it's measured |
|---|---|---|
| Voice | Read aloud, hold an "ahh", tell a story | [openSMILE](https://audeering.github.io/opensmile-python/) (eGeMAPS features): pitch variation, jitter, shimmer, loudness, clarity, pauses, hold time |
| Eyes | Butterfly Watch: warm-up, hold still, follow, jump | [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) finds the irises in the browser; Python turns them into gaze steadiness, smooth following and reaction time |
| Hands | Trace a spiral; photo of one handwritten sentence | Spiral: distance from the guide line, wobble and its rhythm (FFT). Photo: OpenCV measures size consistency, slant and line straightness |

Other features: a guided tour, a 10-minute personal baseline test, a Daily Voice Quest with stars and badges, plain-language insight pages with charts, a weekly check-in with a four-step scale, and accessibility settings (large text, high contrast, reduced motion).

## Run it

1. Open `notebook/trace_app.ipynb` in [Google Colab](https://colab.research.google.com) (**File > Upload notebook**, or open it from GitHub).
2. Click **Runtime > Run all** and wait about a minute for openSMILE to install.
3. Use the app in Cell 5, or run Cell 7 and click its link to open Trace in its own tab (best for full screen).
4. Allow the microphone and camera when Chrome asks.

Each session's measurements are saved in Colab as `voice_sessions.csv`, `eye_sessions.csv` and `handwriting_sessions.csv` (Cell 6 shows them). Colab deletes them when the runtime shuts down, so download them first.

## Repository layout

```
notebook/trace_app.ipynb    the notebook to run in Colab (built from the files below)
app/trace_app.html          the whole app: screens, recording, MediaPipe eye tracking (HTML, CSS, JavaScript)
analysis/voice_analysis.py  notebook Cell 2: openSMILE voice analysis + the channel the app uses to reach Python
analysis/vision_analysis.py notebook Cell 3: eye-movement, spiral and handwriting-photo analysis
analysis/serve_cell.py      notebook Cell 7: serves Trace in its own browser tab
tools/build_notebook.py     rebuilds the notebook after you edit the files above
tests/                      checks the analysis on synthetic data with known answers
```

## Making changes

1. Edit `app/trace_app.html` or a file in `analysis/`.
2. Run `python tools/build_notebook.py` to put the changes into the notebook.
3. Run `python tests/test_analysis.py` (needs `numpy`, `pandas` and `opencv-python`). It should end with `ALL CHECKS PASSED`.
4. Commit and push.

## Limits

- A webcam at about 30 frames a second is far less precise than a clinic eye tracker.
- Loudness depends on the microphone, and a mouse hides most hand wobble, so results only compare fairly on the same device.
- The warning thresholds in the weekly check-in are the team's own design choices and have not been clinically validated.
- App data lives in the browser tab and is lost when the page reloads.
- Any testing with people needs consent and the right approval before data is collected.
