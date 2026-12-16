# Cell 2: openSMILE voice analysis (+ the upload channel all checks share)
# The app (Cell 5) sends each recording here as a 16 kHz WAV file.
# This cell measures it with openSMILE's eGeMAPS feature set and sends the numbers back.

import base64
import csv
import os
import shutil
import tempfile
from datetime import datetime

import numpy as np
import opensmile
from google.colab import output
from IPython.display import JSON

FRAME_SEC = 0.01                 # eGeMAPS frame-by-frame values are 10 ms apart
CSV_PATH = "voice_sessions.csv"  # every real session is added here (your research data)
SAVE_AUDIO = False               # True also keeps each WAV file in the recordings/ folder

# Two passes: one summary row per recording, and one row per 10 ms frame.
functionals = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.Functionals,
)
frames = opensmile.Smile(
    feature_set=opensmile.FeatureSet.eGeMAPSv02,
    feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
)


class RecordingProblem(Exception):
    """A recording we can't measure. The message is shown in the app."""


def runs(flags):
    """Each stretch of True values as (start index, length)."""
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            out.append((start, i - start))
            start = None
    return out


def measure(wav_path, activity):
    """Run openSMILE on one WAV file and return the numbers the app shows."""
    f = functionals.process_file(wav_path).iloc[0]
    lld = frames.process_file(wav_path)
    f0 = lld["F0semitoneFrom27.5Hz_sma3nz"].to_numpy()   # 0 where there's no voice
    loud = lld["Loudness_sma3"].to_numpy()

    voiced = f0 > 0
    voiced_sec = voiced.sum() * FRAME_SEC
    if voiced_sec < 0.5:
        raise RecordingProblem("We couldn't hear a voice in that recording. "
                               "Move a little closer to the microphone and try again.")

    m = {
        "loudness": f["loudness_sma3_amean"],
        "hnr": f["HNRdBACF_sma3nz_amean"],                                   # clarity, dB
        "pitchHz": 27.5 * 2 ** (f["F0semitoneFrom27.5Hz_sma3nz_amean"] / 12),
        "voicedSec": voiced_sec,
    }

    if activity == "sound":
        # Hold time: the longest stretch of voice, ignoring dropouts of 0.1 s or less
        bridged = voiced.copy()
        for s, n in runs(~voiced):
            if n <= 10 and s > 0 and s + n < len(voiced):
                bridged[s:s + n] = True
        m["hold"] = max(n for _, n in runs(bridged)) * FRAME_SEC
        m["jitter"] = f["jitterLocal_sma3nz_amean"] * 100       # fraction -> percent
        m["shimmer"] = f["shimmerLocaldB_sma3nz_amean"]         # dB
    else:
        # Pitch variation: standard deviation of pitch, in semitones
        m["pitchVar"] = f["F0semitoneFrom27.5Hz_sma3nz_amean"] * f["F0semitoneFrom27.5Hz_sma3nz_stddevNorm"]
        # Pauses: quiet gaps of 0.25 s or longer between stretches of speech
        quiet = loud < max(0.02, 0.15 * np.percentile(loud, 90))
        gaps = [n for s, n in runs(quiet) if s > 0 and s + n < len(quiet) and n * FRAME_SEC >= 0.25]
        m["pause"] = float(np.mean(gaps)) * FRAME_SEC if gaps else 0.0
        m["pauseCount"] = len(gaps)

    clean = {}
    for k, v in m.items():
        v = float(v)
        clean[k] = None if np.isnan(v) else round(v, 3)
    return clean


# ---- Talking to the app ------------------------------------------------------
# Recordings arrive in small pieces so large files don't get stuck on the way.
_uploads = {}
FIELDS = ["time", "activity", "seconds", "voicedSec", "loudness", "hnr", "pitchHz",
          "pitchVar", "pause", "pauseCount", "hold", "jitter", "shimmer", "audioFile"]


def ping():
    # VISION_READY is set by Cell 3 (eyes and handwriting)
    return JSON({"version": opensmile.__version__, "vision": bool(globals().get("VISION_READY"))})


def receive_chunk(upload_id, index, data):
    _uploads.setdefault(upload_id, {})[int(index)] = data
    return JSON({"ok": True})


def take_upload(upload_id, n_chunks):
    """Put the pieces of one upload back together (also used by Cell 3)."""
    parts = _uploads.pop(upload_id, {})
    if len(parts) != int(n_chunks):
        raise RecordingProblem("Part of the data got lost on the way. Please try again.")
    return "".join(parts[i] for i in range(int(n_chunks)))


def analyze(upload_id, n_chunks, activity, seconds):
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        with open(path, "wb") as fh:
            fh.write(base64.b64decode(take_upload(upload_id, n_chunks)))
        m = measure(path, activity)
        row = {"time": datetime.now().isoformat(timespec="seconds"), "activity": activity,
               "seconds": round(float(seconds), 1), **m}
        if SAVE_AUDIO:
            os.makedirs("recordings", exist_ok=True)
            row["audioFile"] = f"recordings/{row['time'].replace(':', '-')}_{activity}.wav"
            shutil.copy(path, row["audioFile"])
        is_new = not os.path.exists(CSV_PATH)
        with open(CSV_PATH, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore", restval="")
            if is_new:
                w.writeheader()
            w.writerow(row)
        return JSON({"measures": m})
    except RecordingProblem as e:
        return JSON({"error": str(e)})
    except Exception as e:
        return JSON({"error": f"Something went wrong measuring that recording ({type(e).__name__}: {e})."})
    finally:
        os.remove(path)


output.register_callback("trace.ping", ping)
output.register_callback("trace.chunk", receive_chunk)
output.register_callback("voice.analyze", analyze)
print(f"openSMILE {opensmile.__version__} is ready. Now run Cell 3.")
