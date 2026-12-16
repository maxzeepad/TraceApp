# Cell 3: eye-movement and handwriting analysis
# Eye checks: MediaPipe Face Landmarker runs in your browser and finds your irises in each
#   camera frame. Only those eye positions come here (never the video). This cell turns
#   them into gaze, then measures steadiness, smooth following and reaction time.
# Handwriting: the traced spiral (pen positions over time) and an optional photo of a
#   handwritten sentence are measured here with NumPy and OpenCV.

import base64
import csv
import json
import os
from datetime import datetime

import cv2
import numpy as np
from google.colab import output
from IPython.display import JSON

EYE_CSV = "eye_sessions.csv"
HAND_CSV = "handwriting_sessions.csv"


class CheckProblem(Exception):
    """A check we can't measure. The message is shown in the app."""


def _append_csv(path, fields, row):
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore", restval="")
        if is_new:
            w.writeheader()
        w.writerow(row)


def _clean(d):
    out = {}
    for k, v in d.items():
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            out[k] = None
        elif isinstance(v, (int, np.integer)):
            out[k] = int(v)
        else:
            out[k] = round(float(v), 3)
    return out


def _count_jumps(t, x, y, size, window=0.1, min_gap=0.15):
    """Count quick eye jumps: moves bigger than `size` (fraction of screen) within `window` s.
    The size grows with the camera's own jitter, so a shaky picture isn't counted as jumps."""
    if len(t) < 5:
        return 0
    jitter = 1.4826 * np.median(np.hypot(np.diff(x), np.diff(y))) / np.sqrt(2)
    size = max(size, 6 * jitter)
    j = np.searchsorted(t, t - window)
    j = np.clip(j, 0, len(t) - 1)
    disp = np.hypot(x - x[j], y - y[j])
    n, last = 0, -1e9
    for tt, d in zip(t, disp):
        if d > size:
            if tt - last > min_gap:
                n += 1
            last = tt
    return n


# =============================================================================
# EYES
# =============================================================================
def _arr(values):
    """List -> float array, with empty values (face not found) as NaN."""
    return np.array([np.nan if v is None else v for v in values], float)


def analyze_eye(d):
    t = _arr(d["t"]) / 1000                         # seconds since the check started
    pt = _arr(d["pt"]) / 1000                       # seconds since this part started
    ph = np.asarray(d["ph"])
    k = np.asarray(d["k"], int)
    rx = _arr(d["rx"])                              # iris position inside the eye (raw)
    ry = _arr(d["ry"])
    blink = _arr(d["blink"])
    face = np.asarray(d["face"], bool)
    tx = _arr(d["tx"])                              # where the butterfly was (0-1 of screen)
    ty = _arr(d["ty"])
    hx = _arr(d["hx"])
    hy = _arr(d["hy"])

    if len(t) < 100:
        raise CheckProblem("The camera sent too few pictures to measure. Close other apps that use the camera, then try again.")
    ok = face & (blink < 0.45) & np.isfinite(rx) & np.isfinite(ry)
    valid_pct = ok.mean() * 100
    if valid_pct < 50:
        raise CheckProblem("We couldn't see your eyes clearly for most of the check. "
                           "Face the camera with light on your face (not behind you), then try again.")

    # --- 1. Warm-up: learn how your iris position maps to places on the screen ----------
    pts = []
    for j in range(5):
        s = ok & (ph == "cal") & (k == j) & (pt >= 0.6)
        if s.sum() >= 4:
            pts.append((np.median(rx[s]), np.median(ry[s]), tx[s][0], ty[s][0]))
    if len(pts) < 4:
        raise CheckProblem("The warm-up didn't work. Keep your face in view and look right at each butterfly, then try again.")
    P = np.array(pts)
    X = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    map_x = np.linalg.lstsq(X, P[:, 2], rcond=None)[0]
    map_y = np.linalg.lstsq(X, P[:, 3], rcond=None)[0]
    spread = abs(P[np.argmax(P[:, 2]), 0] - P[np.argmin(P[:, 2]), 0])
    if spread < 0.01:
        raise CheckProblem("Your eyes didn't seem to move during the warm-up. "
                           "Keep your head still, move only your eyes, and sit a little closer.")

    G = np.c_[rx, ry, np.ones(len(rx))]
    gx_all, gy_all = G @ map_x, G @ map_y
    # Calm webcam noise: median of each sample and its neighbours (valid samples only)
    idx = np.where(ok)[0]
    gx = np.full(len(t), np.nan)
    gy = np.full(len(t), np.nan)
    for arr_in, arr_out in ((gx_all, gx), (gy_all, gy)):
        v = arr_in[idx]
        sm = np.array([np.median(v[max(0, i - 1):i + 2]) for i in range(len(v))])
        arr_out[idx] = sm

    m, notes = {}, []

    # --- 2. Hold still: how much the gaze wanders while looking at a still butterfly ----
    s = ok & (ph == "fix") & (pt >= 1.0)
    if s.sum() >= 30:
        sx = 1.4826 * np.median(np.abs(gx[s] - np.median(gx[s])))
        sy = 1.4826 * np.median(np.abs(gy[s] - np.median(gy[s])))
        m["fixStab"] = np.hypot(sx, sy) * 100                       # % of screen
        dur = t[s][-1] - t[s][0]
        m["intrusions"] = _count_jumps(t[s], gx[s], gy[s], 0.05) / max(dur, 1e-6) * 10   # per 10 s
    else:
        notes.append("Not enough clear pictures during the 'hold still' part.")

    # --- 3. Follow: smooth pursuit of a butterfly floating side to side -----------------
    allp = ph == "pur"
    s = ok & allp & (pt >= 2.0)
    if s.sum() >= 60:
        best = None
        for lag in np.arange(0, 0.52, 0.02):
            tl = np.interp(t[s] - lag, t[allp], tx[allp])
            r = np.corrcoef(tl, gx[s])[0, 1]
            if best is None or r > best[0]:
                best = (r, lag, tl)
        r, lag, tl = best
        slope, icpt = np.polyfit(tl, gx[s], 1)
        m["pursuitGain"] = slope                                     # 1.0 = kept pace exactly
        m["pursuitLag"] = lag * 1000                                 # ms
        m["pursuitFit"] = max(r, 0) * 100                            # how closely gaze matched (%)
        resid = gx[s] - (slope * tl + icpt)
        dur = t[s][-1] - t[s][0]
        m["catchUp"] = _count_jumps(t[s], resid, np.zeros_like(resid), 0.06) / max(dur, 1e-6) * 10
    else:
        notes.append("Not enough clear pictures during the 'follow' part.")

    # --- 4. Jump: reaction time when the butterfly jumps ------------------------------
    lat, acc = [], []
    jumps = d.get("jumps", [])
    for n, jp in enumerate(jumps):
        tj, a, b = jp["t"] / 1000, jp["from"], jp["to"]
        amp = b - a
        t_next = jumps[n + 1]["t"] / 1000 if n + 1 < len(jumps) else t[-1]
        pre = ok & (t >= tj - 0.25) & (t <= tj)
        post = np.where(ok & (t > tj) & (t <= min(tj + 1.0, t_next)))[0]
        if pre.sum() < 2 or len(post) < 4 or abs(amp) < 0.1:
            continue
        base = np.median(gx[pre])
        prog = (gx[post] - base) / amp
        hit = np.where(prog >= 0.5)[0]
        if not len(hit):
            continue
        i = hit[0]
        if i == 0:
            t_cross = t[post[0]]
        else:   # interpolate between the two pictures either side of halfway
            p0, p1 = prog[i - 1], prog[i]
            t_cross = t[post[i - 1]] + (0.5 - p0) / (p1 - p0) * (t[post[i]] - t[post[i - 1]])
        latency = t_cross - tj
        if not 0.08 <= latency <= 0.9:
            continue
        settle = ok & (t >= t_cross + 0.25) & (t <= min(t_cross + 0.6, t_next))
        lat.append(latency)
        if settle.sum() >= 3:
            acc.append(max(0.0, 1 - abs(np.median(gx[settle]) - b) / abs(amp)) * 100)
    m["sacTrials"] = len(lat)
    if len(lat) >= 3:
        m["sacLatency"] = np.median(lat) * 1000                      # ms
        m["sacAccuracy"] = np.median(acc) if acc else None           # % of the way to the target
    else:
        notes.append("Too few clear jumps to measure reaction time.")

    # --- 5. Blinks and picture quality -----------------------------------------------
    seen = face & np.isfinite(blink)
    total = t[-1] - t[0]
    b = blink[seen] > 0.5
    m["blinkRate"] = int(np.sum(b[1:] & ~b[:-1])) / max(total, 1e-6) * 60   # per minute
    m["fps"] = len(t) / max(total, 1e-6)
    m["validPct"] = valid_pct
    head = np.hypot(np.nanstd(hx[face]), np.nanstd(hy[face])) * 100
    m["headMove"] = head
    if head > 4:
        notes.append("Your head moved quite a bit, so these numbers may be less accurate. Try resting your elbows on the table next time.")
    if m["fps"] < 15:
        notes.append("The camera was slow (under 15 pictures a second), so reaction time is less precise.")
    return _clean(m), notes


# =============================================================================
# HANDWRITING: spiral traced on screen
# =============================================================================
def analyze_spiral(d):
    g = d["guide"]
    cx, cy, r0, rmax, turns = g["cx"], g["cy"], g["r0"], g["rmax"], g["turns"]
    b = (rmax - r0) / (turns * 2 * np.pi)
    total_angle = turns * 2 * np.pi
    errs, pos, residuals = [], [], []
    path = dur = 0.0
    strokes = [s for s in d["strokes"] if len(s["t"]) >= 3]
    for st in strokes:
        x, y, t = (np.asarray(st[c], float) for c in ("x", "y", "t"))
        keep = np.r_[True, np.diff(t) > 0]
        x, y, t = x[keep], y[keep], t[keep]
        r = np.hypot(x - cx, y - cy)
        th = np.mod(np.arctan2(y - cy, x - cx), 2 * np.pi)
        turn = np.clip(np.round((r - r0 - b * th) / (2 * np.pi * b)), 0, turns - 1)
        along = th + 2 * np.pi * turn
        e = r - (r0 + b * along)                     # + outside the guide line, - inside
        errs.append(e)
        pos.append(along)
        path += np.sum(np.hypot(np.diff(x), np.diff(y)))
        dur += (t[-1] - t[0]) / 1000
        # Tremor: quick wobble around the slow path, from the line resampled at 100 Hz
        if t[-1] - t[0] >= 600:
            tu = np.arange(t[0], t[-1], 10.0)
            eu = np.interp(tu, t, e)
            slow = np.convolve(eu, np.ones(25) / 25, mode="same")
            residuals.append((eu - slow)[12:-12])
    if not errs:
        raise CheckProblem("We didn't get a spiral drawing. Trace along the grey line, starting at the dot.")
    pos = np.concatenate(pos)
    coverage = (pos.max() - pos.min()) / total_angle
    if coverage < 0.5:
        raise CheckProblem("Please trace at least half of the spiral, then press Next.")
    e = np.concatenate(errs)
    m = {
        "spiralError": np.mean(np.abs(e)) / rmax * 100,              # % of spiral size
        "spiralTime": dur,
        "penLifts": len(strokes) - 1,
        "spiralCoverage": coverage * 100,
        "tremor": None,
        "tremorHz": None,
    }
    if residuals:
        res = np.concatenate(residuals)
        m["tremor"] = np.sqrt(np.mean(res ** 2)) / rmax * 100        # % of spiral size
        longest = max(residuals, key=len)
        if len(longest) >= 128:
            spec = np.abs(np.fft.rfft(longest * np.hanning(len(longest)))) ** 2
            f = np.fft.rfftfreq(len(longest), 0.01)
            band = (f >= 1) & (f <= 20)
            trem = (f >= 3) & (f <= 12)
            if spec[band].sum() > 0 and trem.any():
                i = np.argmax(np.where(trem, spec, 0))
                near = (f >= f[i] - 0.75) & (f <= f[i] + 0.75)
                if spec[near].sum() / spec[band].sum() > 0.3:      # a clear rhythm, not random wobble
                    m["tremorHz"] = f[i]
    return m


# =============================================================================
# HANDWRITING: photo of a handwritten sentence
# =============================================================================
def analyze_photo(b64):
    data = np.frombuffer(base64.b64decode(b64.split(",")[-1]), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise CheckProblem("We couldn't open that photo. Try a JPG or PNG picture.")
    scale = 1400 / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    H, W = img.shape
    if cv2.Laplacian(img, cv2.CV_64F).var() < 8:
        raise CheckProblem("The photo looks blurry. Hold the page still and close enough to fill the camera, then take it again.")

    # Ink = pixels clearly darker than the paper around them
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    ink = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 15)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(ink, 8)
    x, y, w, h, area = (st[1:, i] for i in range(5))
    good = (area >= 25) & (h >= 8) & (h <= 0.25 * H) & (w <= 0.6 * W)
    ids = np.where(good)[0] + 1
    if len(ids) < 5:
        raise CheckProblem("We couldn't find writing in that photo. Write in dark pen, fill most of the picture with the page, then try again.")
    hs = st[ids, 3].astype(float)
    med = np.median(hs)
    core = ids[(hs >= 0.4 * med) & (hs <= 2.5 * med)]        # skip dots, commas and smudges
    ch = st[core, 3].astype(float)

    m = {"sizeCV": np.std(ch) / np.mean(ch) * 100}           # % variation in letter/word height

    # Slant: lean of each piece of writing, from its shape (image moments). + = leans right
    angles, weights = [], []
    for i in core:
        xs, ys, ws, hh = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        mask = (lab[ys:ys + hh, xs:xs + ws] == i).astype(np.uint8)
        mo = cv2.moments(mask, binaryImage=True)
        if mo["mu02"] > 0:
            angles.append(np.degrees(np.arctan(-mo["mu11"] / mo["mu02"])))
            weights.append(st[i, 4])
    if angles:
        a, wt = np.array(angles), np.array(weights, float)
        m["slantDeg"] = np.average(a, weights=wt)
        m["slantSD"] = np.sqrt(np.average((a - m["slantDeg"]) ** 2, weights=wt))

    # Lines of writing: group pieces whose middles sit at a similar height
    order = core[np.argsort(cen[core, 1])]
    lines, cur = [], [order[0]]
    for i in order[1:]:
        if cen[i, 1] - np.mean(cen[cur, 1]) > 0.7 * med:
            lines.append(cur)
            cur = [i]
        else:
            cur.append(i)
    lines.append(cur)
    wob, drift = [], []
    for ln in lines:
        if len(ln) < 3:
            continue
        bx = cen[ln, 0]
        by = (st[ln, 1] + st[ln, 3]).astype(float)           # bottom edge of each piece
        slope, icpt = np.polyfit(bx, by, 1)
        res = by - (slope * bx + icpt)
        wob.append(np.std(res) / med * 100)
        drift.append(np.degrees(np.arctan(-slope)))
    m["lines"] = len([ln for ln in lines if len(ln) >= 3])
    m["pieces"] = len(core)
    if wob:
        m["baselineWobble"] = float(np.median(wob))          # % of letter height
        m["lineDrift"] = float(np.median(drift))             # degrees, + = rises to the right
    return m


# =============================================================================
# Talking to the app (uses take_upload() and the upload channel from Cell 2)
# =============================================================================
EYE_FIELDS = ["time", "seconds", "fixStab", "intrusions", "pursuitGain", "pursuitLag", "pursuitFit", "catchUp",
              "sacLatency", "sacAccuracy", "sacTrials", "blinkRate", "fps", "validPct", "headMove"]
HAND_FIELDS = ["time", "spiralError", "tremor", "tremorHz", "spiralTime", "penLifts", "spiralCoverage", "pointer",
               "sizeCV", "slantDeg", "slantSD", "baselineWobble", "lineDrift", "lines", "pieces", "photoFile"]


def eye_analyze(upload_id, n_chunks):
    try:
        d = json.loads(take_upload(upload_id, n_chunks))
        m, notes = analyze_eye(d)
        _append_csv(EYE_CSV, EYE_FIELDS, {"time": datetime.now().isoformat(timespec="seconds"),
                                          "seconds": round(d["t"][-1] / 1000, 1), **m})
        return JSON({"measures": m, "notes": notes})
    except CheckProblem as e:
        return JSON({"error": str(e)})
    except Exception as e:
        return JSON({"error": f"Something went wrong measuring the eye check ({type(e).__name__}: {e})."})


def hand_analyze(upload_id, n_chunks):
    try:
        d = json.loads(take_upload(upload_id, n_chunks))
        m, notes = analyze_spiral(d["spiral"]), []
        row = {"time": datetime.now().isoformat(timespec="seconds"), "pointer": d["spiral"].get("pointer", "")}
        if m["tremorHz"]:
            notes.append(f"Your spiral line had a regular wobble of about {m['tremorHz']:.1f} times a second.")
        if d.get("photo"):
            try:
                m.update(analyze_photo(d["photo"]))
                os.makedirs("handwriting", exist_ok=True)
                row["photoFile"] = f"handwriting/{row['time'].replace(':', '-')}.jpg"
                with open(row["photoFile"], "wb") as fh:
                    fh.write(base64.b64decode(d["photo"].split(",")[-1]))
            except CheckProblem as e:
                notes.append("Paper sample: " + str(e))
        m = _clean(m)
        _append_csv(HAND_CSV, HAND_FIELDS, {**row, **m})
        return JSON({"measures": m, "notes": notes})
    except CheckProblem as e:
        return JSON({"error": str(e)})
    except Exception as e:
        return JSON({"error": f"Something went wrong measuring the handwriting check ({type(e).__name__}: {e})."})


output.register_callback("eye.analyze", eye_analyze)
output.register_callback("hand.analyze", hand_analyze)
VISION_READY = True
print("Eye and handwriting analysis is ready. Now run Cell 4 and Cell 5.")
