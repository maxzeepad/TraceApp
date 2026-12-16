"""Checks the eye and handwriting analysis on synthetic data with known answers.
Run from the repository folder:  python tests/test_analysis.py
Needs numpy, pandas and opencv-python (openSMILE and Colab are replaced by stand-ins)."""
import base64, json, math, os, sys
import cv2, numpy as np
import tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(tempfile.mkdtemp())          # CSV files and test images go in a temporary folder
for f in ("eye_sessions.csv", "handwriting_sessions.csv"):
    if os.path.exists(f): os.remove(f)
import harness
NS, cb = harness.NS, harness.callbacks
rng = np.random.default_rng(1)

def send(name, payload, *args):
    s = json.dumps(payload); size = 50000; n = math.ceil(len(s) / size)
    for i in range(n): cb["trace.chunk"]("u1", i, s[i * size:(i + 1) * size])
    return cb[name]("u1", n, *args).data

# ---------------- synthetic eye check -------------------------------------
GAIN, LAG, LAT, ACC = 0.9, 0.12, 0.25, 0.9
JERKS = False
def simulate(fps=30, noise=0.002, head=0.0):
    rows, jumps, t, prev_tx = [], [], 0.0, 0.5
    def part(name, dur, pos, k=0):
        nonlocal t
        start = t
        while t - start < dur:
            rows.append((t, t - start, name, k) + pos(t - start)); t += 1 / fps
    cal = [(.5, .5), (.1, .5), (.9, .5), (.5, .12), (.5, .88)]
    for k, p in enumerate(cal): part("cal", 1.6, lambda s, p=p: p, k)
    part("fix", 10, lambda s: (.5, .5))
    part("pur", 15, lambda s: (.5 + .38 * math.sin(2 * math.pi * .2 * s), .5))
    sched, s0, side = [], 1.0, 1
    for i in range(10):
        sched.append((s0, .5 + .35 * side)); s0 += 1.5; side = -side
    start_sac = t
    def sacpos(s):
        x = .5
        for st, px in sched:
            if s >= st: x = px
        return (x, .5)
    part("sac", s0 + .5, sacpos)
    prev = .5
    for st, px in sched:
        jumps.append({"t": (start_sac + st) * 1000, "from": prev, "to": px}); prev = px
    # true gaze
    out = {k: [] for k in ("t", "pt", "ph", "k", "rx", "ry", "blink", "face", "tx", "ty", "hx", "hy")}
    for (tt, pt, ph, k, x, y) in rows:
        if ph == "pur":
            gx = .5 + GAIN * .38 * math.sin(2 * math.pi * .2 * (pt - LAG))
        elif ph == "sac":
            gx = .5; prevx = .5
            for st, px in sched:
                if pt >= st + LAT + .05: gx = prevx + ACC * (px - prevx) if False else px - (1 - ACC) * (px - prevx)
                elif pt >= st + LAT: gx = prevx + (pt - st - LAT) / .05 * ACC * (px - prevx)
                if pt >= st + LAT: prevx_hold = px
                prevx = px if pt >= st else prevx
            # simple: last completed jump determines gaze
            gx = .5; last_from = .5
            for st, px in sched:
                if pt >= st:
                    a = last_from
                    if pt < st + LAT: gx = gx
                    elif pt < st + LAT + .05: gx = a + (pt - st - LAT) / .05 * ACC * (px - a)
                    else: gx = a + ACC * (px - a)
                    last_from = px
        else:
            gx = x
            if ph == "fix" and JERKS and any(st <= pt < st + .25 for st in (2.5, 5.0, 7.5)):
                gx = x + .08            # square-wave jerk: away and back 0.25 s later
        gy = y
        blink = 0.9 if rng.random() < 0.02 else 0.05
        out["t"].append(tt * 1000); out["pt"].append(pt * 1000); out["ph"].append(ph); out["k"].append(k)
        out["rx"].append(0.5 - 0.08 * (gx - .5) + rng.normal(0, noise)); out["ry"].append(0.04 * (gy - .5) + rng.normal(0, noise))
        out["blink"].append(blink); out["face"].append(1); out["tx"].append(x); out["ty"].append(y)
        out["hx"].append(.5 + rng.normal(0, head)); out["hy"].append(.5 + rng.normal(0, head))
    out["jumps"] = jumps
    return out

r = send("eye.analyze", simulate(noise=0.0025))
print("EYE noisy webcam:", {k: r["measures"][k] for k in ("fixStab", "intrusions", "catchUp", "pursuitGain", "sacLatency")})
assert r["measures"]["intrusions"] < 2.5 and r["measures"]["catchUp"] < 2.5
JERKS = True
r = send("eye.analyze", simulate(noise=0.001))
JERKS = False
print("EYE:", json.dumps(r))
m = r["measures"]
assert abs(m["pursuitGain"] - GAIN) < 0.08, m["pursuitGain"]
assert abs(m["pursuitLag"] - LAG * 1000) < 60, m["pursuitLag"]
assert 240 <= m["sacLatency"] <= 320, m["sacLatency"]
assert abs(m["sacAccuracy"] - ACC * 100) < 8, m["sacAccuracy"]
assert m["fixStab"] < 3 and m["blinkRate"] > 5 and 4 <= m["intrusions"] <= 9, m

bad = simulate(); bad["face"] = [0] * len(bad["t"])
print("EYE no face:", send("eye.analyze", bad)["error"][:80])
still = simulate(); still["rx"] = [0.5 + rng.normal(0, .0005) for _ in still["t"]]
print("EYE eyes not moving:", send("eye.analyze", still)["error"][:80])

# ---------------- synthetic spiral ------------------------------------------
G = {"cx": .5, "cy": .5, "r0": .03, "rmax": .44, "turns": 3}
b = (G["rmax"] - G["r0"]) / (G["turns"] * 2 * math.pi)
def spiral(hz=6.0, amp=0.004, frac=1.0, split=False):
    pts = {"x": [], "y": [], "t": []}; strokes = [pts]
    n = int(1500 * frac)
    for i in range(n):
        th = i / 1500 * G["turns"] * 2 * math.pi; t = i * 1000 / 60
        r = G["r0"] + b * th + amp * math.sin(2 * math.pi * hz * t / 1000) + rng.normal(0, .0005)
        if split and i == n // 2:
            pts = {"x": [], "y": [], "t": []}; strokes.append(pts)
        pts["x"].append(G["cx"] + r * math.cos(th)); pts["y"].append(G["cy"] + r * math.sin(th)); pts["t"].append(t)
    return {"guide": G, "strokes": strokes, "pointer": "pen"}

def photo(shear_deg=15):
    img = np.full((700, 1400), 245, np.uint8)
    for i, line in enumerate(["The sun is warm and", "the garden is full", "of lovely flowers"]):
        cv2.putText(img, line, (90, 170 + i * 190), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 3.0, 30, 5, cv2.LINE_AA)
    sh = math.tan(math.radians(shear_deg))
    M = np.float32([[1, -sh, sh * 350], [0, 1, 0]])          # top moves right = leans right
    img = cv2.warpAffine(img, M, (1400, 700), borderValue=245)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.imwrite("sample_handwriting.jpg", img)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", img)[1]).decode()

r = send("hand.analyze", {"spiral": spiral(), "photo": photo(15)})
print("HAND:", json.dumps(r))
m = r["measures"]
assert m["tremorHz"] and abs(m["tremorHz"] - 6) < 0.8, m["tremorHz"]
assert m["spiralError"] < 2 and m["penLifts"] == 0
assert 12 < m["slantDeg"] < 40, m["slantDeg"]
assert m["lines"] == 3, m["lines"]
r0 = send("hand.analyze", {"spiral": spiral(photo := None) if False else spiral(amp=0.0), "photo": photo(0)})["measures"]
print("HAND no wobble, upright:", {k: r0[k] for k in ("tremor", "tremorHz", "slantDeg", "baselineWobble", "lineDrift")})
print("slant change from a 15 degree shear:", round(m["slantDeg"] - r0["slantDeg"], 1))
assert r0["tremorHz"] is None and 11 < m["slantDeg"] - r0["slantDeg"] < 19 and r0["tremor"] < m["tremor"]
print("HAND split stroke:", send("hand.analyze", {"spiral": spiral(split=True), "photo": None})["measures"]["penLifts"])
print("HAND half-traced:", send("hand.analyze", {"spiral": spiral(frac=.3), "photo": None})["error"])
blank = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", np.full((600, 900), 240, np.uint8) + rng.integers(0, 12, (600, 900)).astype(np.uint8))[1]).decode()
print("HAND blank photo:", send("hand.analyze", {"spiral": spiral(), "photo": blank})["notes"])
print("PING:", cb["trace.ping"]().data)
print("\n" + open("eye_sessions.csv").read().splitlines()[1][:200])
print(open("handwriting_sessions.csv").read().splitlines()[1][:200])
print("\nALL CHECKS PASSED")
