"""Loads the notebook's Cells 2 and 3 (analysis/*.py) with stand-ins for Colab, IPython and openSMILE,
so the analysis can be tested on any computer. Import as a module."""
import os, sys, types, wave
import numpy as np, pandas as pd

callbacks = {}
class JSONOut:
    def __init__(self, data): self.data = data
ip = types.ModuleType("IPython"); ipd = types.ModuleType("IPython.display"); ipd.JSON = JSONOut
sys.modules["IPython"] = ip; sys.modules["IPython.display"] = ipd
g = types.ModuleType("google"); gc = types.ModuleType("google.colab"); go = types.ModuleType("google.colab.output")
go.register_callback = lambda name, fn: callbacks.__setitem__(name, fn)
gc.output = go; g.colab = gc
sys.modules.update({"google": g, "google.colab": gc, "google.colab.output": go})

fake = types.ModuleType("opensmile"); fake.__version__ = "2.5.1-FAKE"
fake.FeatureSet = types.SimpleNamespace(eGeMAPSv02="e"); fake.FeatureLevel = types.SimpleNamespace(Functionals="f", LowLevelDescriptors="l")
class Smile:
    def __init__(self, feature_set, feature_level): self.level = feature_level
    def process_file(self, path):
        with wave.open(path) as w:
            sr = w.getframerate(); x = np.frombuffer(w.readframes(w.getnframes()), np.int16) / 32768
        hop = sr // 100
        rms = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2)) for i in range(0, len(x) - hop + 1, hop)])
        if self.level == "l":
            return pd.DataFrame({"F0semitoneFrom27.5Hz_sma3nz": np.where(rms > 0.05, 36.0, 0.0), "Loudness_sma3": rms * 5})
        return pd.DataFrame([{"loudness_sma3_amean": 0.9, "HNRdBACF_sma3nz_amean": 13.1,
            "F0semitoneFrom27.5Hz_sma3nz_amean": 36.0, "F0semitoneFrom27.5Hz_sma3nz_stddevNorm": 0.07,
            "jitterLocal_sma3nz_amean": 0.012, "shimmerLocaldB_sma3nz_amean": 0.8}])
fake.Smile = Smile; sys.modules["opensmile"] = fake

NS = {"__name__": "notebook"}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(ROOT, "analysis", "voice_analysis.py")).read(), NS)
exec(open(os.path.join(ROOT, "analysis", "vision_analysis.py")).read(), NS)
