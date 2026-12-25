"""Live local webcam demo for FaceVitals Round 1 (HR) + Round 2 (SpO2 v3).

Serves a self-contained web UI on http://127.0.0.1:8765 using the browser's
getUserMedia webcam API (no external CDNs, no frames saved to disk, 100% local).

Usage:
    python scripts/live_camera_demo.py --repo-dir path/to/SPC-RRU --runs-root path/to/models
"""

import argparse
import base64
import json
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import scipy.signal as sps
import torch

WORK_ROOT = Path(os.environ.get("SPO2_WORK_ROOT", Path.cwd()))
REPO_DIR = Path(os.environ.get("SPC_RRU_DIR", WORK_ROOT / "SPC-RRU-main"))
RUNS_ROOT = Path(os.environ.get("SPO2_RUNS_ROOT", Path(__file__).resolve().parent.parent / "models"))
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from round2.train_spo2_v3 import FS as SPO2_FS
from round2.train_spo2_v3 import SCALE as SPO2_SCALE
from round2.train_spo2_v3 import T as SPO2_T
from round2.train_spo2_v3 import ZONES, SpO2Head, bandpass, pos, srgb_to_linear
from scripts.train_clinical_omniphys import (
    CANONICAL_FS,
    CANONICAL_WINDOW,
    bandpass_zero_phase,
    resample_1d_or_2d,
)
from src.classical.rppg_pos import POSAlgorithm
from src.models.omniphys import OmniPhysNet
from src.preprocessing.face_tracker import FacialROITracker

YUNET_PATH = REPO_DIR / "models" / "pretrained" / "face_detection_yunet_2023mar.onnx"
HOST, PORT = "127.0.0.1", 8765
AVAILABLE_SPO2_MODELS = [
    name
    for name in ("v3_full_mcddlcn_both", "v3_mcddlcn_pos_network", "v3_pos_both", "v3_pos_ratios")
    if (RUNS_ROOT / name).is_dir() and list((RUNS_ROOT / name).glob("*.pt"))
]


class LiveEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[INIT] Device: {self.device}", flush=True)

        # Tracker (YuNet 8-zone)
        self.tracker = FacialROITracker(
            detect_interval=5,
            yunet_model_path=str(YUNET_PATH) if YUNET_PATH.exists() else None,
        )

        # Load Round 1 HR model (5-fold v5.2 on GPU for snappy real-time latency)
        self.hr_models: List[OmniPhysNet] = []
        v52_paths = sorted((REPO_DIR / "models" / "checkpoints").glob("omniphys_v52_fold*.pt"))
        for p in v52_paths:
            self.hr_models.append(OmniPhysNet.from_pretrained(str(p), device=str(self.device)).eval())
        print(f"[INIT] Loaded Round 1 OmniPhysNet v5.2 ({len(self.hr_models)} folds)", flush=True)

        # Load all available Round 2 SpO2 v3 ensembles (tiny ~70 KB/file)
        self.spo2_ensembles: Dict[str, tuple[List[SpO2Head], int, str]] = {}
        for name in AVAILABLE_SPO2_MODELS:
            folder = RUNS_ROOT / name
            heads = []
            sources: List[str] = []
            for ck_p in sorted(folder.glob("spo2_*.pt")):
                ck = torch.load(str(ck_p), map_location=self.device, weights_only=True)
                sources = ck["sources"]
                net = SpO2Head(sources, ck["args"]["parts"]).to(self.device).eval()
                net.load_state_dict(ck["state"])
                heads.append(net)
            src_idx = sources.index("mcd") if "mcd" in sources else 0
            label = "mcd" if "mcd" in sources else (sources[0] if sources else "mcd")
            self.spo2_ensembles[name] = (heads, src_idx, label)
            print(f"[INIT] Loaded Round 2 SpO2 '{name}' ({len(heads)} heads, src={label})", flush=True)

        self.active_spo2 = AVAILABLE_SPO2_MODELS[0] if AVAILABLE_SPO2_MODELS else ""
        self.pos_alg = POSAlgorithm(fps=CANONICAL_FS, win_sec=1.6)
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.tracker.reset()
            self.times: deque[float] = deque(maxlen=600)
            self.zones: Dict[str, deque[np.ndarray]] = {z: deque(maxlen=600) for z in ZONES}
            self.last_infer_t = 0.0
            self.last_result = {
                "hr_omni": None,
                "hr_pos": None,
                "hr_conf": 0.0,
                "spo2": None,
                "spo2_scale": None,
                "waveform": [],
                "status": "Buffering camera frames (need ~10 s)...",
            }

    def set_spo2_model(self, name: str) -> bool:
        with self.lock:
            if name in self.spo2_ensembles:
                self.active_spo2 = name
                self.last_infer_t = 0.0
                return True
            return False

    def _compute_metrics(self, fs: float, zone_arrs: Dict[str, np.ndarray]) -> dict:
        n = zone_arrs["forehead"].shape[0]
        # Build raw [8, 3, n] tensor for Round 2 SpO2 v3 (exact match to load_traces)
        z = np.stack([zone_arrs[k] for k in ZONES]).transpose(0, 2, 1).astype(np.float64)
        bad = (z <= 1).any(1) | (z >= 250).any(1)
        t = np.arange(n)
        for i in range(8):
            good = ~bad[i]
            for c in range(3):
                z[i, c] = np.interp(t, t[good], z[i, c, good]) if good.sum() > 10 else 100.0

        lin = srgb_to_linear(z)
        dc = sps.sosfiltfilt(sps.butter(2, 0.3, fs=fs, output="sos"), lin, axis=-1)
        x_bp = bandpass(lin / np.maximum(dc, 1e-4) - 1.0, fs)
        anchor = bandpass(pos(np.median(x_bp, axis=0)), fs)

        # Classical POS heart rate
        fft_f = np.fft.rfftfreq(1024, d=1.0 / fs)
        mask = (fft_f >= 0.65) & (fft_f <= 3.2)
        psd = np.abs(np.fft.rfft(anchor * np.hanning(n), n=1024)) ** 2
        hr_pos = float(60.0 * fft_f[mask][int(np.argmax(psd[mask]))])

        # Round 2 SpO2 v3 inference (15-head ensemble)
        spo2_val: Optional[float] = None
        spo2_scale: Optional[float] = None
        m = int(n / fs * SPO2_FS)
        k_win = m // SPO2_T
        if k_win >= 1 and self.active_spo2 in self.spo2_ensembles:
            tn = np.arange(m) / SPO2_FS * fs
            f_res = lambda s: np.interp(tn, t[: len(s)], s)
            x15 = np.stack([[f_res(x_bp[i, c]) for c in range(3)] for i in range(8)])
            a15 = f_res(anchor)
            ok15 = np.stack([f_res(bad[i].astype(np.float64)) for i in range(8)])
            cut = lambda s: s[..., : k_win * SPO2_T].reshape(*s.shape[:-1], k_win, SPO2_T)
            X = np.moveaxis(cut(x15), 2, 0) * SPO2_SCALE
            ok = (cut(ok15).mean(-1) < 0.2).T.astype(np.float32)
            a_cut = cut(a15)
            a_norm = (a_cut - a_cut.mean(-1, keepdims=True)) / (a_cut.std(-1, keepdims=True) + 1e-8)

            if ok.sum() > 0:
                heads, src_idx, _ = self.spo2_ensembles[self.active_spo2]
                tx = torch.as_tensor(X, dtype=torch.float32, device=self.device)[None]
                tok = torch.as_tensor(ok, dtype=torch.float32, device=self.device)[None]
                ta = torch.as_tensor(a_norm, dtype=torch.float32, device=self.device)[None]
                tx = tx * tok[..., None, None]
                tsrc = torch.tensor([src_idx], dtype=torch.long, device=self.device)
                mus, bss = [], []
                with torch.no_grad():
                    for net in heads:
                        mu, lb, _ = net(tx, tok, ta, tsrc)
                        mus.append(float(mu.item()))
                        bss.append(float(np.exp(lb.item())))
                spo2_val = round(float(np.mean(mus)), 2)
                spo2_scale = round(float(np.mean(bss)), 2)

        # Round 1 OmniPhysNet v5.2 HR inference (last 10 s @ 30 Hz)
        hr_omni: Optional[float] = None
        hr_conf = 0.0
        wave_out = anchor[-min(n, int(round(fs * 8.0))):]
        if self.hr_models:
            zone_order = (
                "forehead", "left_forehead", "glabella", "right_forehead",
                "left_periocular", "right_periocular", "left_cheek",
            )
            sample30 = resample_1d_or_2d(zone_arrs["forehead"], src_fps=fs, dst_fps=CANONICAL_FS)
            if sample30.shape[0] >= CANONICAL_WINDOW:
                n30 = sample30.shape[0]
                c28 = np.zeros((28, n30), dtype=np.float32)
                for zi, zn in enumerate(zone_order):
                    rr = resample_1d_or_2d(zone_arrs[zn], src_fps=fs, dst_fps=CANONICAL_FS)
                    mc = np.mean(rr, axis=0, keepdims=True) + 1e-5
                    rb = bandpass_zero_phase((rr / mc) - 1.0)
                    rms = float(np.sqrt(np.mean(rb ** 2))) + 1e-6
                    rs = np.tanh((rb / rms) / 4.0) * 4.0
                    pr = self.pos_alg.extract_bvp(rr)
                    pb = bandpass_zero_phase(pr)
                    ps = np.tanh((pb / (float(np.std(pb)) + 1e-6)) / 4.0) * 4.0
                    off = zi * 4
                    c28[off : off + 3] = rs.T
                    c28[off + 3] = ps
                win = c28[:, -CANONICAL_WINDOW:]
                cond = np.array([25.0, 85.0, CANONICAL_FS, 30.0, 120.0, 80.0, 98.0, 0.0], dtype=np.float32)
                with torch.no_grad():
                    ens = OmniPhysNet.predict_ensemble_batch(
                        self.hr_models,
                        torch.from_numpy(win[None]).to(self.device),
                        torch.from_numpy(cond[None]).to(self.device),
                    )
                hr_omni = round(float(ens["hr"].item()), 1)
                hr_conf = round(float(ens["conf"].item()), 2)
                wv = ens["waveform"][0].cpu().numpy()
                wave_out = wv[-240:]

        # Downsample waveform to ~120 points for smooth canvas plot
        if len(wave_out) > 120:
            wave_out = np.interp(np.linspace(0, 1, 120), np.linspace(0, 1, len(wave_out)), wave_out)
        w_std = float(np.std(wave_out)) + 1e-6
        wave_list = [round(float((v - np.mean(wave_out)) / w_std), 3) for v in wave_out]

        return {
            "hr_omni": hr_omni,
            "hr_pos": round(hr_pos, 1),
            "hr_conf": hr_conf,
            "spo2": spo2_val,
            "spo2_scale": spo2_scale,
            "waveform": wave_list,
            "status": f"Live ({k_win}×10s windows @ {fs:.1f} fps)",
        }

    def process_frame(self, jpg_bytes: bytes) -> dict:
        arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"error": "bad frame"}
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        now = time.monotonic()

        with self.lock:
            res = self.tracker.track_and_extract(rgb)
            locked = bool(res["locked"])
            conf = float(res["confidence"])
            if locked:
                self.times.append(now)
                for z in ZONES:
                    self.zones[z].append(np.asarray(res["mean_rgb"][z], dtype=np.float32))

            n = len(self.times)
            dur = (self.times[-1] - self.times[0]) if n >= 2 else 0.0
            fs = float((n - 1) / dur) if dur > 1.0 else 0.0

            should_infer = locked and n >= 120 and dur >= 10.5 and 6.0 <= fs <= 60.0 and (now - self.last_infer_t >= 0.8)
            snapshot = None
            if should_infer:
                self.last_infer_t = now
                snapshot = {z: np.stack(list(self.zones[z]), axis=0) for z in ZONES}

            face_box = [int(v) for v in res["face_box"]]
            bboxes = {z: [int(v) for v in res["bboxes"][z]] for z in ZONES}
            cur_res = dict(self.last_result)

        if snapshot is not None:
            try:
                cur_res = self._compute_metrics(fs, snapshot)
                with self.lock:
                    self.last_result = cur_res
            except Exception as e:
                cur_res["status"] = f"Inference error: {e}"

        return {
            **cur_res,
            "locked": locked,
            "track_conf": round(conf, 2),
            "buffer_s": round(dur, 1),
            "fps": round(fs, 1),
            "face_box": face_box,
            "bboxes": bboxes,
            "active_spo2": self.active_spo2,
        }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>FaceVitals Live Camera Test — Local</title>
<style>
  :root { color-scheme: dark; --bg:#0b1220; --card:#111a2e; --border:#1f2d4a; --accent:#22d3ee; --ok:#34d399; --warn:#fbbf24; --muted:#94a3b8; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:#e2e8f0; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; padding:14px 20px; border-bottom:1px solid var(--border); background:#0d1628; }
  h1 { margin:0; font-size:18px; letter-spacing:0.2px; }
  .badge { font-size:12px; color:#0b1220; background:var(--warn); padding:4px 10px; border-radius:999px; font-weight:600; }
  main { display:grid; grid-template-columns: minmax(320px, 1.4fr) minmax(280px, 1fr); gap:18px; padding:18px 20px; max-width:1280px; margin:0 auto; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:14px; padding:14px; }
  .video-wrap { position:relative; width:100%; aspect-ratio:4/3; background:#020617; border-radius:10px; overflow:hidden; }
  video, #overlay { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; }
  #overlay { pointer-events:none; }
  .controls { display:flex; flex-wrap:wrap; gap:10px; margin-top:12px; align-items:center; }
  button, select { background:#182442; color:#e2e8f0; border:1px solid #2b3f6b; border-radius:8px; padding:8px 14px; font-size:14px; cursor:pointer; }
  button.primary { background:var(--accent); color:#04111d; border-color:var(--accent); font-weight:700; }
  button:hover { filter:brightness(1.1); }
  .grid { display:grid; grid-template-columns: 1fr 1fr; gap:12px; }
  .metric { background:#0c1426; border:1px solid var(--border); border-radius:10px; padding:14px; }
  .label { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.6px; }
  .val { font-size:38px; font-weight:700; margin-top:4px; line-height:1.1; }
  .sub { font-size:12px; color:var(--muted); margin-top:4px; }
  #wave { width:100%; height:150px; background:#0c1426; border:1px solid var(--border); border-radius:10px; display:block; margin-top:12px; }
  .status { font-size:13px; color:var(--muted); margin-top:10px; }
  .note { margin-top:12px; font-size:12px; color:#cbd5e1; line-height:1.45; background:#1a1b2e; border-left:3px solid var(--warn); padding:10px 12px; border-radius:6px; }
</style>
</head>
<body>
<header>
  <h1>FaceVitals Local Camera Test (Round 1 HR + Round 2 SpO₂ v3)</h1>
  <span class="badge">Research Prototype — Not a Medical Device</span>
</header>
<main>
  <section class="card">
    <div class="video-wrap">
      <video id="vid" autoplay playsinline muted></video>
      <canvas id="overlay"></canvas>
    </div>
    <div class="controls">
      <button id="btnToggle" class="primary">Start Camera</button>
      <button id="btnReset">Reset Buffer</button>
      <select id="modelSel" title="Round 2 SpO2 model"></select>
    </div>
    <div class="status" id="status">Camera off. Click "Start Camera" and hold still facing good light for ~10–15 seconds.</div>
  </section>

  <section class="card">
    <div class="grid">
      <div class="metric">
        <div class="label">Heart Rate (OmniPhys v5.2)</div>
        <div class="val" id="hrOmni" style="color:var(--ok)">--</div>
        <div class="sub" id="hrSub">POS fallback: -- BPM</div>
      </div>
      <div class="metric">
        <div class="label">SpO₂ (Experimental v3)</div>
        <div class="val" id="spo2Val" style="color:var(--accent)">--</div>
        <div class="sub" id="spo2Sub">Uncertainty: --</div>
      </div>
      <div class="metric">
        <div class="label">Face Lock / Track</div>
        <div class="val" id="lockVal" style="font-size:24px">--</div>
        <div class="sub" id="fpsSub">0.0 fps · 0.0 / 10s buffer</div>
      </div>
      <div class="metric">
        <div class="label">Active SpO₂ Model</div>
        <div class="val" id="modelVal" style="font-size:15px;word-break:break-word;margin-top:8px">--</div>
        <div class="sub">15-head ensemble (5×3)</div>
      </div>
    </div>
    <canvas id="wave" width="600" height="150"></canvas>
    <div class="note">
      <strong>Honest note:</strong> Round 2 SpO₂ v3 weights stay local and are research-only. On our held-out MCD+DLCN evaluation, SpO₂ skill was <code>-0.037</code> vs. predicting the median (<code>r = +0.139</code> to <code>+0.176</code>) — do <strong>not</strong> use readings for medical decisions. Heart rate (Round 1 <code>OmniPhysNet v5.2</code>) is the stronger signal; sit still under steady lighting for ~15 s.
    </div>
  </section>
</main>
<script>
const MODELS = __MODELS_JSON__;
const sel = document.getElementById('modelSel');
MODELS.forEach(m => { const o = document.createElement('option'); o.value = m; o.textContent = m; sel.appendChild(o); });
document.getElementById('modelVal').textContent = MODELS[0] || 'none';

const vid = document.getElementById('vid');
const overlay = document.getElementById('overlay');
const octx = overlay.getContext('2d');
const waveCanvas = document.getElementById('wave');
const wctx = waveCanvas.getContext('2d');
const cap = document.createElement('canvas');
const cctx = cap.getContext('2d');

let stream = null, running = false, inflight = false, timer = null;
const colors = {
  forehead:'#34d399', left_forehead:'#22c55e', right_forehead:'#22c55e',
  glabella:'#fbbf24', left_periocular:'#f472b6', right_periocular:'#f472b6',
  left_cheek:'#38bdf8', right_cheek:'#38bdf8'
};

function drawWave(arr) {
  const W = waveCanvas.width, H = waveCanvas.height;
  wctx.clearRect(0, 0, W, H);
  wctx.strokeStyle = '#1f2d4a'; wctx.beginPath(); wctx.moveTo(0, H/2); wctx.lineTo(W, H/2); wctx.stroke();
  if (!arr || arr.length < 2) return;
  wctx.strokeStyle = '#34d399'; wctx.lineWidth = 2.2; wctx.beginPath();
  arr.forEach((v, i) => {
    const x = i / (arr.length - 1) * W;
    const y = H/2 - Math.max(-3, Math.min(3, v)) * (H * 0.14);
    i === 0 ? wctx.moveTo(x, y) : wctx.lineTo(x, y);
  });
  wctx.stroke();
}

function drawBoxes(data, cw, ch) {
  if (overlay.width !== cw || overlay.height !== ch) { overlay.width = cw; overlay.height = ch; }
  octx.clearRect(0, 0, cw, ch);
  if (data.face_box && data.face_box[2] > 0) {
    const [x, y, w, h] = data.face_box;
    octx.strokeStyle = '#22d3ee'; octx.lineWidth = 2.5;
    octx.strokeRect(x, y, w, h);
  }
  if (data.bboxes) {
    octx.lineWidth = 1.6;
    for (const [k, b] of Object.entries(data.bboxes)) {
      if (b && b[2] > 0) { octx.strokeStyle = colors[k] || '#fff'; octx.strokeRect(b[0], b[1], b[2], b[3]); }
    }
  }
}

async function sendFrame() {
  if (!running || inflight || vid.readyState < 2) return;
  inflight = true;
  const cw = 480, ch = Math.round(vid.videoHeight / Math.max(1, vid.videoWidth) * cw) || 360;
  cap.width = cw; cap.height = ch;
  cctx.drawImage(vid, 0, 0, cw, ch);
  try {
    const blob = await new Promise(res => cap.toBlob(res, 'image/jpeg', 0.78));
    const resp = await fetch('/frame', { method:'POST', body: blob, headers:{'Content-Type':'image/jpeg'} });
    const d = await resp.json();
    drawBoxes(d, cw, ch);
    drawWave(d.waveform);
    document.getElementById('hrOmni').textContent = d.hr_omni != null ? d.hr_omni.toFixed(1) + ' BPM' : '--';
    document.getElementById('hrSub').textContent = `POS fallback: ${d.hr_pos != null ? d.hr_pos.toFixed(1) : '--'} BPM · conf ${d.hr_conf ?? 0}`;
    document.getElementById('spo2Val').textContent = d.spo2 != null ? d.spo2.toFixed(1) + '%' : '--';
    document.getElementById('spo2Sub').textContent = d.spo2_scale != null ? `Uncertainty scale: ±${d.spo2_scale.toFixed(2)}%` : 'Need ~10 s buffer';
    document.getElementById('lockVal').textContent = d.locked ? `LOCKED (${d.track_conf})` : 'NO FACE';
    document.getElementById('lockVal').style.color = d.locked ? '#34d399' : '#fbbf24';
    document.getElementById('fpsSub').textContent = `${(d.fps||0).toFixed(1)} fps · ${(d.buffer_s||0).toFixed(1)}s buffer`;
    document.getElementById('status').textContent = d.status || '';
  } catch (e) {
    document.getElementById('status').textContent = 'Server error: ' + e;
  } finally {
    inflight = false;
  }
}

document.getElementById('btnToggle').onclick = async () => {
  const btn = document.getElementById('btnToggle');
  if (running) {
    running = false; clearInterval(timer);
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    octx.clearRect(0, 0, overlay.width, overlay.height);
    btn.textContent = 'Start Camera';
    document.getElementById('status').textContent = 'Camera stopped.';
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: {ideal: 640}, height: {ideal: 480}, facingMode: 'user' }, audio: false });
    vid.srcObject = stream;
    running = true;
    btn.textContent = 'Stop Camera';
    timer = setInterval(sendFrame, 75); // ~13 fps
  } catch (e) {
    document.getElementById('status').textContent = 'Camera permission denied/unavailable: ' + e;
  }
};

document.getElementById('btnReset').onclick = async () => {
  await fetch('/reset', { method:'POST' });
  drawWave([]);
  document.getElementById('hrOmni').textContent = '--';
  document.getElementById('spo2Val').textContent = '--';
};

sel.onchange = async () => {
  await fetch('/model', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ model: sel.value }) });
  document.getElementById('modelVal').textContent = sel.value;
};
</script>
</body>
</html>
"""


ENGINE: Optional[LiveEngine] = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # Keep terminal clean

    def _send_json(self, obj: dict, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = HTML_PAGE.replace("__MODELS_JSON__", json.dumps(AVAILABLE_SPO2_MODELS)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        if self.path == "/health":
            self._send_json({"ok": True, "models": AVAILABLE_SPO2_MODELS})
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b""
        assert ENGINE is not None
        if self.path == "/frame":
            self._send_json(ENGINE.process_frame(body))
        elif self.path == "/reset":
            ENGINE.reset()
            self._send_json({"ok": True})
        elif self.path == "/model":
            try:
                name = json.loads(body.decode("utf-8")).get("model", "")
            except Exception:
                name = ""
            ok = ENGINE.set_spo2_model(name)
            self._send_json({"ok": ok, "active": ENGINE.active_spo2})
        else:
            self.send_response(404)
            self.end_headers()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", default=str(REPO_DIR), help="Path to SPC-RRU repository")
    ap.add_argument("--runs-root", default=str(RUNS_ROOT), help="Directory containing trained model folders")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    REPO_DIR = Path(args.repo_dir)
    RUNS_ROOT = Path(args.runs_root)
    YUNET_PATH = REPO_DIR / "models" / "pretrained" / "face_detection_yunet_2023mar.onnx"
    HOST, PORT = args.host, args.port
    ENGINE = LiveEngine()
    print(f"[READY] Open http://{HOST}:{PORT} in your browser (Ctrl+C to stop).", flush=True)
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[STOPPED]")
