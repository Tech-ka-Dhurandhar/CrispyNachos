"""Round 2 SpO2 head (final candidate): pooled pulse ratios + small AC trace network.

Heart rate is never touched here. The Round 1 waveform enters only as an anchor.

Labels CSV (one row per cached .npz):
  file       path to the .npz (must hold the raw, un-bandpassed zone_* traces and fps)
  subject    person id: every row of one person stays in one fold
  session    recordings filmed at the same moment (3 MCD cameras) share one session id
  source     clinical | mcd | ...   each source gets its own median
  spo2       measured value. Leave EMPTY if unknown: the caches store 98.0 for missing labels
  condition  clean | C1 | C4 | C5 | C7 ...  (degraded copies of the same session)
  anchor     optional .npy with the out-of-fold Round 1 waveform at the video's frame rate
Do not list the locked test recordings. Keep this file and all outputs out of git.

Train:  python round2/train_spo2_v3.py --labels labels.csv --out round2/runs/v3
Ablate: add --parts ratios | network, --agree 0, --wave 0
Test:   python round2/train_spo2_v3.py --labels locked.csv --apply round2/runs/v3      (once, at the end)
Check:  python round2/train_spo2_v3.py --selftest
"""
import argparse, csv, json, os, sys, tempfile, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt

ZONES = ["forehead", "left_forehead", "glabella", "right_forehead",
         "left_periocular", "right_periocular", "left_cheek", "right_cheek"]
FS, WIN = 15, 10                    # Hz, seconds
T = FS * WIN
SCALE = 200.0                       # brings a 0.5% pulse to about 1


# ---------------------------------------------------------------- data
def srgb_to_linear(v):
    v = np.clip(v / 255.0, 0, 1)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def bandpass(x, fs, lo=0.65, hi=3.2):
    return sosfiltfilt(butter(3, [lo, min(hi, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x, axis=-1)


def pos(rgb_n):
    """POS projection of [3,T] normalised RGB."""
    a, b = rgb_n[1] - rgb_n[2], rgb_n[1] + rgb_n[2] - 2 * rgb_n[0]
    return a + a.std() / (b.std() + 1e-9) * b


def load_traces(path, anchor_path=None):
    """-> x [K,8,3,T] pulse traces, ok [K,8] zone validity, a [K,T] anchor, ppg [K,T] or None"""
    d = np.load(path, allow_pickle=False)
    fs = float(d["fps"])
    z = np.stack([d["zone_" + k] for k in ZONES]).transpose(0, 2, 1).astype(float)      # [8,3,n]
    n = z.shape[-1]
    bad = (z <= 1).any(1) | (z >= 250).any(1)                       # lost zone (stored as 0) or clipped
    frac_bad = np.zeros((8, n))
    t = np.arange(n)
    for i in range(8):
        good = ~bad[i]
        frac_bad[i] = bad[i]
        for c in range(3):
            z[i, c] = np.interp(t, t[good], z[i, c, good]) if good.sum() > 10 else 100.0
    lin = srgb_to_linear(z)
    dc = sosfiltfilt(butter(2, 0.3, fs=fs, output="sos"), lin, axis=-1)
    x = bandpass(lin / np.maximum(dc, 1e-4) - 1, fs)
    if anchor_path:
        a = bandpass(np.load(anchor_path).astype(float)[:n], fs)
    else:                                                           # fallback only: use the Round 1 waveform
        a = bandpass(pos(np.median(x, 0)), fs)
    w = d["ppg_wave"].astype(float)[:n] if "ppg_wave" in d.files else None
    m = int(n / fs * FS)
    tn = np.arange(m) / FS * fs
    f = lambda s: np.interp(tn, t[:len(s)], s)
    x = np.stack([[f(x[i, c]) for c in range(3)] for i in range(8)])
    a, K = f(a), m // T
    if K == 0:
        return None
    cut = lambda s: s[..., :K * T].reshape(*s.shape[:-1], K, T)
    X = np.moveaxis(cut(x), 2, 0) * SCALE                           # [K,8,3,T]
    ok = np.stack([f(frac_bad[i]) for i in range(8)])
    ok = (cut(ok).mean(-1) < 0.2).T
    norm = lambda s: (s - s.mean(-1, keepdims=True)) / (s.std(-1, keepdims=True) + 1e-8)
    ppg = norm(cut(f(bandpass(w, fs)))) if w is not None else None
    return dict(x=X.astype(np.float32), ok=ok.astype(np.float32), a=norm(cut(a)).astype(np.float32),
                ppg=None if ppg is None else ppg.astype(np.float32))


# ---------------------------------------------------------------- model
class SpO2Head(nn.Module):
    """About 14k parameters. Input: K windows of 8 zones; output: one value per recording."""

    def __init__(self, sources, parts="both", p=0.1):
        super().__init__(); self.parts = parts
        self.register_buffer("median", torch.full((len(sources),), 98.0))
        self.zone_w = nn.Sequential(nn.Linear(3, 8), nn.GELU(), nn.Linear(8, 1))
        self.c1 = nn.Sequential(nn.Conv1d(4, 24, 7, stride=2, padding=3), nn.BatchNorm1d(24), nn.GELU())
        self.c2 = nn.Sequential(nn.Conv1d(24, 32, 7, stride=2, padding=3), nn.BatchNorm1d(32), nn.GELU(),
                                nn.Conv1d(32, 32, 7, stride=2, padding=3), nn.BatchNorm1d(32), nn.GELU())
        self.wave = nn.Conv1d(24, 1, 5, padding=2)                  # training only: pulse waveform
        self.mu = nn.Sequential(nn.Linear(35, 16), nn.GELU(), nn.Dropout(p), nn.Linear(16, 1))
        self.logb = nn.Sequential(nn.Linear(35, 8), nn.GELU(), nn.Linear(8, 1))
        nn.init.zeros_(self.mu[-1].weight); nn.init.zeros_(self.mu[-1].bias)

    @staticmethod
    def slopes(x, a):
        a = a[:, None, None] - a.mean(-1)[:, None, None, None]
        x = x - x.mean(-1, keepdim=True)
        den = (a * a).sum(-1) + 1e-6
        b = (x * a).sum(-1) / den
        return b, (b * b * den / ((x * x).sum(-1) + 1e-6)).clamp(0, 1)

    def ratios(self, b, w):
        """b [N,M,3] slopes, w [N,M] weights. Pool numerator and denominator first, divide last."""
        R, G, B = b.unbind(-1)
        eps = 0.02 * (b * b).mean((1, 2)) + 1e-6
        q = lambda u, v: (w * u * v).sum(1) / ((w * v * v).sum(1) + eps)
        return torch.stack([(q(R, B).clamp(0, 2.5) - .5) * 4, (q(R, G).clamp(0, 2.5) - .5) * 4,
                            (2 * q(B - R, G - R).clamp(-1, 2) - .5) * 4], 1)

    def forward(self, x, ok, a, src):
        N, K, Z, _, L = x.shape
        x1, a1 = x.reshape(-1, Z, 3, L), a.reshape(-1, L)
        b, r2 = self.slopes(x1, a1)
        s = self.zone_w(r2).reshape(N, -1).masked_fill(ok.reshape(N, -1) < .5, -1e4)
        w = F.softmax(s, -1)
        h1 = self.c1(torch.cat([x1, a1[:, None, None].expand(-1, Z, 1, L)], 2).reshape(-1, 4, L))
        h = self.c2(h1).mean(-1).reshape(N, K * Z, 32)
        q, g = self.ratios(b.reshape(N, -1, 3), w), (w[..., None] * h).sum(1)
        f = torch.cat([q * (self.parts != "network"), g * (self.parts != "ratios")], 1)
        mu = self.median[src] + self.mu(f).squeeze(1)
        wave = self.wave(h1).reshape(N, K, Z, -1).mean(2)           # [N,K,L/2]
        return mu, self.logb(f.detach()).squeeze(1).clamp(-2, 2), wave


def wave_loss(p, y, max_lag=4):
    """1 - best Pearson r over +-0.5 s, because the finger pulse arrives later than the face pulse."""
    y = F.interpolate(y, size=p.shape[-1], mode="linear", align_corners=False)
    n = lambda s: (s - s.mean(-1, keepdim=True)) / (s.std(-1, keepdim=True) + 1e-6)
    L = p.shape[-1]
    r = [(n(p[..., max(0, k):L + min(0, k)]) * n(y[..., max(0, -k):L - max(0, k)])).mean(-1)
         for k in range(-max_lag, max_lag + 1)]
    return 1 - torch.stack(r).max(0)[0].mean()


# ---------------------------------------------------------------- training
class Sessions:
    """Groups synchronised cameras and conditions so agreement between them can be trained."""

    def __init__(self, rows, data):
        self.g = {}
        for i, r in enumerate(rows):
            self.g.setdefault(r["session"], []).append(i)
        self.keys, self.rows, self.data = list(self.g), rows, data

    def batch(self, keys, K, rng, views=2):
        out = []
        for k in keys:
            ids = self.g[k]
            for i in rng.choice(ids, views, replace=len(ids) < views):
                d = self.data[i]; n = len(d["x"])
                j = rng.choice(n, K, replace=n < K)
                x, ok, a = d["x"][j].copy(), d["ok"][j].copy(), d["a"][j].copy()
                p = d["ppg"][j].copy() if d["ppg"] is not None else np.zeros_like(a)
                if rng.random() < .5:                               # time reversal keeps AC/DC intact
                    x, a, p = x[..., ::-1].copy(), a[..., ::-1].copy(), p[..., ::-1].copy()
                if rng.random() < .3:                               # C7: lower face hidden
                    ok[:, 6:] = 0
                drop = rng.random(ok.shape) < .1
                if (ok * ~drop).sum() > 0:
                    ok = ok * ~drop
                if rng.random() < .5:                               # C1/C5: sensor and codec noise, all channels
                    s = rng.uniform(.1, .6)
                    x += (s * bandpass(rng.normal(size=x.shape), FS)).astype(np.float32)
                x[ok < .5] = 0
                out.append((x, ok.astype(np.float32), a, p, d["ppg"] is not None, d["src"], d["y"]))
        c = lambda i, t=torch.float32: torch.as_tensor(np.stack([o[i] for o in out]), dtype=t)
        return c(0), c(1), c(2), c(3), c(4, torch.bool), c(5, torch.long), c(6)


@torch.no_grad()
def predict(net, data, ids, dev, r_gain=1.0):
    net.eval(); mu, b = [], []
    for i in ids:
        d = data[i]; f = lambda k: torch.as_tensor(d[k], device=dev)[None]
        x = f("x") * f("ok")[..., None, None]
        x[:, :, :, 0] *= r_gain
        m, lb, _ = net(x, f("ok"), f("a"), torch.tensor([d["src"]], device=dev))
        mu.append(m.item()); b.append(np.exp(lb.item()))
    return np.array(mu), np.array(b)


def fit(rows, data, tr, va, sources, a, seed, dev):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = SpO2Head(sources, a.parts).to(dev)
    for s in range(len(sources)):
        y = [data[i]["y"] for i in tr if data[i]["src"] == s and rows[i]["condition"] == "clean"]
        if y: net.median[s] = float(np.median(y))
    S = Sessions([rows[i] for i in tr], [data[i] for i in tr])
    bs = min(32, max(2, len(S.keys) // 4))
    ks = np.array([S.data[S.g[k][0]]["src"] for k in S.keys]); cnt = np.bincount(ks)
    pk = 1 / np.sqrt(cnt[ks]); pk /= pk.sum()                       # a small source (clinical) is not drowned by MCD
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=a.steps)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    for step in range(a.steps):
        net.train()
        x, ok, an, p, has, src, y = [v.to(dev) for v in S.batch(rng.choice(S.keys, bs, replace=False, p=pk), a.windows, rng)]
        mu, lb, wv = net(x, ok, an, src)
        loss = F.smooth_l1_loss(mu, y, beta=.5)
        loss = loss + .1 * ((mu.detach() - y).abs() / lb.exp() + lb).mean()     # uncertainty cannot move the value
        loss = loss + a.agree * mu.reshape(-1, 2).var(1).mean()
        if a.wave and has.any(): loss = loss + a.wave * wave_loss(wv[has], p[has])
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        for k, v in net.state_dict().items():
            ema[k] = ema[k] * .98 + v * .02 if v.is_floating_point() else v.clone()
    net.load_state_dict(ema)                                        # last step, no peeking at the validation fold
    return net


# ---------------------------------------------------------------- evaluation
def pulse_rate(a):
    s = np.abs(np.fft.rfft(a, 1024, axis=-1)) ** 2
    f = np.fft.rfftfreq(1024, 1 / FS); m = (f > .65) & (f < 3.2)
    return 60 * f[m][s.mean(0)[m].argmax()]


def boot(fn, subj, n=2000, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(subj); ix = {s: np.flatnonzero(subj == s) for s in u}
    v = [fn(np.concatenate([ix[s] for s in rng.choice(u, len(u))])) for _ in range(n)]
    return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]


def fit_shrink_k(y, pred, med):
    """Choose k in [0, 1] (step 0.05) minimizing MAE of median + k * (pred - median)."""
    diff = pred - med
    best_k, best_mae = 0.0, float("inf")
    for k in np.round(np.arange(0.0, 1.001, 0.05), 2):
        mae_k = float(np.abs(med + k * diff - y).mean())
        if mae_k < best_mae - 1e-12:
            best_k, best_mae = float(k), mae_k
    return best_k


def report(rows, y, pred, med, hr, probe, final=None, k_folds=None, k_all=None):
    subj = np.array([r["subject"] for r in rows]); cond = np.array([r["condition"] for r in rows])
    src = np.array([r["source"] for r in rows]); sess = np.array([r["session"] for r in rows])
    skill = lambda p, i: 1 - np.abs(p[i] - y[i]).mean() / max(np.abs(med[i] - y[i]).mean(), 1e-9)
    out = {}
    for s in [None, *np.unique(src)]:
        i0 = np.flatnonzero((cond == "clean") & ((src == s) if s else True))
        if len(i0) == 0: continue
        sk = lambda p: (round(float(skill(p, i0)), 3), boot(lambda j: skill(p, i0[j]), subj[i0]))
        r = np.corrcoef(pred[i0], y[i0])[0, 1] if pred[i0].std() > 1e-6 else 0.0
        entry = dict(n=len(i0), subjects=len(np.unique(subj[i0])), mae=round(float(np.abs(pred[i0] - y[i0]).mean()), 3),
            mae_median=round(float(np.abs(med[i0] - y[i0]).mean()), 3), rmse=round(float(np.sqrt(((pred[i0] - y[i0]) ** 2).mean())), 3),
            r=round(float(r), 3), skill=sk(pred), skill_pulse_rate_only=sk(hr))
        if final is not None:
            entry["final_mae"] = round(float(np.abs(final[i0] - y[i0]).mean()), 3)
            entry["final_skill"] = sk(final)
        out[s or "pooled"] = entry
    if k_folds is not None:
        out["fallback_k_folds"] = [round(float(v), 2) for v in k_folds]
    if k_all is not None:
        out["fallback_k_all"] = round(float(k_all), 2)
    clean = {}
    for i in np.flatnonzero(cond == "clean"): clean.setdefault(sess[i], []).append(np.abs(pred[i] - y[i]))
    for c in np.unique(cond[cond != "clean"]):
        i = np.array([j for j in np.flatnonzero(cond == c) if sess[j] in clean])
        if len(i) == 0: continue
        d = np.abs(pred[i] - y[i]) - np.array([np.mean(clean[sess[j]]) for j in i]); ci = boot(lambda j: d[j].mean(), subj[i])
        out["condition " + c] = dict(n=len(i), added_error=round(float(d.mean()), 3), ci=ci, passes_0p2=ci[1] < .2)
    out["probe: red pulse +20% moves SpO2 by"] = round(float(np.mean(probe)), 3)
    return out


def load_rows(a, sources=None):
    rows = [r for r in csv.DictReader(open(a.labels)) if r["spo2"].strip()]
    base = os.path.dirname(os.path.abspath(a.labels)); keep, data = [], []
    sources = sources or sorted({r["source"] for r in rows})
    for r in rows:
        r["condition"] = r.get("condition") or "clean"
        d = load_traces(os.path.join(base, r["file"]), os.path.join(base, r["anchor"]) if r.get("anchor") else None)
        if d is None or d["ok"].sum() == 0: continue
        d.update(y=float(r["spo2"]), src=sources.index(r["source"])); keep.append(r); data.append(d)
    return keep, data, sources, np.array([d["y"] for d in data])


def apply(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cks = [torch.load(os.path.join(a.apply, f), map_location=dev) for f in sorted(os.listdir(a.apply)) if f.endswith(".pt")]
    rows, data, sources, y = load_rows(a, cks[0]["sources"]); P, M, R = [], [], []
    for c in cks:
        n = SpO2Head(sources, c["args"]["parts"]).to(dev); n.load_state_dict(c["state"])
        P.append(predict(n, data, range(len(data)), dev)[0]); R.append(predict(n, data, range(len(data)), dev, 1.2)[0])
        M.append([n.median[d["src"]].item() for d in data])
    p, m = np.mean(P, 0), np.mean(M, 0)
    k_path = os.path.join(a.apply, "shrink_k.json")
    if os.path.exists(k_path):
        k_all = float(json.load(open(k_path))["k"])
    else:
        k_all = 1.0
    final = m + k_all * (p - m)
    res = report(rows, y, p, m, m, np.mean(R, 0) - p, final=final, k_all=k_all); print(json.dumps(res, indent=1)); return res


def main(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows, data, sources, y = load_rows(a); subj = np.array([r["subject"] for r in rows])
    for s in sources:
        v = y[[r["source"] == s for r in rows]]
        print(f"{s}: {len(v)} recordings, {np.mean(v == 98):.0%} exactly 98.0" + ("  <- check for filled-in labels" if np.mean(v == 98) > .4 else ""))
    rng = np.random.default_rng(2027); u = rng.permutation(np.unique(subj)); fold = {s: k % 5 for k, s in enumerate(u)}
    f = np.array([fold[s] for s in subj]); clean = np.array([r["condition"] == "clean" for r in rows]); srcs = np.array([d["src"] for d in data])
    bpm = np.array([pulse_rate(d["a"]) for d in data])
    pred, unc, med, hr, probe = (np.zeros(len(rows)) for _ in range(5)); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    for k in range(5):
        tr, va = np.flatnonzero(f != k), np.flatnonzero(f == k)
        nets = [fit(rows, data, tr, va, sources, a, 10 * s + k, dev) for s in range(a.seeds)]
        ps = [predict(n, data, va, dev) for n in nets]
        pred[va] = np.mean([p[0] for p in ps], 0); unc[va] = np.mean([p[1] for p in ps], 0)
        probe[va] = np.mean([predict(n, data, va, dev, 1.2)[0] for n in nets], 0) - pred[va]
        m = nets[0].median.cpu().numpy(); med[va] = m[srcs[va]]
        t = tr[clean[tr]]; q = np.polyfit(bpm[t] - 75, y[t] - m[srcs[t]], 1); hr[va] = med[va] + np.polyval(q, bpm[va] - 75)
        for s, n in enumerate(nets):
            torch.save(dict(state=n.state_dict(), sources=sources, args=vars(a)), f"{a.out}/spo2_fold{k}_seed{s}.pt")
        print(f"fold {k} done, {time.time() - t0:.0f} s", flush=True)
    # Safe nested OOF fallback: final = median + k * (model - median), k in [0, 1] step 0.05
    final = np.zeros_like(pred); k_folds = []
    for k in range(5):
        tr_oof = np.flatnonzero((f != k) & clean)
        va_oof = np.flatnonzero(f == k)
        kf = fit_shrink_k(y[tr_oof], pred[tr_oof], med[tr_oof]) if len(tr_oof) else 0.0
        k_folds.append(kf)
        final[va_oof] = med[va_oof] + kf * (pred[va_oof] - med[va_oof])
    k_all = fit_shrink_k(y[clean], pred[clean], med[clean]) if clean.any() else 0.0
    json.dump({"k": k_all, "k_folds": k_folds}, open(f"{a.out}/shrink_k.json", "w"), indent=1)
    res = report(rows, y, pred, med, hr, probe, final=final, k_folds=k_folds, k_all=k_all)
    res["parameters per head"] = sum(p.numel() for p in nets[0].parameters())
    json.dump(res, open(f"{a.out}/report.json", "w"), indent=1)
    with open(f"{a.out}/oof_predictions.csv", "w", newline="") as h:       # stays local: one row per recording
        w = csv.writer(h); w.writerow(["row", "fold", "condition", "spo2", "pred", "final", "scale", "median", "pulse_rate_only"])
        w.writerows([i, f[i], rows[i]["condition"], y[i], round(pred[i], 3), round(final[i], 3), round(unc[i], 3), med[i], round(hr[i], 3)] for i in range(len(rows)))
    print(json.dumps(res, indent=1)); return res


# ---------------------------------------------------------------- self-test on made-up recordings
def make_selftest(folder, n=150, noise=.0025, motion=.002, signal=True, seed=0):
    rng = np.random.default_rng(seed); fs = 30; L = 30 * fs; t = np.arange(L) / fs; rows = []
    for i in range(n):
        y = 99. - min(rng.geometric(.5) - 1, 13)
        ror = (110 - (y if signal else 97.)) / 25 + rng.normal(0, .04)
        f0 = rng.uniform(.9, 2.); pul = np.sin(6.283 * f0 * t) + .35 * np.sin(12.566 * f0 * t + .6)
        for c in range(3):
            m = bandpass(rng.normal(size=L), fs); m /= m.std(); base = np.array([150, 110, 95]) * rng.uniform(.8, 1.2, 3); arr = {}
            for z in ZONES:
                ab = rng.uniform(.002, .005); amp = np.array([ab * ror, ab * rng.uniform(1.3, 1.6), ab])
                lin = 1 + amp[:, None] * pul + motion * rng.uniform(.5, 1.5) * (1 + rng.normal(0, .12, 3))[:, None] * m
                lin = lin + noise * bandpass(rng.normal(size=(3, L)), fs) / .4
                arr["zone_" + z] = (base[:, None] * lin ** (1 / 2.2)).T.astype(np.float32)
            np.savez(f"{folder}/r{i}_{c}.npz", fps=np.float32(fs), ppg_wave=np.roll(pul, 6).astype(np.float32), **arr)
            rows.append([f"r{i}_{c}.npz", f"p{i}", f"s{i}", "mcd", y, "clean", ""])
    with open(f"{folder}/labels.csv", "w", newline="") as h:
        w = csv.writer(h); w.writerow("file subject session source spo2 condition anchor".split()); w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels"); ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "spo2_v3")); ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--windows", type=int, default=3); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--agree", type=float, default=.3); ap.add_argument("--wave", type=float, default=.1)
    ap.add_argument("--parts", default="both", choices=["both", "ratios", "network"]); ap.add_argument("--apply")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        a.seeds, a.steps = 1, min(a.steps, 200); torch.set_num_threads(max(1, os.cpu_count() // 2))
        for sig in (True, False):
            with tempfile.TemporaryDirectory() as d:
                print(f"\n=== {'SpO2 signal present' if sig else 'NO SpO2 signal: skill must not be above 0'} ===")
                make_selftest(d, signal=sig); a.labels, a.out = f"{d}/labels.csv", f"{d}/out"; main(a)
    elif not a.labels: sys.exit("give --labels labels.csv, or --selftest")
    elif a.apply: apply(a)
    else: main(a)
