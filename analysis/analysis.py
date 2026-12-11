import re, json, sys, math
import pandas as pd, numpy as np

LOG = "logs"  # flight-log folder from the code repository

def load_teensy(name):
    hdr = None; rows = []
    for line in open(f"{LOG}\\{name}", encoding="utf-8", errors="replace"):
        m = re.search(r"#csv (.*)", line)
        if m: hdr = m.group(1).strip().split(","); continue
        m = re.search(r"\$(.*)", line)
        if m and hdr:
            v = m.group(1).strip().split(",")
            if len(v) == len(hdr): rows.append(v)
    df = pd.DataFrame(rows, columns=hdr)
    for c in df.columns:
        if c not in ("mode", "alt"): df[c] = pd.to_numeric(df[c], errors="coerce")
    df["t"] = (df.t_ms - df.t_ms.iloc[0]) / 1000.0
    return df

def load_esp(name):
    df = pd.read_csv(f"{LOG}\\{name}")
    for c in df.columns:
        if c not in ("mode", "alt"): df[c] = pd.to_numeric(df[c], errors="coerce")
    df["t"] = (df.t_ms - df.t_ms.iloc[0]) / 1000.0
    return df

def segments(df):
    """contiguous runs where alt != '-' (one flight each)"""
    air = df.alt.astype(str).ne("-")
    seg = (air != air.shift()).cumsum()
    out = []
    for k, g in df[air].groupby(seg[air]):
        if len(g) > 20: out.append(g.copy())
    return out

def step_metrics(g, target):
    """altitude step: from lift-off (first HOLD row) """
    hold = g[g.alt == "HOLD"]
    if hold.empty: return {}
    t0 = hold.t.iloc[0]; h = hold.h.values; t = hold.t.values - t0
    h0 = h[0]
    span = target - h0
    r10 = t[np.argmax(h >= h0 + 0.1 * span)] if (h >= h0 + 0.1 * span).any() else np.nan
    r90 = t[np.argmax(h >= h0 + 0.9 * span)] if (h >= h0 + 0.9 * span).any() else np.nan
    peak = h.max()
    os_pct = max(0.0, (peak - target) / span * 100) if span > 0.05 else max(0.0, (peak - target) * 100)  # cm if tiny span
    band = 0.05  # 5 cm band
    outside = np.where(np.abs(h - target) > band)[0]
    ts = t[outside[-1] + 1] if len(outside) and outside[-1] + 1 < len(t) else (0.0 if not len(outside) else np.nan)
    # steady state: last 60% of hold before landing
    n = len(h); ss = h[int(n * 0.4):]
    return dict(h_liftoff=round(float(h0), 3), rise_10_90_s=round(float(r90 - r10), 2) if not np.isnan(r10) and not np.isnan(r90) else None,
                peak_m=round(float(peak), 3), overshoot_pct=round(float(os_pct), 1), settle_5cm_s=round(float(ts), 2) if not np.isnan(ts) else None,
                hold_s=round(float(t[-1]), 2), ss_mean=round(float(ss.mean()), 3), ss_err_cm=round(float((ss.mean() - target) * 100), 1),
                ss_std_cm=round(float(ss.std() * 100), 1), ss_rms_cm=round(float(np.sqrt(np.mean((ss - target) ** 2)) * 100), 1))

def att_metrics(g):
    hold = g[g.alt == "HOLD"]
    n = len(hold); s = hold.iloc[int(n * 0.2):]
    r = dict(roll_mean=s.roll.mean(), roll_std=s.roll.std(), pitch_mean=s.pitch.mean(), pitch_std=s.pitch.std(),
             max_abs_tilt=max(s.roll.abs().max(), s.pitch.abs().max()), att_max_dev=max((s.roll - s.roll.mean()).abs().max(), (s.pitch - s.pitch.mean()).abs().max()),
             yaw_range=s.yaw.max() - s.yaw.min(), yaw_std=s.yaw.std(), base_mean=s.base.mean(),
             m=[s[c].mean() for c in ("m1", "m2", "m3", "m4")], i=[s[c].mean() for c in ("i_r", "i_p", "i_y")], n=len(s))
    if "vx" in s:
        r.update(vx_mean=s.vx.mean(), vx_std=s.vx.std(), vy_mean=s.vy.mean(), vy_std=s.vy.std())
    if "posX" in s:
        r.update(pos_end=(s.posX.iloc[-1], s.posY.iloc[-1]), pos_max=float(np.hypot(s.posX, s.posY).max()))
    elif "pos_x" in s:
        r.update(pos_end=(s.pos_x.iloc[-1], s.pos_y.iloc[-1]), pos_max=float(np.hypot(s.pos_x, s.pos_y).max()))
    return {k: (round(v, 3) if isinstance(v, float) else ([round(x, 2) for x in v] if isinstance(v, (list, tuple)) else v)) for k, v in r.items()}

def flow_drift_from_raw(g, scale=0.004):
    """hover 4 had no flow hold: reconstruct velocity from raw flow (fwd=+y, right=-x), fixed scale as flown"""
    hold = g[g.alt == "HOLD"]
    vx = hold.flow_y * scale; vy = -hold.flow_x * scale
    dt = hold.t.diff().fillna(0.1)
    X = (vx * dt).cumsum(); Y = (vy * dt).cumsum()
    return dict(vx_mean=round(float(vx.mean()), 3), vy_mean=round(float(vy.mean()), 3), speed_mean=round(float(np.hypot(vx.rolling(5).mean(), vy.rolling(5).mean()).mean()), 3),
                pos_end=(round(float(X.iloc[-1]), 3), round(float(Y.iloc[-1]), 3)), dur=round(float(hold.t.iloc[-1] - hold.t.iloc[0]), 1))

if __name__ == "__main__":
    out = {}
    files = {"hover4": ("hover4.txt", 0.30), "hover5": ("hover5.txt", 0.30), "hover6": ("hover6_1m.txt", 1.0),
             "hover7": ("hover7_1m_headhold.txt", 1.0), "hover8": ("hover8_1m_v061.txt", 1.0)}
    for k, (f, tgt) in files.items():
        df = load_teensy(f); segs = segments(df)
        print(k, "rows", len(df), "segments", [ (len(s), s.alt.unique().tolist()) for s in segs])
        g = max(segs, key=len)
        out[k] = dict(step=step_metrics(g, tgt), att=att_metrics(g))
        if k == "hover4": out[k]["rawflow"] = flow_drift_from_raw(g)
    esp = load_esp("ble_20261207_220431.csv"); segs = segments(esp)
    print("esp segments", [(len(s), s.alt.unique().tolist()) for s in segs])
    for i, g in enumerate(segs):
        if (g.alt == "HOLD").sum() > 20:
            tg = 0.30
            out[f"esp{i}"] = dict(step=step_metrics(g, tg), att=att_metrics(g))
    print(json.dumps(out, indent=1, default=str))
