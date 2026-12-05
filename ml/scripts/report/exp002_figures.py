"""EXP-002 figures + summary tables, generated ONLY from the CSVs written by exp002_measure.py.

The overlay figure shows Ali's private sample photos -> written to report/private/ (gitignored), never to report/figures.
"""
from __future__ import annotations

import json
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import COLORS, EXPERIMENTS, REPORT, SAMPLES, save_fig, style, write_csv

OUT = EXPERIMENTS / "EXP-002_v1_pipeline_smoke"
DATA, FIG = OUT / "data", OUT / "figures"
PRIVATE = REPORT / "private" / "EXP-002_v1_pipeline_smoke" / "figures"
BACKENDS = ["gpu_fp32", "gpu_fp16", "cpu_torch", "cpu_onnxruntime"]
BLAB = {"gpu_fp32": "GPU fp32", "gpu_fp16": "GPU fp16 (autocast)", "cpu_torch": "CPU PyTorch", "cpu_onnxruntime": "CPU ONNX Runtime"}
MODE_COLOR = {"powersave": "#e6550d", "performance": "#3182bd"}
OFFICIAL_MODE = "performance"


def summarize(df, keys, col):
    g = df.groupby(keys)[col]
    s = pd.DataFrame({"n": g.size(), "mean": g.mean(), "std": g.std(ddof=1), "median": g.median(), "p5": g.quantile(.05),
                      "p95": g.quantile(.95), "min": g.min(), "max": g.max()}).reset_index()
    return s.rename(columns={c: f"{col}_{c}" for c in ["mean", "std", "median", "p5", "p95", "min", "max"]})


def load_tagged(stem: str) -> pd.DataFrame:
    """Concat per-mode raw CSVs (latency_raw_powersave.csv + latency_raw_performance.csv, etc.)."""
    parts = []
    for mode in ("powersave", "performance"):
        p = DATA / f"{stem}_{mode}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
    if not parts:
        return pd.read_csv(DATA / f"{stem}.csv")
    d = pd.concat(parts, ignore_index=True)
    d.to_csv(DATA / f"{stem}.csv", index=False)
    return d


def official(df: pd.DataFrame) -> pd.DataFrame:
    if "power_mode" in df.columns and (df.power_mode == OFFICIAL_MODE).any():
        return df[df.power_mode == OFFICIAL_MODE].copy()
    return df


def fig_geometry():
    f = pd.read_csv(DATA / "geometry_features.csv")
    names = [c for c in f.columns if c not in ("image", "image_w_px", "image_h_px") and not c.startswith("dish_box")]
    y = np.arange(len(names)); h = .38
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for i, (img, col) in enumerate(zip(f.image, ("#1f77b4", "#d62728"))):
        v = f[f.image == img][names].iloc[0].values
        b = ax.barh(y + (i - .5) * h, v, h, label=f"{img} ({'oblique/side' if img == 'sample1' else 'top-down'})", color=col)
        ax.bar_label(b, fmt="%.3f", fontsize=7)
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlabel("feature value (dimensionless ratio)")
    ax.set_title("Mask-derived geometric features of the two sample photos"); ax.legend(loc="lower right")
    save_fig(fig, FIG, "geometry_features")
    # private overlay with the photos
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, (_, r) in zip(axes, f.iterrows()):
        rgb = cv2.cvtColor(cv2.imread(str(SAMPLES / f"{r.image}.jpg")), cv2.COLOR_BGR2RGB)
        dish = cv2.imread(str(SAMPLES / f"{r.image}-dish-mask.jpg"), 0) > 127
        food = cv2.imread(str(SAMPLES / f"{r.image}-food-mask.jpg"), 0) > 127
        ov = rgb.copy().astype(float)
        ov[dish] = .65 * ov[dish] + .35 * np.array([30, 120, 255]); ov[food] = .55 * ov[food] + .45 * np.array([255, 40, 40])
        ax.imshow(ov.astype(np.uint8)); ax.axis("off")
        ax.add_patch(plt.Rectangle((r.dish_box_x_px, r.dish_box_y_px), r.dish_box_w_px, r.dish_box_h_px, fill=False, ec="yellow", lw=1.5))
        ax.set_title(f"{r.image}: dish_aspect={r.dish_aspect_ratio:.3f}, food_area_ratio={r.food_area_ratio:.3f}, ellipse={r.dish_ellipse_ratio:.3f}", fontsize=9)
    fig.suptitle("PRIVATE (contains Ali's sample photos; not committed). blue = dish mask, red = food mask, yellow = dish bbox")
    save_fig(fig, PRIVATE, "geometry_overlay_PRIVATE")


def fig_geometry_timing():
    t = pd.read_csv(DATA / "geometry_timing_raw.csv")
    s = summarize(t, ["image", "stage", "cv2_threads"], "time_ms"); write_csv(DATA / "geometry_timing_summary.csv", s.round(4).to_dict("records"))
    stages = ["features_only", "features_plus_5ch_crop224", "full_load_view_from_disk"]
    fig, ax = plt.subplots(figsize=(9, 4.2)); pos = 0; ticks = []; labs = []
    cols = {1: "#6baed6", 8: "#fd8d3c"}
    for st in stages:
        for img in ("sample1", "sample2"):
            for th in (1, 8):
                d = t[(t.stage == st) & (t.image == img) & (t.cv2_threads == th)].time_ms
                bp = ax.boxplot(d, positions=[pos], widths=.7, patch_artist=True, showfliers=False, whis=(5, 95))
                bp["boxes"][0].set_facecolor(cols[th]); pos += 1
            ticks.append(pos - 1.5); labs.append(f"{img}")
        pos += 1
    ax.set_xticks(ticks, labs, fontsize=8)
    for i, st in enumerate(stages):
        ax.text(i * 5 + 1.5, ax.get_ylim()[1] * .97, st, ha="center", fontsize=8, va="top")
    ax.axhline(5, color="k", ls=":", lw=1); ax.set_ylabel("time per photo (ms)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=cols[1]), plt.Rectangle((0, 0), 1, 1, fc=cols[8])], labels=["OpenCV 1 thread", "OpenCV 8 threads"], loc="center left", fontsize=8)
    ax.set_title("Pre-processing time (box = IQR, whiskers 5-95%); dotted line = 5 ms target for features")
    save_fig(fig, FIG, "geometry_timing")


def fig_train_step():
    d_all = load_tagged("train_step_raw")
    keys_mode = ["power_mode"] if "power_mode" in d_all.columns else []
    d = official(d_all)
    d["config"] = d.precision + " / cudnn.benchmark=" + d.cudnn_benchmark.astype(str)
    s = summarize(d, ["config", "precision", "cudnn_benchmark", "dishes_per_batch", "views_per_dish"], "step_time_ms")
    m = summarize(d, ["config", "dishes_per_batch"], "peak_allocated_mib")[["config", "dishes_per_batch", "peak_allocated_mib_mean", "peak_allocated_mib_std", "peak_allocated_mib_max"]]
    w = summarize(d, ["config", "dishes_per_batch"], "warmup_peak_allocated_mib")[["config", "dishes_per_batch", "warmup_peak_allocated_mib_mean"]]
    s = s.merge(m, on=["config", "dishes_per_batch"]).merge(w, on=["config", "dishes_per_batch"])
    base = s[s.config == "fp32 / cudnn.benchmark=0"].set_index("dishes_per_batch").step_time_ms_mean
    s["time_ratio_vs_fp32_nobench"] = [r.step_time_ms_mean / base[r.dishes_per_batch] for r in s.itertuples()]
    write_csv(DATA / "train_step_summary.csv", s.round(4).to_dict("records"))
    if keys_mode:
        d_all2 = d_all.copy()
        d_all2["config"] = d_all2.precision + " / cudnn.benchmark=" + d_all2.cudnn_benchmark.astype(str)
        s_all = summarize(d_all2, keys_mode + ["config", "precision", "cudnn_benchmark", "dishes_per_batch", "views_per_dish"], "step_time_ms")
        m_all = summarize(d_all2, keys_mode + ["config", "dishes_per_batch"], "peak_allocated_mib")[keys_mode + ["config", "dishes_per_batch", "peak_allocated_mib_mean", "peak_allocated_mib_std", "peak_allocated_mib_max"]]
        w_all = summarize(d_all2, keys_mode + ["config", "dishes_per_batch"], "warmup_peak_allocated_mib")[keys_mode + ["config", "dishes_per_batch", "warmup_peak_allocated_mib_mean"]]
        s_all = s_all.merge(m_all, on=keys_mode + ["config", "dishes_per_batch"]).merge(w_all, on=keys_mode + ["config", "dishes_per_batch"])
        write_csv(DATA / "train_step_summary_by_power_mode.csv", s_all.round(4).to_dict("records"))

    cfgs = sorted(d.config.unique())
    ccol = {"fp32 / cudnn.benchmark=0": "#1f77b4", "fp32 / cudnn.benchmark=1": "#9ecae1", "fp16_amp / cudnn.benchmark=0": "#d62728", "fp16_amp / cudnn.benchmark=1": "#fc9272"}
    fig, ax = plt.subplots(2, 2, figsize=(11, 8)); rng = np.random.default_rng(0)
    for k, (col, ylab) in enumerate((("step_time_ms", "training step time (ms)"), ("peak_allocated_mib", "peak GPU memory allocated (MiB)"))):
        a = ax[0, k]; q = d[d.dishes_per_batch == 8]
        for i, c in enumerate(cfgs):
            v = q[q.config == c][col]
            a.bar(i, v.mean(), yerr=v.std(ddof=1), color=ccol[c], capsize=4, alpha=.85)
            a.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=10, c="k", zorder=3)
        a.set_xticks(range(len(cfgs)), [c.replace(" / ", "\n").replace("cudnn.benchmark", "cudnn.bench") for c in cfgs], fontsize=7); a.set_ylabel(ylab)
        a.set_title(f"batch = 8 dishes x 4 views (mean ± std, n={len(q[q.config == cfgs[0]])} repeats)")
        b = ax[1, k]
        for c in cfgs:
            g = s[s.config == c].sort_values("dishes_per_batch")
            y, e = (g.step_time_ms_mean, g.step_time_ms_std) if k == 0 else (g.peak_allocated_mib_mean, g.peak_allocated_mib_std)
            b.errorbar(g.dishes_per_batch, y, yerr=e, marker="o", label=c, color=ccol[c], capsize=3)
        b.set(xlabel="dishes per batch (x 4 views each)", ylabel=ylab, xticks=[2, 4, 8]); b.legend(fontsize=7)
    fig.suptitle("Training step (fwd + bwd + AdamW) on GTX 1050 4 GB: fp32 vs fp16 autocast. Official condition: CPU governor = performance. Random weights, synthetic inputs")
    fig.tight_layout(); save_fig(fig, FIG, "train_step_fp32_vs_fp16")


def fig_latency():
    d_all = load_tagged("latency_raw")
    keys_mode = ["power_mode"] if "power_mode" in d_all.columns else []
    if keys_mode:
        s_all = summarize(d_all, keys_mode + ["backbone", "backend", "views_K"], "latency_ms")
        la_all = d_all.groupby(keys_mode + ["backbone", "backend", "views_K"]).loadavg1_at_block_start.first().reset_index()
        s_all = s_all.merge(la_all, on=keys_mode + ["backbone", "backend", "views_K"])
        write_csv(DATA / "latency_summary_by_power_mode.csv", s_all.round(4).to_dict("records"))
    d = official(d_all)
    s = summarize(d, ["backbone", "backend", "views_K"], "latency_ms")
    la = d.groupby(["backbone", "backend", "views_K"]).loadavg1_at_block_start.first().reset_index()
    s = s.merge(la, on=["backbone", "backend", "views_K"]); write_csv(DATA / "latency_summary.csv", s.round(4).to_dict("records"))
    m = d[d.backbone == "mobilenetv3_large_100"]
    fig, ax = plt.subplots(figsize=(10, 4.8)); pos = 0; ticks = []
    for k in sorted(m.views_K.unique()):
        for j, be in enumerate(BACKENDS):
            v = m[(m.views_K == k) & (m.backend == be)].latency_ms.values
            bp = ax.boxplot(v, positions=[pos + j], widths=.7, patch_artist=True, showfliers=True, whis=(5, 95), flierprops={"markersize": 2})
            bp["boxes"][0].set_facecolor(COLORS[be]); bp["boxes"][0].set_alpha(.7)
        ticks.append(pos + 1.5); pos += 5
    ax.set_xticks(ticks, [f"K = {k} photo{'s' if k > 1 else ''}" for k in sorted(m.views_K.unique())]); ax.set_yscale("log")
    ax.set_ylabel("latency per dish, batch=1 (ms, log scale)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COLORS[b], alpha=.7) for b in BACKENDS], labels=[BLAB[b] for b in BACKENDS], ncol=2, fontsize=8)
    ax.set_title(f"MobileNetV3-L volume net inference latency, CPU governor = performance (n={int(m.groupby(['backend','views_K']).size().min())}+ timed iterations each; box = IQR, whiskers 5-95%)")
    save_fig(fig, FIG, "latency_boxplot")
    q = s[(s.views_K == 1)]
    bbs = list(q.backbone.unique()); fig, ax = plt.subplots(figsize=(9, 4)); w = .2
    for j, be in enumerate(BACKENDS):
        g = q[q.backend == be].set_index("backbone").loc[bbs]
        ax.bar(np.arange(len(bbs)) + (j - 1.5) * w, g.latency_ms_median, w, color=COLORS[be], label=BLAB[be])
    ax.set_xticks(range(len(bbs)), bbs); ax.set_ylabel("median latency, K=1 (ms)"); ax.legend(fontsize=8); ax.set_title("Backbone comparison, CPU governor = performance (random weights; latency does not depend on weight values)")
    save_fig(fig, FIG, "latency_backbones_k1")


def fig_onnx():
    p = pd.read_csv(DATA / "onnx_parity_random_inputs.csv")
    s = summarize(p, ["batch", "views_K", "output"], "max_abs_diff")
    write_csv(DATA / "onnx_parity_summary.csv", s.round(10).to_dict("records"))
    fig, ax = plt.subplots(figsize=(9, 4)); outs = list(p.output.unique()); combos = sorted(set(zip(p.batch, p.views_K))); w = .2
    for j, o in enumerate(outs):
        vals = [p[(p.output == o) & (p.batch == b) & (p.views_K == k)].max_abs_diff.max() for b, k in combos]
        ax.bar(np.arange(len(combos)) + (j - 1.5) * w, np.maximum(vals, 1e-10), w, label=o)
    ax.set_yscale("log"); ax.set_xticks(range(len(combos)), [f"B={b}, K={k}" for b, k in combos]); ax.axhline(1e-3, color="k", ls=":", lw=1)
    ax.set_ylabel("max |PyTorch - ONNX Runtime| (log; floor 1e-10)"); ax.legend(fontsize=8, ncol=2)
    ax.set_title("ONNX export parity over 5 random seeds per shape (dotted = 1e-3 tolerance)")
    save_fig(fig, FIG, "onnx_parity")
    m = pd.read_csv(DATA / "model_params_onnx.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    ax[0].bar(m.backbone, m.params_total / 1e6, color="#756bb1"); ax[0].set_ylabel("parameters (millions)")
    ax[1].bar(m.backbone, m.onnx_size_mib, color="#3182bd"); ax[1].set_ylabel("ONNX file size (MiB)")
    for a in ax:
        a.tick_params(axis="x", labelrotation=15, labelsize=8)
    fig.suptitle("Model size by backbone (full volume net incl. heads)"); fig.tight_layout()
    save_fig(fig, FIG, "model_size")



def smoke_latency_rows() -> list[dict]:
    """Medians only, from the 2026-12-02 smoke_test.json (no per-iteration file was saved)."""
    p = OUT / "logs" / "smoke_test_2026-12-02_original_run.json"
    lat = json.loads(p.read_text())["latency_ms"]
    n_map = {"gpu_fp32": 100, "gpu_fp16": 100, "cpu_torch": 30, "cpu_onnxruntime": 50}
    rows = []
    for key, med in lat.items():
        # keys like gpu_fp32_K1
        backend, _, k = key.rpartition("_K")
        rows.append({
            "source": "smoke_2026-12-02", "date": "2026-12-02", "power_mode": "performance",
            "protocol": "smoke_test.py (real sample tensors; ORT default threads, no intra_op cap; CPU torch 5+30 iters, ORT 5+50; GPU 20+100; loadavg 4.7-5.9)",
            "backbone": "mobilenetv3_large_100", "backend": backend, "views_K": int(k),
            "n": n_map.get(backend, None), "latency_ms_median": float(med),
            "latency_ms_mean": float("nan"), "latency_ms_std": float("nan"),
            "latency_ms_p5": float("nan"), "latency_ms_p95": float("nan"),
            "speedup_vs_powersave": float("nan"), "notes": "median only; per-iteration values were not saved",
        })
    return rows


def fig_power_mode():
    """Grouped comparison of the same exp002 protocol under powersave vs performance, plus Dec 2 smoke medians."""
    lat = load_tagged("latency_raw")
    if "power_mode" not in lat.columns:
        return
    s = summarize(lat, ["power_mode", "backbone", "backend", "views_K"], "latency_ms")
    # speedup vs powersave (same backbone/backend/K)
    base = s[s.power_mode == "powersave"].set_index(["backbone", "backend", "views_K"])["latency_ms_median"]
    rows = []
    for r in s.itertuples():
        key = (r.backbone, r.backend, r.views_K)
        med_ps = float(base[key]) if key in base.index else float("nan")
        rec = {
            "source": f"exp002_2026-12-05_{r.power_mode}", "date": "2026-12-05", "power_mode": r.power_mode,
            "protocol": "exp002_measure (synthetic dummy_inputs; ORT intra_op=4; torch threads=4; cudnn.benchmark=False; MV3: 20+100 iters, others 10+50)",
            "backbone": r.backbone, "backend": r.backend, "views_K": int(r.views_K),
            "n": int(r.n), "latency_ms_median": r.latency_ms_median, "latency_ms_mean": r.latency_ms_mean,
            "latency_ms_std": r.latency_ms_std, "latency_ms_p5": r.latency_ms_p5, "latency_ms_p95": r.latency_ms_p95,
            "speedup_vs_powersave": (med_ps / r.latency_ms_median) if r.power_mode == "performance" and med_ps == med_ps else (1.0 if r.power_mode == "powersave" else float("nan")),
            "notes": "",
        }
        rows.append(rec)
    rows.extend(smoke_latency_rows())
    write_csv(DATA / "latency_power_mode_comparison.csv", rows)

    # train-step comparison (official protocol, both modes)
    tr = load_tagged("train_step_raw")
    ts = summarize(tr, ["power_mode", "precision", "cudnn_benchmark", "dishes_per_batch", "views_per_dish"], "step_time_ms")
    tbase = ts[ts.power_mode == "powersave"].set_index(["precision", "cudnn_benchmark", "dishes_per_batch"])["step_time_ms_median"]
    trows = []
    for r in ts.itertuples():
        key = (r.precision, r.cudnn_benchmark, r.dishes_per_batch)
        med_ps = float(tbase[key]) if key in tbase.index else float("nan")
        trows.append({
            "source": f"exp002_2026-12-05_{r.power_mode}", "date": "2026-12-05", "power_mode": r.power_mode,
            "precision": r.precision, "cudnn_benchmark": int(r.cudnn_benchmark),
            "dishes_per_batch": int(r.dishes_per_batch), "views_per_dish": int(r.views_per_dish),
            "n": int(r.n), "step_time_ms_median": r.step_time_ms_median, "step_time_ms_mean": r.step_time_ms_mean,
            "step_time_ms_std": r.step_time_ms_std,
            "speedup_vs_powersave": (med_ps / r.step_time_ms_median) if r.power_mode == "performance" and med_ps == med_ps else (1.0 if r.power_mode == "powersave" else float("nan")),
        })
    # Dec 2 smoke: B=8 V=4, cudnn.benchmark=True, median of 10 after 3 warmup; peak mem includes warmup
    smoke = json.loads((OUT / "logs" / "smoke_test_2026-12-02_original_run.json").read_text())["train_step"]
    for amp, key in (("fp16_amp", "train_step_B8xV4_fp16"), ("fp32", "train_step_B8xV4_fp32")):
        trows.append({
            "source": "smoke_2026-12-02", "date": "2026-12-02", "power_mode": "performance",
            "precision": amp, "cudnn_benchmark": 1, "dishes_per_batch": 8, "views_per_dish": 4,
            "n": 10, "step_time_ms_median": smoke[key]["ms"], "step_time_ms_mean": float("nan"),
            "step_time_ms_std": float("nan"), "speedup_vs_powersave": float("nan"),
        })
    write_csv(DATA / "train_step_power_mode_comparison.csv", trows)

    # Figure: latency by backend x power mode
    mv = lat[lat.backbone == "mobilenetv3_large_100"]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 8.4), gridspec_kw={"height_ratios": [1.15, 1]})
    # panel A: box plots, K=1
    ax = axes[0]; pos = 0; ticks = []; labs = []
    k1 = mv[mv.views_K == 1]
    for be in BACKENDS:
        for mode in ("powersave", "performance"):
            v = k1[(k1.backend == be) & (k1.power_mode == mode)].latency_ms.values
            bp = ax.boxplot(v, positions=[pos], widths=.7, patch_artist=True, showfliers=True, whis=(5, 95), flierprops={"markersize": 2})
            bp["boxes"][0].set_facecolor(MODE_COLOR[mode]); bp["boxes"][0].set_alpha(.75)
            pos += 1
        ticks.append(pos - 1.5); labs.append(BLAB[be]); pos += 0.8
    ax.set_xticks(ticks, labs)
    ax.set_ylabel("latency per dish, K=1, batch=1 (ms)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=MODE_COLOR[m], alpha=.75) for m in ("powersave", "performance")],
              labels=["powersave (2026-12-05)", "performance (2026-12-05)"], loc="upper right", fontsize=8)
    n = int(k1.groupby(["backend", "power_mode"]).size().min())
    ax.set_title(f"A. Same protocol, two CPU governors — MobileNetV3-L, K=1 (n={n} timed iterations; box = IQR, whiskers 5-95%)")

    # panel B: grouped bars of medians for K=1,2,4 plus Dec 2 smoke markers
    ax = axes[1]
    comp = pd.DataFrame(rows)
    off = {"powersave": -0.22, "performance": 0.0, "smoke": 0.22}
    width = 0.2
    xs = np.arange(len(BACKENDS))
    # one group per backend; within group, three K as grouped... actually that's busy.
    # Simpler: x = backend, three clustered groups for modes, and hatch or marker for smoke at K=1 only? 
    # Better: x ticks are backend, bars for powersave/performance (K=1), diamond markers for Dec 2 K=1.
    k1c = comp[(comp.backbone == "mobilenetv3_large_100") & (comp.views_K == 1)]
    for mode, color, dx, label in (
        ("powersave", MODE_COLOR["powersave"], -width, "exp002 powersave, K=1"),
        ("performance", MODE_COLOR["performance"], 0.0, "exp002 performance, K=1"),
    ):
        vals = [float(k1c[(k1c.backend == be) & (k1c.power_mode == mode) & (k1c.source.str.startswith("exp002"))].latency_ms_median.iloc[0]) for be in BACKENDS]
        ax.bar(xs + dx, vals, width, color=color, label=label, alpha=.9)
    smoke_k1 = k1c[k1c.source == "smoke_2026-12-02"].set_index("backend")
    ax.scatter(xs + width, [float(smoke_k1.loc[be].latency_ms_median) for be in BACKENDS],
               marker="D", s=42, c="k", zorder=4, label="smoke 2026-12-02 (performance, different protocol)")
    ax.set_xticks(xs, [BLAB[b] for b in BACKENDS])
    ax.set_ylabel("median latency, K=1 (ms)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("B. Medians, K=1: the two controlled runs vs the 2026-12-02 smoke test (diamonds; see notes in the CSV)")
    fig.suptitle("Effect of CPU governor (cpupower-gui performance vs powersave) on inference latency")
    fig.tight_layout(); save_fig(fig, FIG, "latency_power_mode")

    # small train-step figure: B=8, cudnn off and on, fp32/fp16, two modes
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    tcomp = pd.DataFrame(trows)
    tcomp = tcomp[tcomp.source.str.startswith("exp002") & (tcomp.dishes_per_batch == 8)]
    labels, pos = [], 0
    for prec, bench in (("fp32", 0), ("fp32", 1), ("fp16_amp", 0), ("fp16_amp", 1)):
        for mode in ("powersave", "performance"):
            q = tcomp[(tcomp.precision == prec) & (tcomp.cudnn_benchmark == bench) & (tcomp.power_mode == mode)]
            ax.bar(pos, float(q.step_time_ms_mean.iloc[0]), yerr=float(q.step_time_ms_std.iloc[0]),
                   color=MODE_COLOR[mode], capsize=4, width=.7, alpha=.9)
            pos += 1
        labels.append(pos - 1.5)
        pos += 0.6
    ax.set_xticks(labels, ["fp32\ncudnn.bench=0", "fp32\ncudnn.bench=1", "fp16\ncudnn.bench=0", "fp16\ncudnn.bench=1"])
    ax.set_ylabel("training step time, B=8 x 4 views (ms, mean ± std, n=10)")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=MODE_COLOR[m], alpha=.9) for m in ("powersave", "performance")],
              labels=["powersave", "performance"], fontsize=8)
    ax.set_title("Training-step time is almost insensitive to the CPU governor (GPU-bound)")
    save_fig(fig, FIG, "train_step_power_mode")


if __name__ == "__main__":
    style()
    for fn in (fig_geometry, fig_geometry_timing, fig_train_step, fig_latency, fig_onnx, fig_power_mode):
        fn()
