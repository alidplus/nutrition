"""EXP-002 figures + summary tables, generated ONLY from the CSVs written by exp002_measure.py.

The overlay figure shows Ali's private sample photos -> written to report/private/ (gitignored), never to report/figures.
"""
from __future__ import annotations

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


def summarize(df, keys, col):
    g = df.groupby(keys)[col]
    s = pd.DataFrame({"n": g.size(), "mean": g.mean(), "std": g.std(ddof=1), "median": g.median(), "p5": g.quantile(.05),
                      "p95": g.quantile(.95), "min": g.min(), "max": g.max()}).reset_index()
    return s.rename(columns={c: f"{col}_{c}" for c in ["mean", "std", "median", "p5", "p95", "min", "max"]})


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
    d = pd.read_csv(DATA / "train_step_raw.csv")
    d["config"] = d.precision + " / cudnn.benchmark=" + d.cudnn_benchmark.astype(str)
    s = summarize(d, ["config", "precision", "cudnn_benchmark", "dishes_per_batch", "views_per_dish"], "step_time_ms")
    m = summarize(d, ["config", "dishes_per_batch"], "peak_allocated_mib")[["config", "dishes_per_batch", "peak_allocated_mib_mean", "peak_allocated_mib_std", "peak_allocated_mib_max"]]
    w = summarize(d, ["config", "dishes_per_batch"], "warmup_peak_allocated_mib")[["config", "dishes_per_batch", "warmup_peak_allocated_mib_mean"]]
    s = s.merge(m, on=["config", "dishes_per_batch"]).merge(w, on=["config", "dishes_per_batch"])
    base = s[s.config == "fp32 / cudnn.benchmark=0"].set_index("dishes_per_batch").step_time_ms_mean
    s["time_ratio_vs_fp32_nobench"] = [r.step_time_ms_mean / base[r.dishes_per_batch] for r in s.itertuples()]
    write_csv(DATA / "train_step_summary.csv", s.round(4).to_dict("records"))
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
    fig.suptitle("Training step (fwd + bwd + AdamW) on GTX 1050 4 GB: fp32 vs fp16 autocast. Random weights, synthetic inputs")
    fig.tight_layout(); save_fig(fig, FIG, "train_step_fp32_vs_fp16")


def fig_latency():
    d = pd.read_csv(DATA / "latency_raw.csv")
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
    ax.set_title(f"MobileNetV3-L volume net inference latency (n={int(m.groupby(['backend','views_K']).size().min())}+ timed iterations each; box = IQR, whiskers 5-95%)")
    save_fig(fig, FIG, "latency_boxplot")
    q = s[(s.views_K == 1)]
    bbs = list(q.backbone.unique()); fig, ax = plt.subplots(figsize=(9, 4)); w = .2
    for j, be in enumerate(BACKENDS):
        g = q[q.backend == be].set_index("backbone").loc[bbs]
        ax.bar(np.arange(len(bbs)) + (j - 1.5) * w, g.latency_ms_median, w, color=COLORS[be], label=BLAB[be])
    ax.set_xticks(range(len(bbs)), bbs); ax.set_ylabel("median latency, K=1 (ms)"); ax.legend(fontsize=8); ax.set_title("Backbone comparison (random weights; latency does not depend on weight values)")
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


if __name__ == "__main__":
    style()
    for fn in (fig_geometry, fig_geometry_timing, fig_train_step, fig_latency, fig_onnx):
        fn()
