"""EXP-013: multi-view photo count ablation (no retraining).

    cd ml && uv run python scripts/experiments/exp013_multiview_count.py

For K = 1, 2, 3, 4, 6, 8, 12, 16, 24, all: evaluate EXP-011 neural (native attention pooling
over K views, extrapolated beyond the training max_views=4 for K>4, plus a chunked-4 average),
EXP-010 Ridge (mean of per-image predictions) and the EXP-012 50/50 blend on val and test.
Each K uses one deterministic evenly-spaced subset and N_RANDOM seeded random subsets per dish.
Writes report/experiments/EXP-013_multiview_count/{data,figures,logs}.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ML_ROOT.parent
sys.path.insert(0, str(ML_ROOT / "src"))

DEFAULT_OUT = REPO_ROOT / "report" / "experiments" / "EXP-013_multiview_count"
SEED = 42
N_RANDOM = 20
K_LIST = [1, 2, 3, 4, 6, 8, 12, 16, 24, "all"]
ANGLES = ("top", "A", "B", "C")
TEHRAN = timezone(timedelta(hours=3, minutes=30))

from nutrition_ml.eval_baselines import assert_no_private_columns, dish_view_plans, evenly_spaced_indices  # noqa: E402


def predict():
    import torch
    from nutrition_ml import exp010_depth as e10
    from nutrition_ml import exp011_neural_ruler_depth as e11
    from nutrition_ml.config import class_space, load_config
    from nutrition_ml.data.dataset import MultiViewVolumeDataset
    from nutrition_ml.eval_baselines import load_eval_manifest
    from nutrition_ml.exp009_plate_ruler import camera_angle_label

    # ---------- Ridge (EXP-010), fit on train only ----------
    cfg10 = load_config(e10.DEFAULT_CONFIG); cls10 = class_space(cfg10)
    df = e10.load_split_manifest(Path(e10.DEFAULT_MANIFEST), cls10)
    tables = e10.load_container_tables(Path(e10.DEFAULT_DISHES))
    crop_pad = float(cfg10.preprocess.crop_pad); thr = int(cfg10.preprocess.mask_threshold)
    backend = "dav2_small"; depth_root = Path(e10.DEFAULT_DEPTH_CACHE); icache = Path(e10.DEFAULT_CACHE_DIR)

    def collect(split_df):
        rows = []
        for rec in split_df.to_dict("records"):
            files = e10.resolve_view_files(rec, icache)
            rec_paths = {**rec, **{k: str(v) for k, v in files.items()}}
            feats = e10.extract_row_features(rec_paths, crop_pad, thr, tables)
            dm, meta = e10.load_depth_map(e10.cache_path_for(backend, str(rec["image_id"]), cache_root=depth_root))
            dish, food = e10._read_masks(files)
            kind = str(meta.get("output_kind") or "disparity")
            mm = {n: float(feats["metric"][i]) for i, n in enumerate(e10.METRIC_FEATURE_NAMES)}
            dv, _, _ = e10.extract_depth_features(dm, dish, food, output_kind=kind, threshold=thr,
                px_per_mm=mm.get("px_per_mm"), food_area_cm2_deproj=mm.get("food_area_cm2_deproj"),
                container_inner_depth_mm=mm.get("container_inner_depth_mm"),
                camera_elevation_sin=mm.get("camera_elevation_sin"), camera_elevation_cos=mm.get("camera_elevation_cos"))
            rows.append({**rec, **feats, "depth": dv})
        return rows

    MN = "geo14_plus_ruler_plus_depth_ridge"
    vec = lambda r: e10._model_vector(MN, r["geo"], r["metric"], r["depth"], r["food_class"], r["plate_type"])
    train_rows = collect(df[df.split == "train"])
    y = np.asarray([float(r["volume_ml"]) for r in train_rows])
    scaler, ridge = e10.fit_ridge_train_only(np.stack([vec(r) for r in train_rows]), y, alpha=e10.RIDGE_ALPHA)
    ridge_pred = {}
    for split in ("val", "test"):
        for r in collect(df[df.split == split]):
            ridge_pred[str(r["image_id"])] = float(e10.predict_ridge(scaler, ridge, vec(r).reshape(1, -1))[0])
    print("ridge done", flush=True)

    # ---------- Neural (EXP-011) ----------
    from nutrition_ml.models.volume_net import model_from_checkpoint
    cfg = load_config(e11.DEFAULT_CONFIG); classes = class_space(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(e11.DEFAULT_RUN_DIR / "best.pt", map_location="cpu", weights_only=False)
    model = model_from_checkpoint(ck).to(dev).eval(); n_geo = int(model.geo_mean.numel()); assert n_geo == 48
    max_views = int(ck.get("max_views", cfg.volume.max_views)); S = int(ck.get("img_size", cfg.preprocess.img_size))
    man = e11.DEFAULT_RUN_DIR / "manifest_with_splits.csv"
    frames, per_view, subsets = [], [], []
    timing = []
    for split in ("val", "test"):
        d = load_eval_manifest(man, classes, split=split).reset_index(drop=True)
        common = dict(img_size=S, max_views=max_views,
            crop_pad=float(ck.get("crop_pad", cfg.preprocess.crop_pad)), mask_threshold=int(ck.get("mask_threshold", cfg.preprocess.mask_threshold)),
            use_cache=True, use_plate_ruler=True, dishes_csv=Path(e11.DEFAULT_DISHES), use_depth_features=True,
            depth_cache=e11.PROJECT_ROOT / "cache" / "depth", depth_backend="dav2_small")
        ds = MultiViewVolumeDataset(d, mode="single", **common)
        idx = {str(d.iloc[i]["image_id"]): i for i in range(len(d))}
        cache = {}
        t0 = time.perf_counter()
        for iid, i in idx.items():
            cache[i] = ds.view(i)
        load_s = (time.perf_counter() - t0) / max(len(idx), 1)

        def forward(sel, V=None):
            V = V or max(max_views, len(sel))
            im = np.zeros((1, V, 5, S, S), np.uint8); geo = np.zeros((1, V, n_geo), np.float32)
            vm = np.zeros((1, V), np.float32); fi = np.zeros((1, V), np.int64); pi = np.zeros((1, V), np.int64)
            for j, k in enumerate(sel):
                crop, f = cache[k]; im[0, j] = crop.transpose(2, 0, 1); geo[0, j] = f; vm[0, j] = 1
                rr = d.iloc[k]; fi[0, j] = int(rr["food_idx"]); pi[0, j] = int(rr["plate_idx"])
            with torch.no_grad():
                v, *_ = model(*(torch.from_numpy(a).to(dev) for a in (im, geo, fi, pi, vm)))
            return float(v.reshape(-1)[0].cpu())

        def chunked(sel):
            return float(np.mean([forward(sel[s:s + max_views]) for s in range(0, len(sel), max_views)]))

        plans = dish_view_plans(d, max_views=max_views, seed=SEED, n_random_subsets=0)
        prim = {p["dish_id"]: p for p in plans if p["view_mode"] == "primary_evenly_spaced"}
        for dish_id, meta in d.groupby("dish_id", sort=True):
            dish_id = str(dish_id)
            ids = sorted(str(x) for x in meta["image_id"])
            n = len(ids)
            true = float(meta["volume_ml"].iloc[0]); food = str(meta["food_class"].iloc[0])
            for iid in ids:
                k = idx[iid]
                per_view.append(dict(split=split, dish_id=dish_id, food_class=food, image_id=iid,
                    camera_angle=camera_angle_label(iid), true_vol1_ml=true,
                    pred_neural_k1=forward([k]),
                    pred_neural_k1_padded=forward([k], V=max_views),
                    pred_ridge=ridge_pred[iid]))
            primary_ids = list(prim[dish_id]["image_ids"])
            ref = forward([idx[i] for i in primary_ids], V=max_views)
            for K in K_LIST:
                kk = n if K == "all" else int(K)
                if kk > n:
                    continue
                sels = [("evenly_spaced", 0, [ids[i] for i in evenly_spaced_indices(n, kk)])]
                if kk < n:
                    rng = np.random.default_rng(int.from_bytes(__import__("hashlib").sha256(f"{SEED}:{dish_id}:{kk}".encode()).digest()[:8], "little"))
                    seen = {tuple(sels[0][2])}; made = 0; att = 0
                    while made < N_RANDOM and att < 5000:
                        att += 1
                        pick = tuple(sorted(rng.choice(ids, size=kk, replace=False).tolist()))
                        if pick in seen:
                            continue
                        seen.add(pick); sels.append(("random", made, list(pick))); made += 1
                else:
                    sels[0] = ("all", 0, ids)
                for mode, si, sel in sels:
                    s_idx = [idx[i] for i in sel]
                    nn = forward(s_idx)
                    subsets.append(dict(split=split, dish_id=dish_id, food_class=food, true_vol1_ml=true,
                        n_images=n, K=str(K), k_views=kk, selection=mode, subset_index=si,
                        n_angles=len({camera_angle_label(i) for i in sel}),
                        angles="|".join(camera_angle_label(i) for i in sel),
                        pred_neural=nn, pred_neural_chunk4=chunked(s_idx),
                        pred_ridge=float(np.mean([ridge_pred[i] for i in sel])),
                        is_primary_plan=bool(mode == "evenly_spaced" and kk == min(max_views, n) and sel == primary_ids),
                        primary_ref_pred=ref))
        # timing (model forward only, cached views)
        ids0 = sorted(str(x) for x in d[d.dish_id == d.dish_id.iloc[0]]["image_id"])
        for K in K_LIST:
            kk = len(ids0) if K == "all" else int(K)
            sel = [idx[i] for i in ids0[:kk]]
            forward(sel)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                forward(sel)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            timing.append(dict(split=split, K=str(K), k_views=kk, neural_forward_ms=1000 * (time.perf_counter() - t0) / 10,
                               mean_view_load_ms=1000 * load_s, device=dev.type))
        frames.append(d)
    return pd.DataFrame(per_view), pd.DataFrame(subsets), pd.DataFrame(timing)


def met(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); e = p - y
    sst = ((y - y.mean()) ** 2).sum()
    return dict(n_dishes=len(y), mae_ml=float(np.abs(e).mean()), rmse_ml=float(np.sqrt((e ** 2).mean())),
                mape_pct=float(100 * np.mean(np.abs(e) / y)), bias_ml=float(e.mean()),
                r2=float(1 - (e ** 2).sum() / sst) if len(y) > 1 else np.nan)


def boot_ci(vals, seed=0, n=5000):
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    b = np.array([rng.choice(v, len(v)).mean() for _ in range(n)])
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


MODELS = {"neural": "EXP-011 Neural", "ridge": "EXP-010 Ridge", "blend50": "EXP-012 50/50 blend", "neural_chunk4": "EXP-011 Neural (chunked-4 avg)"}
KORD = {str(k): i for i, k in enumerate(K_LIST)}


def analyze(pv: pd.DataFrame, sub: pd.DataFrame, timing: pd.DataFrame, out: Path):
    DATA, FIG, LOGS = out / "data", out / "figures", out / "logs"
    for p in (DATA, FIG, LOGS):
        p.mkdir(parents=True, exist_ok=True)
    pv = pv.copy(); sub = sub.copy()
    pv["pred_blend50"] = 0.5 * pv.pred_neural_k1 + 0.5 * pv.pred_ridge
    sub["pred_blend50"] = 0.5 * sub.pred_neural + 0.5 * sub.pred_ridge

    # photos per dish
    counts = pv.groupby(["split", "dish_id", "food_class"]).agg(n_images=("image_id", "size")).reset_index()
    ang = pv.pivot_table(index=["split", "dish_id"], columns="camera_angle", values="image_id", aggfunc="size", fill_value=0).reset_index()
    counts = counts.merge(ang, on=["split", "dish_id"]).rename(columns={a: f"n_{a}" for a in ANGLES})
    counts.to_csv(DATA / "photos_per_dish.csv", index=False)

    # per-dish prediction per (K, protocol)
    rows = []
    for (split, dish, K), g in sub.groupby(["split", "dish_id", "K"]):
        base = dict(split=split, dish_id=dish, food_class=g.food_class.iloc[0], true_vol1_ml=g.true_vol1_ml.iloc[0],
                    n_images=int(g.n_images.iloc[0]), K=K, k_views=int(g.k_views.iloc[0]))
        for proto in ("random_avg", "evenly_spaced"):
            gg = g if proto == "random_avg" else g[g.selection != "random"]
            if gg.empty:
                continue
            rows.append({**base, "protocol": proto, "n_subsets": len(gg),
                         **{f"pred_{m}": float(gg[f"pred_{m}"].mean()) for m in ("neural", "ridge", "blend50", "neural_chunk4")},
                         "subset_mae_neural": float((gg.pred_neural - gg.true_vol1_ml).abs().mean()),
                         "mean_n_angles": float(gg.n_angles.mean())})
    pdish = pd.DataFrame(rows)
    for m in MODELS:
        pdish[f"abs_err_{m}"] = (pdish[f"pred_{m}"] - pdish.true_vol1_ml).abs()
    pdish = pdish.sort_values(["split", "protocol", "dish_id"], kind="stable")
    pdish["_o"] = pdish.K.map(KORD); pdish = pdish.sort_values(["split", "protocol", "_o", "dish_id"]).drop(columns="_o")
    pdish.to_csv(DATA / "per_dish_by_k.csv", index=False)
    sub.drop(columns=["primary_ref_pred"], errors="ignore").to_csv(DATA / "per_subset_predictions.csv", index=False)
    pv.to_csv(DATA / "per_image_k1_predictions.csv", index=False)

    # summary
    srows = []
    for (split, proto, K), g in pdish.groupby(["split", "protocol", "K"]):
        for m in MODELS:
            if m == "neural_chunk4" and int(g.k_views.iloc[0]) <= 4:
                continue
            lo, hi = boot_ci(g[f"abs_err_{m}"])
            srows.append(dict(split=split, protocol=proto, K=K, k_views=int(g.k_views.iloc[0]), model=MODELS[m],
                              n_subsets_per_dish_mean=float(g.n_subsets.mean()), **met(g.true_vol1_ml, g[f"pred_{m}"]),
                              mae_ci95_low_ml=lo, mae_ci95_high_ml=hi))
    summ = pd.DataFrame(srows); summ["_o"] = summ.K.map(KORD)
    summ = summ.sort_values(["split", "protocol", "_o", "model"]).drop(columns="_o")
    summ["marginal_gain_mae_ml"] = np.nan
    for key, g in summ.groupby(["split", "protocol", "model"]):
        prev = None
        for i in g.index:
            if prev is not None:
                summ.loc[i, "marginal_gain_mae_ml"] = prev - summ.loc[i, "mae_ml"]
            prev = summ.loc[i, "mae_ml"]
    summ.to_csv(DATA / "summary_by_k.csv", index=False)

    # per food
    frows = []
    for (split, proto, K, food), g in pdish.groupby(["split", "protocol", "K", "food_class"]):
        for m in MODELS:
            if m == "neural_chunk4" and int(g.k_views.iloc[0]) <= 4:
                continue
            frows.append(dict(split=split, protocol=proto, K=K, k_views=int(g.k_views.iloc[0]), food_class=food, model=MODELS[m], **met(g.true_vol1_ml, g[f"pred_{m}"])))
    pf = pd.DataFrame(frows); pf["_o"] = pf.K.map(KORD)
    pf = pf.sort_values(["split", "protocol", "food_class", "_o", "model"]).drop(columns="_o"); pf.to_csv(DATA / "per_food_by_k.csv", index=False)

    # sanity
    san = []
    e12 = REPO_ROOT / "report" / "experiments" / "EXP-012_neural_ridge_blend" / "data"
    ref_img = pd.read_csv(e12 / "per_image_predictions_test.csv") if (e12 / "per_image_predictions_test.csv").is_file() else None
    t = pv[pv.split == "test"]
    san.append(dict(check="test k1 pooled MAE neural (per-image forward)", value=float((t.pred_neural_k1 - t.true_vol1_ml).abs().mean()), expected=28.211139207675462))
    san.append(dict(check="test k1 pooled MAE neural (padded to max_views=4, EXP-011 path)", value=float((t.pred_neural_k1_padded - t.true_vol1_ml).abs().mean()), expected=28.211139207675462))
    san.append(dict(check="test k1 pooled MAE ridge", value=float((t.pred_ridge - t.true_vol1_ml).abs().mean()), expected=29.17116758262083))
    san.append(dict(check="test k1 pooled MAE 50/50", value=float((t.pred_blend50 - t.true_vol1_ml).abs().mean()), expected=24.309902555736905))
    pr = sub[sub.is_primary_plan & (sub.split == "test")]
    san.append(dict(check="test primary (K=4 evenly spaced) dish MAE neural", value=float((pr.pred_neural - pr.true_vol1_ml).abs().mean()), expected=24.819595336914062))
    if "primary_ref_pred" in pr.columns:
        san.append(dict(check="test primary dish MAE neural vs EXP-011 path (max abs diff)", value=float((pr.pred_neural - pr.primary_ref_pred).abs().max()), expected=0.0))
    san.append(dict(check="test primary dish MAE ridge", value=float((pr.pred_ridge - pr.true_vol1_ml).abs().mean()), expected=25.397233096036043))
    san.append(dict(check="test primary dish MAE 50/50", value=float((0.5 * pr.pred_neural + 0.5 * pr.pred_ridge - pr.true_vol1_ml).abs().mean()), expected=21.39157399264249))
    san = pd.DataFrame(san); san["abs_diff"] = (san.value - san.expected).abs(); san.to_csv(DATA / "sanity_checks.csv", index=False)
    print(san.round(6).to_string())

    # paired K vs K=1 (random_avg), per model
    prows = []
    for (split, proto), g in pdish.groupby(["split", "protocol"]):
        for m in ("neural", "ridge", "blend50"):
            base = g[g.K == "1"].set_index("dish_id")[f"abs_err_{m}"]
            for K in K_LIST[1:]:
                cur = g[g.K == str(K)].set_index("dish_id")[f"abs_err_{m}"]
                dd = (cur - base).dropna()
                lo, hi = boot_ci(dd)
                prows.append(dict(split=split, protocol=proto, model=MODELS[m], K=str(K), n_dishes=len(dd),
                                  mean_abs_err_change_vs_k1_ml=float(dd.mean()), ci95_low_ml=lo, ci95_high_ml=hi,
                                  n_improved=int((dd < 0).sum()), n_worse=int((dd > 0).sum())))
    paired = pd.DataFrame(prows); paired.to_csv(DATA / "paired_vs_k1.csv", index=False)

    # angles
    arows = []
    for (split, a), g in pv.groupby(["split", "camera_angle"]):
        for m in ("neural_k1", "ridge", "blend50"):
            arows.append(dict(split=split, K=1, angle_condition=a, model=MODELS[m.replace("_k1", "")], **met(g.true_vol1_ml, g[f"pred_{m}"]), n_images=len(g)))
    for (split, K), g in sub[sub.K == "2"].groupby(["split", "K"]):
        g = g.assign(cond=np.where(g.n_angles >= 2, "mixed_angles", "same_angle"),
                     pred_blend50=0.5 * g.pred_neural + 0.5 * g.pred_ridge)
        for cond, gg in g.groupby("cond"):
            # average subset errors per dish, then mean over dishes
            for m in ("neural", "ridge", "blend50"):
                per = gg.assign(ae=(gg[f"pred_{m}"] - gg.true_vol1_ml).abs()).groupby("dish_id").ae.mean()
                arows.append(dict(split=split, K=2, angle_condition=cond, model=MODELS[m], n_dishes=len(per),
                                  mae_ml=float(per.mean()), n_subsets=len(gg)))
    ang_df = pd.DataFrame(arows); ang_df.to_csv(DATA / "angle_analysis.csv", index=False)

    # vol3
    dishes = pd.read_csv(ML_ROOT / "data_manifest" / "dishes.csv")[["dish_id", "vol3_real_ml", "use_for_volume_real"]]
    rat = pd.read_csv(REPO_ROOT / "report" / "experiments" / "EXP-011_neural_ruler_depth" / "data" / "diagnostics" / "vol3_ratios_train_only.csv").set_index("food_class")
    v3 = []
    q = pdish.merge(dishes, on="dish_id")
    q = q[(pd.to_numeric(q.use_for_volume_real, errors="coerce") == 1) & q.vol3_real_ml.notna()]
    for (split, proto, K), g in q.groupby(["split", "protocol", "K"]):
        for rc in ("median_ratio", "ratio_of_means"):
            r = g.food_class.map(rat[rc])
            for m in ("neural", "ridge", "blend50"):
                v3.append(dict(split=split, protocol=proto, K=K, ratio=rc, model=MODELS[m], **met(g.vol3_real_ml, g[f"pred_{m}"] * r)))
    v3 = pd.DataFrame(v3); v3["_o"] = v3.K.map(KORD); v3 = v3.sort_values(["split", "protocol", "ratio", "_o", "model"]).drop(columns="_o")
    v3.to_csv(DATA / "vol3_by_k.csv", index=False)
    timing.to_csv(DATA / "inference_timing.csv", index=False)

    figures(summ, pf, FIG)
    for f in DATA.glob("*.csv"):
        df = pd.read_csv(f); assert_no_private_columns(df)
        bad = [c for c in df.columns if "path" in c.lower() or c.lower() in ("source", "note")]
        assert not bad, (f, bad)
    return summ, pdish


def figures(summ, pf, FIG):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    labels = [str(k) for k in K_LIST]; xs = np.arange(len(labels))
    col = {"EXP-011 Neural": "#1f77b4", "EXP-010 Ridge": "#8c8c8c", "EXP-012 50/50 blend": "#ff7f0e"}
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
    for r, proto in enumerate(("random_avg", "evenly_spaced")):
        for c, split in enumerate(("val", "test")):
            ax = axs[r, c]
            for m, cc in col.items():
                g = summ[(summ.split == split) & (summ.protocol == proto) & (summ.model == m)].set_index("K").loc[labels]
                ax.plot(xs, g.mae_ml, "-o", color=cc, label=m, ms=4)
            ax.fill_between(xs, g.mae_ci95_low_ml, g.mae_ci95_high_ml, color=cc, alpha=0.10, lw=0)
            if proto == "evenly_spaced":
                ax.axvline(3, color="k", ls=":", lw=0.8)
            nd = int(summ[(summ.split == split)].n_dishes.max())
            ax.set_title(f"{split} ({nd} dishes): {'random subsets, averaged per dish' if proto == 'random_avg' else 'evenly spaced selection'}")
            ax.axvspan(-0.4, 2.4, color="#2ca02c", alpha=0.06, lw=0)
            ax.set_xticks(xs); ax.set_xticklabels(labels); ax.set_ylabel("Dish MAE (mL)")
            ax.set_ylim(bottom=0)
    for ax in axs[1]:
        ax.set_xlabel("Number of photos K")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.suptitle("EXP-013: dish MAE vs number of photos", y=0.99)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(FIG / "mae_vs_photo_count.png", dpi=300); fig.savefig(FIG / "mae_vs_photo_count.svg"); plt.close(fig)

    foods = sorted(pf.food_class.unique())
    fig, axs = plt.subplots(1, len(foods), figsize=(4.2 * len(foods), 4.8), sharey=True)
    for ax, food in zip(axs, foods):
        for m, cc in col.items():
            g = pf[(pf.split == "test") & (pf.protocol == "random_avg") & (pf.food_class == food) & (pf.model == m)].set_index("K").loc[labels]
            ax.plot(xs, g.mae_ml, "-o", color=cc, label=m, ms=4)
        nd = int(pf[(pf.split == "test") & (pf.food_class == food)].n_dishes.max())
        ax.set_title(f"{food} (n={nd} test dishes)"); ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=9)
        ax.axvspan(-0.4, 2.4, color="#2ca02c", alpha=0.06, lw=0)
        ax.set_xlabel("Number of photos K"); ax.set_ylim(bottom=0)
    axs[0].set_ylabel("Test dish MAE (mL)")
    h, l = axs[0].get_legend_handles_labels()
    fig.suptitle("EXP-013: per-food test MAE vs number of photos (random subsets)", y=0.99)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(FIG / "per_food_mae_vs_photo_count.png", dpi=300); fig.savefig(FIG / "per_food_mae_vs_photo_count.svg"); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    t0 = time.perf_counter()
    pv, sub, timing = predict()
    summ, _ = analyze(pv, sub, timing, out)
    import torch, sklearn
    meta = dict(experiment="EXP-013_multiview_count", finished_tehran=datetime.now(TEHRAN).strftime("%Y-%m-%d %H:%M:%S (Asia/Tehran)"),
                seed=SEED, n_random_subsets=N_RANDOM, k_list=[str(k) for k in K_LIST], volume_target="vol1_visual_ml",
                device="cuda" if torch.cuda.is_available() else "cpu", gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                python=platform.python_version(), torch=torch.__version__, sklearn=sklearn.__version__,
                wall_clock_s=round(time.perf_counter() - t0, 1),
                neural_max_views_training=4, neural_k_gt_4="native attention pooling over all K views (extrapolation) plus chunked-4 average")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "logs" / "run_meta.json").write_text(json.dumps(meta, indent=1))
    show = summ[summ.protocol == "random_avg"].pivot_table(index=["split", "K"], columns="model", values="mae_ml")
    print(show.round(3).to_string())
    print("wrote", out.relative_to(REPO_ROOT) if out.is_relative_to(REPO_ROOT) else out)


if __name__ == "__main__":
    main()
