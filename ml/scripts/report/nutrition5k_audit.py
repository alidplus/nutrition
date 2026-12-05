"""Nutrition5k dataset audit (EXP-001 + datasets/nutrition5k card).

Stage A  read the processed manifests / sanity_report.json on the HDD  -> CSV tables under report/datasets/nutrition5k/data/
Stage B  read ONLY those CSVs                                         -> figures under report/datasets/nutrition5k/figures/
Cross-checks against numbers recorded earlier in sanity_report.json are printed and saved to logs/crosscheck.csv.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _common import COLORS, DATASETS, N5K, provenance, save_fig, style, write_csv, write_json

OUT = DATASETS / "nutrition5k"
DATA, FIG, LOG = OUT / "data", OUT / "figures", OUT / "logs"
PROC = N5K / "processed"
VARS = ["calories", "mass", "fat", "carb", "protein", "num_ingrs"]
UNITS = {"calories": "kcal", "mass": "g", "fat": "g", "carb": "g", "protein": "g", "num_ingrs": "count"}
NAMES = {"calories": "Calories (kcal)", "mass": "Mass (g)", "fat": "Fat (g)", "carb": "Carbohydrate (g)",
         "protein": "Protein (g)", "num_ingrs": "Ingredients per dish (count)"}
# Table 3 of Thames et al., CVPR 2021 (arXiv:2103.03375v2): "Baseline" row = always predict the mean. (MAE, %MAE)
PAPER_BASELINE = {"calories": (150.8, 60.2), "mass": (124.6, 58.5), "fat": (8.2, 67.6), "carb": (12.5, 62.1), "protein": (10.5, 62.1)}
PAPER_TABLE2_MEAN = {"calories": 255, "mass": 215, "fat": 12.7, "carb": 19.4, "protein": 18.0}


def stage_a() -> None:
    allr = pd.read_csv(PROC / "dishes_overhead_all.csv")
    train = pd.read_csv(PROC / "train_overhead.csv")
    test = pd.read_csv(PROC / "test_overhead.csv")
    gt = pd.read_csv(PROC / "groundtruth_test_overhead.csv", header=None,
                     names=["dish_id", "calories", "mass", "fat", "carb", "protein"])
    rep = json.load(open(PROC / "sanity_report.json"))
    shutil.copyfile(PROC / "sanity_report.json", LOG / "sanity_report.json")  # raw record, unmodified
    cross: list[dict] = []

    def check(name, ours, theirs, tol=1e-9):
        cross.append({"check": name, "recomputed": ours, "recorded_earlier": theirs,
                      "match": bool(abs(float(ours) - float(theirs)) <= tol * max(1.0, abs(float(theirs))))})

    # ---- per-dish values
    d = allr[["dish_id", "split", "cafe", "calories", "mass", "fat", "carb", "protein", "num_ingrs", "depth_nonzero_ratio",
              "depth_min_nz", "depth_max", "depth_mean_nz", "images_ok"]].copy()
    d["split"] = d["split"].fillna("unassigned")
    d.loc[~d["dish_id"].isin(set(train.dish_id) | set(test.dish_id)), "split"] = "unassigned"
    d = d.rename(columns={"calories": "calories_kcal", "mass": "mass_g", "fat": "fat_g", "carb": "carb_g", "protein": "protein_g",
                          "num_ingrs": "num_ingrs_count", "depth_min_nz": "depth_min_nonzero_raw", "depth_max": "depth_max_raw",
                          "depth_mean_nz": "depth_mean_nonzero_raw"})
    d["atwater_kcal"] = 4 * d["protein_g"] + 4 * d["carb_g"] + 9 * d["fat_g"]
    ev = d["calories_kcal"] > 0
    d["atwater_rel_diff"] = np.where(ev, (d["calories_kcal"] - d["atwater_kcal"]).abs() / d["calories_kcal"].where(ev, 1), np.nan)
    write_csv(DATA / "dish_values.csv", d.round(6).to_dict("records"))
    check("n overhead dishes", len(d), rep["manifests"]["dishes_overhead_all"])
    check("n train", (d.split == "train").sum(), rep["manifests"]["train_overhead"])
    check("n test", (d.split == "test").sum(), rep["manifests"]["test_overhead"])
    check("n unassigned", (d.split == "unassigned").sum(), rep["manifests"]["unassigned_overhead"])
    check("atwater median rel diff (all overhead, kcal>0)", d.atwater_rel_diff.median(), rep["nutrition"]["overhead_all"]["atwater"]["median_rel_diff"], 1e-6)
    check("test: groundtruth_test_overhead.csv equals test_overhead.csv values",
          float(np.abs(gt.set_index("dish_id").loc[test.dish_id, ["calories", "mass", "fat", "carb", "protein"]].values
                       - test[["calories", "mass", "fat", "carb", "protein"]].values).max()), 0.0, 1e-5)

    # ---- split / cafe counts
    sc = d.groupby(["split", "cafe"]).size().rename("n_dishes").reset_index()
    write_csv(DATA / "overhead_split_cafe_counts.csv", sc.to_dict("records"))
    sp = rep["splits"]["per_split"]
    rows = [{"id_list": k, "n_ids": rep["splits"]["split_sizes"][k], "in_overhead": v["in_overhead"],
             "missing_overhead_folder": v["missing_overhead_folder"], "cafe1": v["cafe1"], "cafe2": v["cafe2"]} for k, v in sp.items()]
    rows.append({"id_list": "dish_ids_all", "n_ids": rep["splits"]["dish_ids_all"], "in_overhead": rep["splits"]["overhead"]["folders"],
                 "missing_overhead_folder": rep["splits"]["metadata_dishes_without_overhead"], "cafe1": rep["metadata"]["cafe1"], "cafe2": rep["metadata"]["cafe2"]})
    write_csv(DATA / "official_split_counts.csv", rows)
    write_csv(DATA / "manifest_counts.csv", [{"manifest": k, "n_dishes": v} for k, v in rep["manifests"].items()])
    excl = [{"dish_id": "(3 ids, see sanity_report.json)", "list": "depth_train_ids", "reason": "no overhead folder", "n": 3},
            {"dish_id": "dish_1564159636", "list": "depth_train_ids", "reason": "depth_raw.png is 0 bytes (rgb.png intact)", "n": 1}]
    write_csv(DATA / "excluded_from_train_overhead.csv", excl)

    # ---- summary stats
    stats = []
    for sname, sub in [("train", d[d.split == "train"]), ("test", d[d.split == "test"]), ("unassigned_cafe2_etc", d[d.split == "unassigned"]), ("all_overhead", d)]:
        for v in VARS:
            col = {"num_ingrs": "num_ingrs_count"}.get(v, f"{v}_{'kcal' if v == 'calories' else 'g'}")
            x = sub[col].astype(float)
            stats.append({"split": sname, "variable": v, "unit": UNITS[v], "n": int(x.count()), "mean": x.mean(), "std": x.std(ddof=1),
                          "min": x.min(), "p5": x.quantile(.05), "median": x.median(), "p95": x.quantile(.95), "max": x.max(),
                          "n_zero": int((x == 0).sum())})
    st = pd.DataFrame(stats)
    write_csv(DATA / "summary_stats.csv", st.round(4).to_dict("records"))
    s = rep["summary_stats"]
    for v in VARS:
        check(f"train mean {v}", st[(st.split == "train") & (st.variable == v)]["mean"].iloc[0], s["train_overhead"][v]["mean"], 1e-6)
        check(f"test mean {v}", st[(st.split == "test") & (st.variable == v)]["mean"].iloc[0], s["test_overhead"][v]["mean"], 1e-6)

    # ---- histograms (shared bins train/test, range 0..p99 of train+test; overflow counted)
    hist = []
    tt = d[d.split.isin(["train", "test"])]
    for v in VARS:
        col = {"num_ingrs": "num_ingrs_count"}.get(v, f"{v}_{'kcal' if v == 'calories' else 'g'}")
        hi = float(np.ceil(tt[col].quantile(.99)))
        edges = np.arange(0, hi + 2, 1.0) if v == "num_ingrs" else np.linspace(0, hi, 41)
        for sname in ("train", "test"):
            x = d.loc[d.split == sname, col].astype(float).values
            c, _ = np.histogram(x, bins=edges)
            for i in range(len(c)):
                hist.append({"variable": v, "unit": UNITS[v], "split": sname, "bin_left": edges[i], "bin_right": edges[i + 1], "count": int(c[i]),
                             "fraction_of_split": c[i] / len(x), "n_split": len(x), "n_above_range": int((x >= edges[-1]).sum())})
    write_csv(DATA / "hist_bins.csv", hist)

    # ---- Atwater summary
    at = []
    for sname, sub in [("train", d[d.split == "train"]), ("test", d[d.split == "test"]), ("all_overhead", d)]:
        e = sub[sub.calories_kcal > 0]
        r = e.atwater_rel_diff
        at.append({"split": sname, "n_evaluated_kcal_gt_0": len(e), "n_excluded_kcal_eq_0": len(sub) - len(e), "median_rel_diff": r.median(),
                   "mean_rel_diff": r.mean(), "n_rel_diff_gt_25pct": int((r > .25).sum()),
                   "n_abs_diff_gt_50kcal": int(((e.calories_kcal - e.atwater_kcal).abs() > 50).sum())})
    write_csv(DATA / "atwater_summary.csv", pd.DataFrame(at).round(5).to_dict("records"))
    check("atwater train median", at[0]["median_rel_diff"], rep["nutrition"]["train_overhead"]["atwater"]["median_rel_diff"], 1e-6)
    check("atwater test median", at[1]["median_rel_diff"], rep["nutrition"]["test_overhead"]["atwater"]["median_rel_diff"], 1e-6)

    # ---- image integrity (from sanity_report: per-file decode checks done by prepare_manifest.py)
    ii = []
    for f, v in rep["images"]["per_file"].items():
        ii.append({"file": f, "present": v["present"], "decodes_ok": v["ok_decode"], "zero_byte": v["zero_byte"], "bad": v["bad"],
                   "size_hist": json.dumps(v["size_hist"]), "pixel_mode_hist": json.dumps(v["mode_hist"]),
                   "bytes_min": v["bytes"]["min"], "bytes_median": v["bytes"]["median"], "bytes_mean": round(v["bytes"]["mean"], 1),
                   "bytes_max": v["bytes"]["max"]})
    write_csv(DATA / "image_integrity.csv", ii)
    dn = rep["images"]["depth_raw"]["nonzero_ratio"]
    x = d["depth_nonzero_ratio"].dropna()
    check("depth nonzero_ratio mean", x.mean(), dn["mean"], 1e-6)
    sat = d["depth_max_raw"] == 65535
    write_csv(DATA / "depth_summary.csv", [
        {"metric": "n_depth_images_decoded", "value": int(x.count())},
        {"metric": "nonzero_ratio_mean", "value": x.mean()}, {"metric": "nonzero_ratio_median", "value": x.median()},
        {"metric": "nonzero_ratio_min", "value": x.min()}, {"metric": "nonzero_ratio_max", "value": x.max()},
        {"metric": "n_images_with_65535_saturation", "value": int(sat.sum())},
        {"metric": "depth_mean_nonzero_raw_median (units 1e-4 m)", "value": d["depth_mean_nonzero_raw"].median()}])

    # ---- zero-label quirk
    zq = d.assign(zero_cal=d.calories_kcal == 0).groupby(["cafe", "split"]).agg(n_dishes=("dish_id", "size"), n_zero_calorie=("zero_cal", "sum")).reset_index()
    write_csv(DATA / "zero_calorie_by_cafe.csv", zq.to_dict("records"))

    # ---- ingredients
    ing = allr[allr.dish_id.isin(set(d.dish_id))].copy()
    names = ing["ingredient_names"].fillna("").str.split("|").explode()
    top = names.value_counts().head(25).rename_axis("ingredient").reset_index(name="n_dishes_containing")
    top["fraction_of_overhead_dishes"] = top["n_dishes_containing"] / len(ing)
    write_csv(DATA / "top25_ingredients_by_dish_count.csv", top.round(5).to_dict("records"))

    # ---- baselines
    ours = []
    for pred_name, fn in [("mean_of_train", lambda tr, te: tr.mean()), ("median_of_train", lambda tr, te: tr.median()),
                          ("mean_of_test (oracle constant)", lambda tr, te: te.mean())]:
        for v in PAPER_BASELINE:
            col = f"{v}_{'kcal' if v == 'calories' else 'g'}"
            tr, te = d.loc[d.split == "train", col].astype(float), d.loc[d.split == "test", col].astype(float)
            p = fn(tr, te)
            mae = float((te - p).abs().mean())
            ours.append({"source": "ours (507 depth_test overhead dishes)", "predictor": pred_name, "variable": v, "unit": UNITS[v],
                         "constant_prediction": p, "mae": mae, "mae_pct_of_test_mean": 100 * mae / te.mean(), "n_test": len(te)})
    for v, (m, pc) in PAPER_BASELINE.items():
        ours.append({"source": "paper Table 3 'Baseline' (Nutri-Test, details not specified)", "predictor": "always predicts the mean",
                     "variable": v, "unit": UNITS[v], "constant_prediction": np.nan, "mae": m, "mae_pct_of_test_mean": pc, "n_test": np.nan})
    bl = pd.DataFrame(ours)
    write_csv(DATA / "baseline_mae_vs_paper.csv", bl.round(4).to_dict("records"))
    b = rep["baseline_inprocess"]["mean_of_train"]
    for v in PAPER_BASELINE:
        row = bl[(bl.predictor == "mean_of_train") & (bl.variable == v)].iloc[0]
        check(f"baseline mean_of_train {v} MAE", row.mae, b[f"{v}_MAE"], 1e-6)
        check(f"baseline mean_of_train {v} %MAE", row.mae_pct_of_test_mean, b[f"{v}_MAE_%"], 1e-6)
    write_csv(DATA / "paper_table2_vs_ours_means.csv", [
        {"variable": v, "unit": UNITS[v], "paper_table2_mean_whole_dataset": PAPER_TABLE2_MEAN[v],
         "ours_train_overhead_mean": st[(st.split == "train") & (st.variable == v)]["mean"].iloc[0],
         "ours_test_overhead_mean": st[(st.split == "test") & (st.variable == v)]["mean"].iloc[0]} for v in PAPER_TABLE2_MEAN])
    cc = pd.DataFrame(cross)
    write_csv(LOG / "crosscheck_vs_sanity_report.csv", cc.to_dict("records"))
    print(f"cross-checks: {int(cc.match.sum())}/{len(cc)} match")
    if not cc.match.all():
        print(cc[~cc.match].to_string())
    write_json(LOG / "provenance.json", provenance("ml/scripts/report/nutrition5k_audit.py"))


def colname(v):
    return {"num_ingrs": "num_ingrs_count"}.get(v, f"{v}_{'kcal' if v == 'calories' else 'g'}")


def stage_b() -> None:
    style()
    d = pd.read_csv(DATA / "dish_values.csv")
    h = pd.read_csv(DATA / "hist_bins.csv")
    # 1 split counts
    sc = pd.read_csv(DATA / "overhead_split_cafe_counts.csv")
    piv = sc.pivot(index="split", columns="cafe", values="n_dishes").fillna(0).reindex(["train", "test", "unassigned"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    bottom = np.zeros(len(piv))
    for cafe in piv.columns:
        ax[0].bar(piv.index, piv[cafe], bottom=bottom, color=COLORS[f"cafe{cafe}"], label=f"cafe{cafe}")
        bottom += piv[cafe].values
    for i, t in enumerate(bottom):
        ax[0].text(i, t + 20, f"{int(t)}", ha="center")
    ax[0].set(title="Overhead (RGB-D) dishes used in this project", ylabel="dishes (count)"); ax[0].legend()
    o = pd.read_csv(DATA / "official_split_counts.csv").set_index("id_list")
    lists = ["depth_train_ids", "depth_test_ids", "rgb_train_ids", "rgb_test_ids"]
    x = np.arange(len(lists)); w = .38
    ax[1].bar(x - w / 2, o.loc[lists, "n_ids"], w, label="ids in official list", color="#9ecae1")
    ax[1].bar(x + w / 2, o.loc[lists, "in_overhead"], w, label="of which have overhead images", color="#3182bd")
    for i, l in enumerate(lists):
        ax[1].text(i - w / 2, o.loc[l, "n_ids"] + 40, int(o.loc[l, "n_ids"]), ha="center", fontsize=8)
        ax[1].text(i + w / 2, o.loc[l, "in_overhead"] + 40, int(o.loc[l, "in_overhead"]), ha="center", fontsize=8)
    ax[1].set_xticks(x, [l.replace("_ids", "") for l in lists]); ax[1].set(title="Official split lists", ylabel="dishes (count)"); ax[1].legend()
    save_fig(fig, FIG, "split_counts")
    # 2 histograms
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, v in zip(axes.ravel(), ["calories", "mass", "fat", "carb", "protein", "num_ingrs"]):
        for s in ("train", "test"):
            q = h[(h.variable == v) & (h.split == s)]
            ax.bar(q.bin_left, q.fraction_of_split, width=(q.bin_right - q.bin_left), align="edge", alpha=.55, color=COLORS[s],
                   label=f"{s} (n={int(q.n_split.iloc[0])})")
        ax.set(xlabel=NAMES[v], ylabel="fraction of split"); ax.legend()
        ov = h[(h.variable == v)].groupby("split").n_above_range.first()
        ax.set_title(f"{v}  (above range: train {ov['train']}, test {ov['test']})", fontsize=9)
    fig.suptitle("Nutrition5k overhead subset: label distributions, train vs test (x-range cut at the 99th percentile)")
    fig.tight_layout(); save_fig(fig, FIG, "distributions_hist")
    # 3 boxplots
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for ax, v in zip(axes.ravel(), ["calories", "mass", "fat", "carb", "protein", "num_ingrs"]):
        data = [d.loc[d.split == s, colname(v)].dropna() for s in ("train", "test")]
        bp = ax.boxplot(data, tick_labels=[f"train\n(n={len(data[0])})", f"test\n(n={len(data[1])})"], patch_artist=True, showmeans=True, whis=(5, 95))
        for p, s in zip(bp["boxes"], ("train", "test")):
            p.set_facecolor(COLORS[s]); p.set_alpha(.5)
        ax.set_ylabel(NAMES[v])
    fig.suptitle("Box = quartiles, whiskers = 5th-95th percentile, triangle = mean (outliers not drawn)")
    fig.tight_layout(); save_fig(fig, FIG, "distributions_box")
    # 4 Atwater
    e = d[d.calories_kcal > 0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for s, m in (("train", "o"), ("test", "s"), ("unassigned", "^")):
        q = e[e.split == s]
        if len(q):
            ax[0].scatter(q.atwater_kcal, q.calories_kcal, s=7, alpha=.5, marker=m, label=f"{s} (n={len(q)})", color=COLORS.get(s, "#7f7f7f"))
    lim = e[["atwater_kcal", "calories_kcal"]].max().max()
    ax[0].plot([0, lim], [0, lim], "k--", lw=1, label="y = x")
    ax[0].set(xlabel="Atwater estimate 4*(protein+carb)+9*fat (kcal)", ylabel="recorded dish calories (kcal)",
              title=f"Calories vs macronutrient energy\n({int((d.calories_kcal == 0).sum())} dishes with 0 kcal label excluded)"); ax[0].legend()
    ax[1].hist(e.atwater_rel_diff.clip(upper=1), bins=50, color="#6baed6")
    ax[1].axvline(e.atwater_rel_diff.median(), color="k", ls="--", label=f"median {e.atwater_rel_diff.median():.3f}")
    ax[1].set(xlabel="|recorded - Atwater| / recorded (clipped at 1)", ylabel="dishes (count)", title="Relative inconsistency"); ax[1].legend()
    save_fig(fig, FIG, "atwater_consistency")
    # 5 depth
    x = d["depth_nonzero_ratio"].dropna()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].hist(x, bins=50, color="#74c476"); ax[0].axvline(x.median(), color="k", ls="--", label=f"median {x.median():.3f}")
    ax[0].set(xlabel="fraction of pixels with valid depth (non-zero)", ylabel="images (count)", title=f"depth_raw.png validity (n={len(x)})"); ax[0].legend()
    sat = d.dropna(subset=["depth_max_raw"])
    ax[1].hist(sat.depth_mean_nonzero_raw, bins=50, color="#fd8d3c")
    ax[1].set(xlabel="mean non-zero raw depth value (1e-4 m units)", ylabel="images (count)", title="Typical camera-to-surface distance")
    save_fig(fig, FIG, "depth_validity")
    # 6 baseline vs paper
    b = pd.read_csv(DATA / "baseline_mae_vs_paper.csv")
    vs = ["calories", "mass", "fat", "carb", "protein"]
    series = [("paper Table 3 'Baseline' (Nutri-Test, details not specified)", "paper", "paper (always-mean)"),
              ("ours (507 depth_test overhead dishes)|mean_of_train", "ours", "ours: mean of train"),
              ("ours (507 depth_test overhead dishes)|median_of_train", "#9ecae1", "ours: median of train")]
    fig, ax = plt.subplots(figsize=(8.5, 4.2)); w = .26
    for i, (key, col, lab) in enumerate(series):
        src, _, pred = key.partition("|")
        q = b[(b.source == src) & ((b.predictor == pred) if pred else True)].set_index("variable").loc[vs]
        bars = ax.bar(np.arange(len(vs)) + (i - 1) * w, q.mae_pct_of_test_mean, w, label=lab, color=COLORS.get(col, col))
        ax.bar_label(bars, fmt="%.1f", fontsize=7)
    ax.set_xticks(range(len(vs)), vs); ax.set(ylabel="MAE as % of test-set mean", title="Constant-prediction baseline: ours vs paper Table 3\n(different test subsets: not identical)"); ax.legend()
    save_fig(fig, FIG, "baseline_vs_paper")
    # 7 top ingredients
    t = pd.read_csv(DATA / "top25_ingredients_by_dish_count.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 6)); ax.barh(t.ingredient, t.n_dishes_containing, color="#8c6bb1")
    ax.set(xlabel="dishes containing ingredient (count, of 3,490 overhead dishes)", title="25 most frequent ingredients (by dish count)")
    save_fig(fig, FIG, "top_ingredients")


if __name__ == "__main__":
    for p in (DATA, FIG, LOG):
        p.mkdir(parents=True, exist_ok=True)
    stage_a()
    stage_b()
