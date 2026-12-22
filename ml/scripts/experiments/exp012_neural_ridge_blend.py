"""EXP-012: leakage-free blend of EXP-011 neural Stage 2 and EXP-010 Ridge.

    cd ml && uv run python scripts/experiments/exp012_neural_ridge_blend.py

Predicts vol1 for val and test with both models (Ridge fit on train only), picks blend
weights on val only, evaluates once on test (test sweep is diagnostic only), and writes
CSVs, PNG/SVG figures and logs/summary.json under report/experiments/EXP-012_neural_ridge_blend/.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ML_ROOT.parent
sys.path.insert(0, str(ML_ROOT / "src"))

DEFAULT_OUT = REPO_ROOT / "report" / "experiments" / "EXP-012_neural_ridge_blend"
SEED = 42


def predict():
    import torch
    from nutrition_ml import exp010_depth as e10
    from nutrition_ml import exp011_neural_ruler_depth as e11
    from nutrition_ml.config import class_space, load_config
    from nutrition_ml.data.dataset import MultiViewVolumeDataset
    from nutrition_ml.eval_baselines import dish_view_plans, load_eval_manifest
    from nutrition_ml.exp009_plate_ruler import camera_angle_label
    from nutrition_ml.models.volume_net import model_from_checkpoint

    SEED=42
    # ---------- Ridge (EXP-010) ----------
    cfg10=load_config(e10.DEFAULT_CONFIG); cls10=class_space(cfg10)
    df=e10.load_split_manifest(Path(e10.DEFAULT_MANIFEST), cls10)
    tables=e10.load_container_tables(Path(e10.DEFAULT_DISHES))
    crop_pad=float(cfg10.preprocess.crop_pad); thr=int(cfg10.preprocess.mask_threshold)
    backend="dav2_small"; depth_root=Path(e10.DEFAULT_DEPTH_CACHE); icache=Path(e10.DEFAULT_CACHE_DIR)
    def collect(split_df):
        rows=[]
        for rec in split_df.to_dict("records"):
            files=e10.resolve_view_files(rec, icache)
            rec_paths={**rec, **{k:str(v) for k,v in files.items()}}
            feats=e10.extract_row_features(rec_paths, crop_pad, thr, tables)
            dp=e10.cache_path_for(backend, str(rec["image_id"]), cache_root=depth_root)
            dm, meta=e10.load_depth_map(dp)
            dish, food=e10._read_masks(files)
            kind=str(meta.get("output_kind") or "disparity")
            mm={n: float(feats["metric"][i]) for i,n in enumerate(e10.METRIC_FEATURE_NAMES)}
            dv,_,_=e10.extract_depth_features(dm, dish, food, output_kind=kind, threshold=thr,
                px_per_mm=mm.get("px_per_mm"), food_area_cm2_deproj=mm.get("food_area_cm2_deproj"),
                container_inner_depth_mm=mm.get("container_inner_depth_mm"),
                camera_elevation_sin=mm.get("camera_elevation_sin"), camera_elevation_cos=mm.get("camera_elevation_cos"))
            rows.append({**rec, **feats, "depth": dv})
        return rows
    MN="geo14_plus_ruler_plus_depth_ridge"
    vec=lambda r: e10._model_vector(MN, r["geo"], r["metric"], r["depth"], r["food_class"], r["plate_type"])
    train_rows=collect(df[df.split=="train"])
    y=np.asarray([float(r["volume_ml"]) for r in train_rows])
    scaler, ridge = e10.fit_ridge_train_only(np.stack([vec(r) for r in train_rows]), y, alpha=e10.RIDGE_ALPHA)
    img_rows=[]; dish_rows=[]
    for split in ("val","test"):
        sdf=df[df.split==split].copy()
        assert not (set(sdf.dish_id) & set(df[df.split=="train"].dish_id))
        rows=collect(sdf); by={str(r["image_id"]):r for r in rows}
        for r in rows:
            img_rows.append(dict(split=split, model="ridge", image_id=str(r["image_id"]), dish_id=str(r["dish_id"]), food_class=r["food_class"], plate_type=r["plate_type"], camera_angle=camera_angle_label(str(r["image_id"])), true_vol1_ml=float(r["volume_ml"]), pred_ml=float(e10.predict_ridge(scaler, ridge, vec(r).reshape(1,-1))[0])))
        plans=dish_view_plans(sdf, max_views=int(cfg10.volume.max_views), seed=SEED, n_random_subsets=0)
        prim={p["dish_id"]:p for p in plans if p["view_mode"]=="primary_evenly_spaced"}
        for did, meta in e10.dish_table(sdf).set_index("dish_id").iterrows():
            ps=[float(e10.predict_ridge(scaler, ridge, vec(by[i]).reshape(1,-1))[0]) for i in prim[str(did)]["image_ids"]]
            dish_rows.append(dict(split=split, model="ridge", dish_id=str(did), food_class=meta["food_class"], plate_type=meta["plate_type"], n_images=int(meta["n_images"]), n_views_used=len(ps), true_vol1_ml=float(meta["volume_ml"]), pred_ml=float(np.mean(ps))))
    print("ridge done")
    # ---------- Neural (EXP-011) ----------
    cfg=load_config(e11.DEFAULT_CONFIG); classes=class_space(cfg)
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck=torch.load(e11.DEFAULT_RUN_DIR/"best.pt", map_location="cpu", weights_only=False)
    model=model_from_checkpoint(ck).to(dev).eval(); n_geo=int(model.geo_mean.numel()); assert n_geo==48
    man=e11.DEFAULT_RUN_DIR/"manifest_with_splits.csv"
    for split in ("val","test"):
        d=load_eval_manifest(man, classes, split=split)
        common=dict(img_size=int(ck.get("img_size", cfg.preprocess.img_size)), max_views=int(ck.get("max_views", cfg.volume.max_views)),
            crop_pad=float(ck.get("crop_pad", cfg.preprocess.crop_pad)), mask_threshold=int(ck.get("mask_threshold", cfg.preprocess.mask_threshold)),
            use_cache=True, use_plate_ruler=True, dishes_csv=Path(e11.DEFAULT_DISHES), use_depth_features=True,
            depth_cache=e11.PROJECT_ROOT/"cache"/"depth", depth_backend="dav2_small")
        ds=MultiViewVolumeDataset(d, mode="single", **common)
        kp=e11._predict_dataset(model, ds, dev)
        for (dish, views), p in zip(ds.items, kp):
            r=d.iloc[views[0]]
            img_rows.append(dict(split=split, model="neural", image_id=str(r["image_id"]), dish_id=str(r["dish_id"]), food_class=str(r["food_class"]), plate_type=str(r["plate_type"]), camera_angle=camera_angle_label(str(r["image_id"])), true_vol1_ml=float(r["volume_ml"]), pred_ml=float(p)))
        plans=dish_view_plans(d, max_views=common["max_views"], seed=SEED, n_random_subsets=0)
        prim={p["dish_id"]:p for p in plans if p["view_mode"]=="primary_evenly_spaced"}
        idx={str(d.iloc[i]["image_id"]):i for i in range(len(d))}
        V=common["max_views"]; S=common["img_size"]
        for did, meta in d.groupby("dish_id", sort=True):
            vi=[idx[i] for i in prim[str(did)]["image_ids"] if i in idx]
            im=np.zeros((1,V,5,S,S),np.uint8); geo=np.zeros((1,V,n_geo),np.float32); vm=np.zeros((1,V),np.float32); fi=np.zeros((1,V),np.int64); pi=np.zeros((1,V),np.int64)
            for j,k in enumerate(vi[:V]):
                crop,f=ds.view(k); im[0,j]=crop.transpose(2,0,1); geo[0,j]=f; vm[0,j]=1; rr=d.iloc[k]; fi[0,j]=int(rr["food_idx"]); pi[0,j]=int(rr["plate_idx"])
            with torch.no_grad():
                v,*_=model(*(torch.from_numpy(a).to(dev) for a in (im,geo,fi,pi,vm)))
            dish_rows.append(dict(split=split, model="neural", dish_id=str(did), food_class=str(meta["food_class"].iloc[0]), plate_type=str(meta["plate_type"].iloc[0]), n_images=int(len(meta)), n_views_used=len(vi[:V]), true_vol1_ml=float(meta["volume_ml"].iloc[0]), pred_ml=float(v.reshape(-1)[0].cpu())))
    return pd.DataFrame(img_rows), pd.DataFrame(dish_rows)


def analyze(I, Dd, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nutrition_ml.eval_baselines import assert_no_private_columns
    O = out_dir / "data"; FIG = out_dir / "figures"; LOGS = out_dir / "logs"
    for d in (O, FIG, LOGS):
        d.mkdir(parents=True, exist_ok=True)


    def wide(T,keys):
        w=T.pivot_table(index=keys,columns="model",values="pred_ml").reset_index()
        t=T[T.model=="ridge"][keys+["true_vol1_ml"]+[c for c in ("food_class","plate_type","camera_angle","n_images") if c in T and c not in keys]]
        w=w.merge(t,on=keys); assert w[["neural","ridge"]].notna().all().all(); return w
    Wi=wide(I,["split","image_id","dish_id"]); Wd=wide(Dd,["split","dish_id"])
    print(len(Wi),len(Wd))
    def met(y,p):
        y=np.asarray(y,float);p=np.asarray(p,float);e=p-y
        return dict(n=len(y),mae_ml=np.abs(e).mean(),rmse_ml=np.sqrt((e**2).mean()),mape_pct=100*np.mean(np.abs(e)/y),bias_ml=e.mean(),r2=1-((e**2).sum()/((y-y.mean())**2).sum()) if len(y)>1 else np.nan)
    bl=lambda T,w: w*T.neural+(1-w)*T.ridge
    grid=np.round(np.arange(0,1.0001,0.01),2)
    vD=Wd[Wd.split=="val"]; vI=Wi[Wi.split=="val"]
    def argmin(f): v=[f(w) for w in grid]; return float(grid[int(np.argmin(v))])
    w_mae=argmin(lambda w: np.abs(bl(vD,w)-vD.true_vol1_ml).mean())
    w_k1=argmin(lambda w: np.abs(bl(vI,w)-vI.true_vol1_ml).mean())
    w_mse=argmin(lambda w: ((bl(vD,w)-vD.true_vol1_ml)**2).mean())
    wc={c:argmin(lambda w,g=g: np.abs(bl(g,w)-g.true_vol1_ml).mean()) for c,g in vD.groupby("food_class")}
    nvc=vD.groupby("food_class").size().to_dict()
    print("w*",w_mae,w_k1,w_mse,wc,nvc)
    def add(T):
        T=T.copy(); T["pred_ridge"]=T.ridge; T["pred_neural"]=T.neural; T["pred_blend50"]=bl(T,.5); T["pred_valtuned_global"]=bl(T,w_mae)
        T["pred_valtuned_perclass"]=[r.neural*wc[r.food_class]+r.ridge*(1-wc[r.food_class]) for r in T.itertuples()]
        return T.drop(columns=["ridge","neural"])
    Wi=add(Wi); Wd=add(Wd)
    M={"pred_ridge":"EXP-010 Ridge","pred_neural":"EXP-011 Neural","pred_blend50":"50/50 Blend","pred_valtuned_global":f"Val-tuned global (w={w_mae:.2f})","pred_valtuned_perclass":"Val-tuned per-class"}
    rows=[]
    for s in ("val","test"):
        for unit,T,vm in (("dish",Wd,"primary_evenly_spaced"),("image",Wi,"k1")):
            T=T[T.split==s]
            for c,n in M.items(): rows.append(dict(split=s,view_mode=vm,model=n,**met(T.true_vol1_ml,T[c])))
    cmp=pd.DataFrame(rows); cmp.to_csv(O/"comparison_bars.csv",index=False); print(cmp.round(4).to_string())
    pf=[]
    for s in ("val","test"):
        for vm,T in (("primary_evenly_spaced",Wd),("k1",Wi)):
            for f,g in T[T.split==s].groupby("food_class"):
                for c,n in list(M.items())[:4]: pf.append(dict(split=s,view_mode=vm,food_class=f,model=n,n_dishes=g.dish_id.nunique(),**met(g.true_vol1_ml,g[c])))
    pf=pd.DataFrame(pf); pf.to_csv(O/"per_food_blend.csv",index=False)
    print(pf[(pf.split=="test")&(pf.view_mode=="primary_evenly_spaced")][["food_class","model","n_dishes","mae_ml","bias_ml"]].round(2).to_string())
    ang=[]
    for s in ("val","test"):
        for a,g in Wi[Wi.split==s].groupby("camera_angle"):
            for c,n in M.items(): ang.append(dict(split=s,camera_angle=a,model=n,**met(g.true_vol1_ml,g[c])))
    ang=pd.DataFrame(ang); ang.to_csv(O/"angle_eval_blend.csv",index=False)
    print(ang[ang.split=="test"].pivot(index="camera_angle",columns="model",values="mae_ml").round(2).to_string())
    for s in ("val","test"):
        T=Wd[Wd.split==s].copy()
        for c in M: T[c.replace("pred_","abserr_")]=(T[c]-T.true_vol1_ml).abs()
        T.to_csv(O/f"per_dish_predictions_{s}.csv",index=False)
        Wi[Wi.split==s].to_csv(O/f"per_image_predictions_{s}.csv",index=False)
    sw=[]
    for w in np.round(np.arange(0,1.0001,0.05),2):
        for s in ("val","test"):
            for vm,T in (("primary_evenly_spaced",Wd),("k1",Wi)):
                T=T[T.split==s]; p=w*T.pred_neural+(1-w)*T.pred_ridge
                sw.append(dict(w_neural=w,split=s,view_mode=vm,role="selection" if s=="val" else "diagnostic_only",**met(T.true_vol1_ml,p)))
    sw=pd.DataFrame(sw); sw.to_csv(O/"blend_sweep.csv",index=False)
    # paired
    t=Wd[Wd.split=="test"]; rng=np.random.default_rng(0); paired={}
    for ref in ("pred_neural","pred_ridge"):
        for c in ("pred_blend50","pred_valtuned_global","pred_valtuned_perclass"):
            d=(t[c]-t.true_vol1_ml).abs().values-(t[ref]-t.true_vol1_ml).abs().values
            bs=np.array([rng.choice(d,len(d)).mean() for _ in range(10000)])
            from math import comb
            k=int((d<0).sum()); n=int((d!=0).sum()); p=sum(comb(n,i) for i in range(0,min(k,n-k)+1))*2/2**n
            paired[f"{c}_vs_{ref}"]=dict(improved=k,worse=int((d>0).sum()),mean_abs_err_diff_ml=float(d.mean()),boot95=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],sign_test_p_two_sided=min(1.0,p))
    print(json.dumps(paired,indent=1))
    # vol3
    dishes=pd.read_csv(ML_ROOT/"data_manifest"/"dishes.csv")[["dish_id","vol3_real_ml","use_for_volume_real"]]
    rat=pd.read_csv(REPO_ROOT/"report"/"experiments"/"EXP-011_neural_ruler_depth"/"data"/"diagnostics"/"vol3_ratios_train_only.csv").set_index("food_class")
    v3=[]
    for s in ("val","test"):
        T=Wd[Wd.split==s].merge(dishes,on="dish_id"); T=T[(pd.to_numeric(T.use_for_volume_real,errors="coerce")==1)&T.vol3_real_ml.notna()]
        for rc in ("median_ratio","ratio_of_means"):
            r=T.food_class.map(rat[rc])
            for c,n in M.items(): v3.append(dict(split=s,ratio=rc,model=n,**met(T.vol3_real_ml,T[c]*r)))
    v3=pd.DataFrame(v3); v3.to_csv(O/"vol3_eval_blend.csv",index=False)
    print(v3[v3.split=="test"][["ratio","model","n","mae_ml","r2"]].round(3).to_string())
    json.dump(dict(w_star_val_primary_mae=w_mae,w_star_val_k1_mae=w_k1,w_star_val_primary_mse=w_mse,w_per_class=wc,n_val_dishes_per_class=nvc,
      n_dishes=Wd.groupby("split").size().to_dict(),n_images=Wi.groupby("split").size().to_dict(),paired_test=paired,
      comparison=cmp.to_dict("records"),note="Weights chosen on val only; test sweep is diagnostic only. EXP-011 best epoch was itself selected on val."),open(LOGS/"summary.json","w"),indent=1,default=float)
    # charts
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(9,5.5))
    for s,st,lab in (("val","-o","Val (used to pick w)"),("test","--s","Test (diagnostic only, not used for selection)")):
        g=sw[(sw.split==s)&(sw.view_mode=="primary_evenly_spaced")]; ax.plot(g.w_neural,g.mae_ml,st,ms=4,label=lab)
    marks=[(0,"w=0 Ridge","grey"),(0.5,"w=0.5","grey"),(1,"w=1 Neural","grey")]
    marks=[m for m in marks if abs(m[0]-w_mae)>1e-9]+[(w_mae,{0.0:"w=0 Ridge = val-selected w*",0.5:"w=0.5 = val-selected w*",1.0:"w=1 Neural = val-selected w*"}.get(w_mae,f"val-selected w*={w_mae:.2f}"),"red")]
    for x,lab,col in marks:
        ax.axvline(x,color=col,ls=":",lw=1.2)
        ax.text(x,1.01,lab,transform=ax.get_xaxis_transform(),ha="center" if 0<x<1 else ("left" if x==0 else "right"),va="bottom",fontsize=9,color=col)
    ax.set_xlabel("Blend weight on EXP-011 neural (w)"); ax.set_ylabel("Dish MAE (mL, primary_evenly_spaced)")
    ax.set_title("EXP-012: neural + Ridge blend sweep",pad=24); ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.13),ncol=2,frameon=False)
    fig.tight_layout(); fig.savefig(FIG/"blend_sweep.png",dpi=160); fig.savefig(FIG/"blend_sweep.svg"); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5.5))
    names=list(M.values()); cols=["#8c8c8c","#1f77b4","#ff7f0e","#2ca02c","#9467bd"]
    for ax,vm,tt in zip(axs,("primary_evenly_spaced","k1"),("Dish-level (primary, n=11)","Single image (k1, n=429)")):
        g=cmp[(cmp.split=="test")&(cmp.view_mode==vm)].set_index("model").loc[names]
        b=ax.bar(range(5),g.mae_ml,color=cols); ax.bar_label(b,fmt="%.2f",fontsize=9,padding=2)
        ax.set_xticks(range(5)); ax.set_xticklabels([n.replace(" (","\n(").replace("Val-tuned ","Val-tuned\n") for n in names],fontsize=9)
        ax.set_ylim(0,g.mae_ml.max()*1.18); ax.set_title(tt); ax.set_ylabel("Test MAE (mL)")
    fig.suptitle("EXP-012: held-out test MAE by model"); fig.tight_layout(); fig.savefig(FIG/"blend_comparison_mae.png",dpi=160); fig.savefig(FIG/"blend_comparison_mae.svg"); plt.close(fig)
    g=pf[(pf.split=="test")&(pf.view_mode=="primary_evenly_spaced")]; foods=sorted(g.food_class.unique())
    fig,ax=plt.subplots(figsize=(10,5.5)); bw=0.2
    for j,n in enumerate(names[:4]):
        v=g[g.model==n].set_index("food_class").loc[foods]
        b=ax.bar(np.arange(len(foods))+(j-1.5)*bw,v.mae_ml,bw,label=n,color=cols[j]); ax.bar_label(b,fmt="%.1f",fontsize=8,padding=1)
    nd=g.groupby("food_class").n_dishes.first()
    ax.set_xticks(range(len(foods))); ax.set_xticklabels([f"{f}\n(n={nd[f]} dishes)" for f in foods])
    ax.set_ylabel("Test dish MAE (mL)"); ax.set_ylim(0,g.mae_ml.max()*1.2); ax.set_title("EXP-012: per-food test MAE (primary_evenly_spaced)",pad=12)
    ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.14),ncol=4,frameon=False,fontsize=9)
    fig.tight_layout(); fig.savefig(FIG/"blend_per_food_mae.png",dpi=160); fig.savefig(FIG/"blend_per_food_mae.svg"); plt.close(fig)

    for f in O.glob("*.csv"):
        assert_no_private_columns(pd.read_csv(f))
    print("wrote", O.relative_to(REPO_ROOT))



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    I, Dd = predict()
    analyze(I, Dd, Path(args.out_dir))


if __name__ == "__main__":
    main()
