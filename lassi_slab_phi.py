
#!/usr/bin/env python3
# LASSI slab-method analyzer for phi_sat / phi_den
# See header in previous message for details.
#python lassi_slab_phi.py ./*.lammpstrj --axis z --kmeans --plot --out-prefix *.lammpstrj
from __future__ import annotations
import sys, os, argparse, math
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def parse_dump(path: str):
    """
    Generator yielding records per timestep:
    (timestep:int, box:((xlo,xhi),(ylo,yhi),(zlo,zhi)), cols:List[str], data:np.ndarray)
    data shape (N, ncols) with columns matching 'cols'.
    """
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        while True:
            line = f.readline()
            if not line:
                break
            line = line.strip()
            if line != "ITEM: TIMESTEP":
                continue
            ts_line = f.readline()
            if not ts_line:
                break
            ts = int(ts_line.strip())
            # number of atoms
            if f.readline().strip() != "ITEM: NUMBER OF ATOMS":
                raise RuntimeError("Malformed dump: expected 'ITEM: NUMBER OF ATOMS'")
            n_line = f.readline()
            if not n_line:
                break
            n = int(n_line.strip())
            # box bounds
            bb_header = f.readline().strip()
            if not bb_header.startswith("ITEM: BOX BOUNDS"):
                raise RuntimeError("Malformed dump: expected 'ITEM: BOX BOUNDS'")
            bounds = []
            for _ in range(3):
                ln = f.readline()
                if not ln: break
                parts = ln.strip().split()
                if len(parts) < 2:
                    raise RuntimeError("Malformed dump: BOX BOUNDS line")
                lo, hi = float(parts[0]), float(parts[1])
                bounds.append((lo, hi))
            if len(bounds) != 3:
                break
            # atom header
            atoms_header = f.readline().strip()
            if not atoms_header.startswith("ITEM: ATOMS"):
                raise RuntimeError("Malformed dump: expected 'ITEM: ATOMS'")
            cols = atoms_header.split()[2:]
            rows = []
            for _ in range(n):
                ln = f.readline()
                if not ln: break
                parts = ln.strip().split()
                if len(parts) < len(cols):
                    continue
                rows.append(parts[:len(cols)])
            if not rows:
                continue
            arr = np.empty((len(rows), len(cols)), dtype=float)
            for j, col in enumerate(cols):
                try:
                    arr[:, j] = [float(r[j]) for r in rows]
                except Exception:
                    mapping = {}
                    vals = []
                    for r in rows:
                        v = r[j]
                        if v not in mapping:
                            mapping[v] = float(len(mapping))
                        vals.append(mapping[v])
                    arr[:, j] = vals
            yield ts, tuple(bounds), cols, arr

def get_axis_index(axis: str) -> int:
    axis = axis.lower()
    if axis not in ("x", "y", "z"):
        raise ValueError("--axis must be x, y, or z")
    return {"x":0, "y":1, "z":2}[axis]

def moving_average(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1: return x.copy()
    pad = k // 2
    xpad = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(k) / k
    return np.convolve(xpad, kernel, mode="valid")

def finite_diff(x: np.ndarray) -> np.ndarray:
    if len(x) < 3:
        return np.zeros_like(x)
    d = np.zeros_like(x)
    d[1:-1] = (x[2:] - x[:-2]) / 2.0
    d[0] = x[1] - x[0]
    d[-1] = x[-1] - x[-2]
    return np.abs(d)

def plateau_from_gradient(phi: np.ndarray, grad_thresh: float, method: str="median"):
    grad = finite_diff(phi)
    keep = grad < grad_thresh
    if keep.sum() < 4:
        keep = np.ones_like(phi, dtype=bool)
    phi_keep = phi[keep]
    idx = np.where(keep)[0]
    if method == "kmeans":
        try:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=2, n_init=10, random_state=0)
            labels = km.fit_predict(phi_keep.reshape(-1,1))
            low_label = 0 if km.cluster_centers_[0] < km.cluster_centers_[1] else 1
            mask_low = np.zeros_like(phi, dtype=bool); mask_high = np.zeros_like(phi, dtype=bool)
            mask_low[idx] = (labels == low_label)
            mask_high[idx] = (labels != low_label)
        except Exception:
            # fallback to median
            med = np.median(phi_keep)
            mask_low = np.zeros_like(phi, dtype=bool); mask_high = np.zeros_like(phi, dtype=bool)
            mask_low[idx]  = (phi_keep <= med)
            mask_high[idx] = (phi_keep >  med)
    else:
        med = np.median(phi_keep)
        mask_low = np.zeros_like(phi, dtype=bool); mask_high = np.zeros_like(phi, dtype=bool)
        mask_low[idx]  = (phi_keep <= med)
        mask_high[idx] = (phi_keep >  med)
    phi_sat = float(phi[mask_low].mean()) if mask_low.any() else float(np.min(phi))
    phi_den = float(phi[mask_high].mean()) if mask_high.any() else float(np.max(phi))
    return phi_sat, phi_den, mask_low, mask_high

def analyze_dump(path: str, axis: str="z", bins: Optional[int]=None, smooth: int=3,
                 grad_thresh: float=1e-4, use_kmeans: bool=False, max_ts: Optional[int]=None,
                 plot: bool=False, out_prefix: Optional[str]=None):
    axis_idx = get_axis_index(axis)
    records = list(parse_dump(path))
    if not records:
        raise RuntimeError("No timesteps parsed from file.")
    if max_ts is not None:
        records = records[:max_ts]
    if out_prefix is None:
        base = os.path.splitext(os.path.basename(path))[0]
        out_prefix = f"{base}_slab_{axis}"
    prof_rows = []
    per_ts = []
    for ts, bounds, cols, arr in records:
        try:
            ix = cols.index("x"); iy = cols.index("y"); iz = cols.index("z")
        except ValueError:
            raise RuntimeError("Expected columns x y z in ATOMS.")
        Lx = bounds[0][1] - bounds[0][0]
        Ly = bounds[1][1] - bounds[1][0]
        Lz = bounds[2][1] - bounds[2][0]
        L = [Lx, Ly, Lz][axis_idx]
        nbins = int(L) if (bins is None or str(bins).lower()=="auto") else int(bins)
        coords = arr[:, [ix, iy, iz]].astype(int)
        axis_vals = coords[:, axis_idx]
        hist, edges = np.histogram(axis_vals, bins=nbins, range=(0, L))
        if axis_idx == 0:
            area = Ly * Lz
        elif axis_idx == 1:
            area = Lx * Lz
        else:
            area = Lx * Ly
        phi = hist.astype(float) / float(area)
        phi_s = moving_average(phi, smooth) if smooth and smooth>1 else phi
        method = "kmeans" if use_kmeans else "median"
        phi_sat, phi_den, mask_low, mask_high = plateau_from_gradient(phi_s, grad_thresh, method=method)
        for i, val in enumerate(phi_s):
            prof_rows.append({"timestep": ts, "bin": i, "phi": val})
        per_ts.append({
            "timestep": ts,
            "phi_sat": phi_sat,
            "phi_den": phi_den,
            "phi_tot": float(len(coords)/(Lx*Ly*Lz)),
            "Lx": Lx, "Ly": Ly, "Lz": Lz, "nbins": nbins,
            "method": method, "grad_thresh": grad_thresh, "smooth": smooth
        })
    prof_df = pd.DataFrame(prof_rows)
    res_df  = pd.DataFrame(per_ts).sort_values("timestep")
    # aggregate
    def ci95(series):
        n = len(series)
        if n<2: return (float(series.mean()), float(series.mean()))
        m = float(series.mean()); s = float(series.std(ddof=1)); 
        h = 1.96 * s / math.sqrt(n)
        return (m-h, m+h)
    agg = {
        "n_timesteps": len(res_df),
        "phi_sat_mean": float(res_df["phi_sat"].mean()),
        "phi_sat_std":  float(res_df["phi_sat"].std(ddof=1)) if len(res_df)>1 else 0.0,
        "phi_den_mean": float(res_df["phi_den"].mean()),
        "phi_den_std":  float(res_df["phi_den"].std(ddof=1)) if len(res_df)>1 else 0.0,
        "phi_tot_mean": float(res_df["phi_tot"].mean()),
    }
    agg["phi_sat_ci95_low"], agg["phi_sat_ci95_high"] = ci95(res_df["phi_sat"])
    agg["phi_den_ci95_low"], agg["phi_den_ci95_high"] = ci95(res_df["phi_den"])
    agg_df = pd.DataFrame([agg])
    # save CSVs
    if not os.path.isdir("/mnt/d/als/taf15/sticker/runs/saturations"):
        os.makedirs("/mnt/d/als/taf15/sticker/runs/saturations", exist_ok=True)
    prof_path = f"/mnt/d/als/taf15/sticker/runs/saturations/{out_prefix}_phi_profiles.csv"
    res_path  = f"/mnt/d/als/taf15/sticker/runs/saturations/{out_prefix}_summary.csv"
    prof_df.to_csv(prof_path, index=False)
    res_df.to_csv(res_path, index=False)
    with open(res_path, "a", encoding="utf-8") as fw:
        fw.write("\n# Aggregate statistics\n")
        agg_df.to_csv(fw, index=False)
    plot_path = None
    if plot:
        first_ts = res_df["timestep"].iloc[0]
        tmp = prof_df[prof_df["timestep"]==first_ts].copy()
        phi_vals = tmp["phi"].values
        phi_sat, phi_den, mask_low, mask_high = plateau_from_gradient(phi_vals, grad_thresh, method=method)
        plt.figure(figsize=(8,3.2))
        plt.plot(tmp["bin"].values, phi_vals, lw=1.5)
        plt.scatter(tmp["bin"].values[mask_low], phi_vals[mask_low], s=14, label=f"dilute plateau ≈ {phi_sat:.5f}")
        plt.scatter(tmp["bin"].values[mask_high], phi_vals[mask_high], s=14, label=f"dense plateau ≈ {phi_den:.3f}")
        plt.xlabel(f"slab index ({axis}-axis)")
        plt.ylabel("phi (occupancy per slab area)")
        plt.title(f"Slab density profile (timestep {int(first_ts)})")
        plt.legend(loc="best", fontsize=8)
        plot_path = f"/mnt/d/als/taf15/sticker/runs/saturations/{out_prefix}_phi_profile.png"
        plt.tight_layout()
        plt.savefig(plot_path, dpi=160)
        plt.close()
    return prof_path, res_path, plot_path, agg_df

def cli():
    import argparse
    ap = argparse.ArgumentParser(description="LASSI slab-method phi_sat / phi_den extractor")
    ap.add_argument("dump", help="LAMMPS-like dump file (ITEM: TIMESTEP / ATOMS ...)")
    ap.add_argument("--axis", default="z", choices=["x","y","z"], help="slab normal (default: z)")
    ap.add_argument("--bins", default="auto", help="number of slabs; 'auto' => box length along axis")
    ap.add_argument("--smooth", type=int, default=3, help="moving average window for phi(z) (default: 3)")
    ap.add_argument("--grad-thresh", type=float, default=1e-4, help="|dphi/dz| threshold to drop interfacial slabs")
    ap.add_argument("--kmeans", action="store_true", help="use k-means (k=2) instead of median split after gradient masking")
    ap.add_argument("--max-ts", type=int, default=None, help="limit number of timesteps to parse")
    ap.add_argument("--plot", action="store_true", help="save an example slab profile plot with detected plateaus")
    ap.add_argument("--out-prefix", default=None, help="prefix for output files")
    args = ap.parse_args()

    prof_path, res_path, plot_path, agg_df = analyze_dump(
        args.dump, axis=args.axis, bins=args.bins, smooth=args.smooth,
        grad_thresh=args.grad_thresh, use_kmeans=args.kmeans,
        max_ts=args.max_ts, plot=args.plot, out_prefix=args.out_prefix
    )
    print("Saved:", prof_path)
    print("Saved:", res_path)
    if plot_path:
        print("Saved:", plot_path)
    print("\nAggregate (across timesteps):")
    print(agg_df.to_string(index=False))

if __name__ == "__main__":
    cli()
