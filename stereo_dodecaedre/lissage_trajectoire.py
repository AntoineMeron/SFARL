"""
Lissage hors ligne (Rauch-Tung-Striebel) d'un enregistrement SFALR, puis recalcul de toutes les
grandeurs (orientation relative, orientation dans le repère fantôme, profondeur...).

    python lissage_trajectoire.py poses_20261013_111500.csv [--plot]

Entrées (écrites par la touche R de poc_tracking_aruco.py, dans le même dossier) :
    poses_<date>.csv          poses BRUTES des cubes (repère plaque) + covariance de position
    poses_<date>_calib.npz    calibrations utilisées pendant l'enregistrement
    orientation_<date>.csv    (facultatif) grandeurs du filtre temps réel, pour comparaison
Sorties :
    lisse_<date>.csv          mêmes colonnes que orientation_<date>.csv, à donner au classifieur
    lisse_<date>.png          (option --plot) brut / temps réel / lissé

Pourquoi c'est plus précis que le filtre temps réel : chaque instant est estimé avec les mesures
d'AVANT et d'APRÈS (aller puis retour), donc sans retard et avec moins de bruit. Le bruit de
mesure et la vivacité des gestes sont réglés automatiquement à partir des données.
"""
import argparse
import csv
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import poc_tracking_aruco as trk  # noqa: E402  (fonctions de calcul partagées avec le suivi)

GAP_S = 0.3                                  # trou plus long : la trajectoire est coupée en segments
GATE_POS = 16.3                              # khi2 3 ddl à 99,9 % : mesure de position aberrante
GATE_ROT = 18.5                              # khi2 4 ddl à 99,9 % : mesure d'orientation aberrante
Q_POS_GRID = (30, 100, 300, 1000, 3000, 10000)   # mm/s² : vivacités testées pour la position
Q_ROT_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)    # 1/s²  : idem pour les composantes du quaternion
MIN_SEGMENT = 5                              # segments plus courts : non lissés (gardés bruts)
COMPARE_KEYS = [("profondeur_mm", "mm"), ("aig_inclinaison_deg", "deg"),
                ("hors_plan", "deg"), ("dans_plan", "deg"),
                ("pointe_plan_mm", "mm"), ("sonde_inclinaison_deg", "deg")]


# ---------------------------------------------------------------------------
def _num(s):
    return float(s.replace(",", ".")) if s not in ("", None) else np.nan


def read_poses(path):
    data = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            d = data.setdefault(r["instrument"], {"t": [], "p": [], "q": [], "c": []})
            d["t"].append(_num(r["t_s"]))
            d["p"].append([_num(r[k]) for k in ("x_mm", "y_mm", "z_mm")])
            d["q"].append([_num(r[k]) for k in ("qw", "qx", "qy", "qz")])
            cxx, cxy, cxz, cyy, cyz, czz = (_num(r[k]) for k in
                                            ("cxx_mm2", "cxy_mm2", "cxz_mm2", "cyy_mm2", "cyz_mm2", "czz_mm2"))
            d["c"].append([[cxx, cxy, cxz], [cxy, cyy, cyz], [cxz, cyz, czz]])
    out = {}
    for name, d in data.items():
        order = np.argsort(d["t"])
        out[name] = {k: np.asarray(v, float)[order] for k, v in d.items()}
    return out


def read_live(path):
    """orientation_<date>.csv -> {t arrondi (ms): {colonne: valeur}} (lignes 'predit' ignorées)."""
    rows = {}
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r["source"] == "predit":
                continue
            rows[round(_num(r["t_s"]), 3)] = {k: _num(v) for k, v in r.items()
                                              if k not in ("source", "ref_plan", "calibrations")}
    return rows


def load_calib(path):
    c = np.load(path)
    trk.p_needle_tip, trk.needle_axis, trk.T_probe = c["tip"], c["axis"], c["T_probe"]
    trk.skin_plane = c["skin_plane"] if c["skin_plane"].size == 4 else None
    trk.calib_state = dict(zip(trk.CALIB_FILES, (bool(v) for v in c["state"])))
    print("Calibrations de l'enregistrement : " + trk.calib_summary())


# ---------------------------------------------------------------------------
def segments(t):
    cut = np.where(np.diff(t) > GAP_S)[0] + 1
    return np.split(np.arange(len(t)), cut)


def rts_cv(t, z, R, q_acc, gate):
    """Kalman à vitesse constante (dimension m par composante) puis lissage RTS.
    z (n, m) mesures, R (n, m, m) covariances. Renvoie (x_lisse (n, 2m), P_lisse, score, rejets)."""
    n, m = z.shape
    I = np.eye(m)
    x = np.r_[z[0], np.zeros(m)]
    P = np.zeros((2 * m, 2 * m))
    P[:m, :m], P[m:, m:] = R[0], 1e6 * I if m == 3 else 1e2 * I
    xf, Pf = np.zeros((n, 2 * m)), np.zeros((n, 2 * m, 2 * m))
    xp, Pp, Fs = np.zeros_like(xf), np.zeros_like(Pf), np.zeros_like(Pf)
    score, rejected = 0.0, 0
    for k in range(n):
        F = np.eye(2 * m)
        if k > 0:
            dt = t[k] - t[k - 1]
            F[:m, m:] = dt * I
            Q = q_acc ** 2 * np.block([[dt ** 4 / 4 * I, dt ** 3 / 2 * I], [dt ** 3 / 2 * I, dt ** 2 * I]])
            x, P = F @ x, F @ P @ F.T + Q
        xp[k], Pp[k], Fs[k] = x, P, F
        S = P[:m, :m] + R[k]
        y = z[k] - x[:m]
        d2 = float(y @ np.linalg.solve(S, y))
        if k == 0 or d2 <= gate:
            G = P[:, :m] @ np.linalg.inv(S)
            x, P = x + G @ y, P - G @ P[:m, :]
            P = (P + P.T) / 2
            if k > 0:
                score -= 0.5 * (d2 + np.linalg.slogdet(2 * np.pi * S)[1])
        else:
            rejected += 1
            score -= 0.5 * (gate + np.linalg.slogdet(2 * np.pi * S)[1])
        xf[k], Pf[k] = x, P
    xs, Ps = xf.copy(), Pf.copy()
    for k in range(n - 2, -1, -1):
        C = Pf[k] @ Fs[k + 1].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
    return xs, Ps, score / max(n - 1, 1), rejected


def robust_sigma_d2(z, segs):
    """Écart-type du bruit blanc estimé par les différences secondes (robuste : MAD)."""
    d2 = np.concatenate([z[s][2:] - 2 * z[s][1:-1] + z[s][:-2] for s in segs if len(s) >= 3])
    mad = np.median(np.abs(d2 - np.median(d2, axis=0)), axis=0)
    return 1.4826 * mad / np.sqrt(6)


def best_q(t, z, R, segs, grid, gate):
    """Vivacité qui maximise la vraisemblance des innovations (réglage automatique)."""
    scores = []
    for q in grid:
        sc = [rts_cv(t[s], z[s], R[s], q, gate)[2] * len(s) for s in segs if len(s) >= MIN_SEGMENT]
        scores.append(sum(sc))
    return grid[int(np.argmax(scores))]


def smooth_instrument(name, d):
    t, p, q, c = d["t"], d["p"], d["q"].copy(), d["c"]
    for k in range(1, len(q)):                       # continuité du signe du quaternion
        if q[k] @ q[k - 1] < 0:
            q[k] = -q[k]
    segs = segments(t)
    # Échelle de la covariance enregistrée, recalée sur le bruit réellement observé
    sig_obs = robust_sigma_d2(p, segs)
    sig_cov = np.sqrt(np.median(c[:, [0, 1, 2], [0, 1, 2]], axis=0))
    scale = float(np.mean((sig_obs / sig_cov) ** 2))
    Rp = c * scale
    sig_q = np.maximum(robust_sigma_d2(q, segs), 1e-5)
    Rq = np.repeat(np.diag(sig_q ** 2)[None], len(t), axis=0)
    qp = best_q(t, p, Rp, segs, Q_POS_GRID, GATE_POS)
    qq = best_q(t, q, Rq, segs, Q_ROT_GRID, GATE_ROT)
    ps, qs, pstd = p.copy(), q.copy(), np.sqrt(np.einsum("nii->ni", Rp))
    rej = 0
    for s in segs:
        if len(s) < MIN_SEGMENT:
            continue
        xs, Ps, _, r1 = rts_cv(t[s], p[s], Rp[s], qp, GATE_POS)
        ps[s], pstd[s] = xs[:, :3], np.sqrt(np.einsum("nii->ni", Ps[:, :3, :3]))
        xq, _, _, r2 = rts_cv(t[s], q[s], Rq[s], qq, GATE_ROT)
        qs[s] = xq[:, :4] / np.linalg.norm(xq[:, :4], axis=1, keepdims=True)
        rej += r1 + r2
    sig_rot = np.degrees(2 * np.sqrt(np.sum(sig_q[1:] ** 2) / 3))
    print(f"  {name:9s}: {len(t)} poses, {len(segs)} segment(s) | bruit brut pos x/y/z "
          f"{sig_obs[0]:.2f}/{sig_obs[1]:.2f}/{sig_obs[2]:.2f} mm, rot ~{sig_rot:.2f} deg | "
          f"covariance x{np.sqrt(scale):.2f} | vivacité {qp:g} mm/s², {qq:g} /s² | {rej} aberrant(s)")
    return {"t": t, "p": ps, "q": qs, "seg": np.concatenate([np.full(len(s), i) for i, s in enumerate(segs)]),
            "p_raw": p, "q_raw": q, "pstd": pstd}


def interp_pose(sm, t):
    """Pose lissée interpolée à l'instant t (dans un même segment), sinon None."""
    tt = sm["t"]
    k = int(np.searchsorted(tt, t))
    if k < len(tt) and abs(tt[k] - t) < 1e-6:
        return _T(sm["p"][k], sm["q"][k])
    if k == 0 or k == len(tt) or sm["seg"][k] != sm["seg"][k - 1]:
        return None
    a = (t - tt[k - 1]) / (tt[k] - tt[k - 1])
    q = (1 - a) * sm["q"][k - 1] + a * sm["q"][k]
    return _T((1 - a) * sm["p"][k - 1] + a * sm["p"][k], q)


def _T(p_mm, q):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = trk.quat_to_rot(q), np.asarray(p_mm) / 1000
    return T


def metrics(T_s, T_a):
    o = trk.relative_orientation(T_s, T_a)
    o.update(trk.phantom_metrics(T_s, T_a))
    return o


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("poses", help="fichier poses_<date>.csv")
    ap.add_argument("--plot", action="store_true", help="enregistrer un graphique de comparaison")
    args = ap.parse_args()
    folder, base = os.path.split(os.path.abspath(args.poses))
    stamp = base[len("poses_"):-len(".csv")]
    load_calib(os.path.join(folder, f"poses_{stamp}_calib.npz"))
    data = read_poses(args.poses)
    for n in ("sonde", "aiguille"):
        if n not in data:
            raise SystemExit(f"Aucune pose '{n}' dans {args.poses}")
    print("Lissage :")
    sm = {n: smooth_instrument(n, data[n]) for n in ("sonde", "aiguille")}

    # Grandeurs aux instants où l'aiguille est mesurée (sonde interpolée si besoin)
    rows, smooth_vals, raw_vals, times = [], [], [], []
    sa, ss = sm["aiguille"], sm["sonde"]
    raw_s = {round(t, 6): k for k, t in enumerate(ss["t"])}
    for k, t in enumerate(sa["t"]):
        T_s = interp_pose(ss, t)
        if T_s is None:
            continue
        o = metrics(T_s, _T(sa["p"][k], sa["q"][k]))
        rows.append([trk.fmt_csv(t), "lisse"] + [trk.fmt_csv(v) for v in trk.metric_values(o)]
                    + [trk.calib_code()])
        times.append(t)
        smooth_vals.append(o)
        j = raw_s.get(round(t, 6))
        raw_vals.append(metrics(_T(ss["p_raw"][j], ss["q_raw"][j]),
                                _T(sa["p_raw"][k], sa["q_raw"][k])) if j is not None else None)

    out_csv = os.path.join(folder, f"lisse_{stamp}.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(trk.OrientationLog.FIELDS)
        w.writerows(rows)
    print(f"-> {out_csv} ({len(rows)} lignes)")

    # Comparaison : bruit brut (écart brut - lissé) et écart du filtre temps réel au lissé
    live = read_live(os.path.join(folder, f"orientation_{stamp}.csv"))
    col = {k: c for c, k, i in trk.METRIC_COLUMNS if i is None}
    col["pointe_plan_mm"] = "pointe_yS_mm"
    print("\nÉcart-type par rapport à la trajectoire lissée :")
    print(f"  {'grandeur':24s} {'brut':>10s} {'temps réel':>12s}")
    times = np.array(times)
    for key, unit in COMPARE_KEYS:
        sv = np.array([o.get(key, np.nan) for o in smooth_vals], float)
        rv = np.array([np.nan if r is None else r.get(key, np.nan) for r in raw_vals], float)
        lv = np.array([live.get(round(t, 3), {}).get(col.get(key, key), np.nan) for t in times], float)
        if np.all(np.isnan(sv)):
            continue
        sb = np.nanstd(rv - sv) if np.any(~np.isnan(rv)) else np.nan
        sl = np.nanstd(lv - sv) if np.any(~np.isnan(lv)) else np.nan
        print(f"  {key:24s} {sb:8.2f} {unit:3s} {sl:9.2f} {unit}")
    print("  (brut = bruit de mesure ; temps réel = bruit résiduel + retard du filtre pendant les gestes)")

    if args.plot:
        plot(folder, stamp, times, smooth_vals, raw_vals, live, col)


def plot(folder, stamp, times, smooth_vals, raw_vals, live, col):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib absent : pip install matplotlib")
        return
    keys = [k for k in ("profondeur_mm", "aig_inclinaison_deg", "hors_plan", "sonde_inclinaison_deg")
            if any(k in o for o in smooth_vals)]
    gaps = set(np.where(np.diff(times) > GAP_S)[0] + 1)

    def broken(values):              # NaN insérés aux pertes de suivi : la courbe s'interrompt
        tt, vv = [], []
        for i, (t, v) in enumerate(zip(times, values)):
            if i in gaps:
                tt.append(np.nan)
                vv.append(np.nan)
            tt.append(t)
            vv.append(v)
        return tt, vv

    fig, axes = plt.subplots(len(keys), 1, figsize=(11, 2.6 * len(keys)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        rv = [np.nan if r is None else r.get(key, np.nan) for r in raw_vals]
        lv = [live.get(round(t, 3), {}).get(col.get(key, key), np.nan) for t in times]
        ax.plot(times, rv, ".", ms=2, color="#bbbbbb", label="brut")
        if live:
            ax.plot(*broken(lv), color="#e08a00", lw=1, label="temps réel")
        ax.plot(*broken([o.get(key, np.nan) for o in smooth_vals]), color="#1f5fbf", lw=1.6, label="lissé")
        ax.set_ylabel(col.get(key, key))
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", ncol=3)
    axes[-1].set_xlabel("temps (s)")
    fig.tight_layout()
    out = os.path.join(folder, f"lisse_{stamp}.png")
    fig.savefig(out, dpi=120)
    print(f"-> {out}")


if __name__ == "__main__":
    main()