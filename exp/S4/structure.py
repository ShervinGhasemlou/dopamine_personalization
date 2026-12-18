"""S4 item 3: cross-user structure of the archived modes (SmolLM2 synthetic format, seed 0, users 0-99). CPU, numpy only.
Outputs results/S4/structure_*.csv and prints a summary JSON."""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
from steer.common.config import AXES, DataHP
from steer.data.synthetic_users import sample_user_axes

R = "results/S4"; os.makedirs(R, exist_ok=True)
D = "archive/results/steer_modes/format_smollm2-360m"
M = np.stack([np.load(f"{D}/user_{u}.npz")["steer"] for u in range(100)]).astype(np.float64)
N, T = M.shape; L, H = 32, T // 32
ax = [sample_user_axes(u, DataHP(n_users=100, n_train=20, seed=0).seed) for u in range(N)]
names = list(AXES)
out = {"n_users": N, "dim": T}

# 1. cosine vs number of shared axes
Mn = M / np.linalg.norm(M, axis=1, keepdims=True)
C = Mn @ Mn.T
mu = M.mean(0); Rr = M - mu; Rn = Rr / np.linalg.norm(Rr, axis=1, keepdims=True); Cr = Rn @ Rn.T
iu = np.triu_indices(N, 1)
shared = np.array([[sum(ax[i][a] == ax[j][a] for a in names) for j in range(N)] for i in range(N)])
rows = []
for s in range(6):
    m = shared[iu] == s
    if m.sum():
        rows.append((s, int(m.sum()), C[iu][m].mean(), Cr[iu][m].mean()))
with open(f"{R}/structure_cos_vs_shared.csv", "w") as f:
    f.write("n_shared_axes,n_pairs,mean_cos_raw,mean_cos_residual\n")
    for r in rows: f.write("%d,%d,%.4f,%.4f\n" % r)
rho_raw = spearmanr(shared[iu], C[iu]); rho_res = spearmanr(shared[iu], Cr[iu])
out["spearman_shared_vs_cos_raw"] = [float(rho_raw.statistic), float(rho_raw.pvalue)]
out["spearman_shared_vs_cos_residual"] = [float(rho_res.statistic), float(rho_res.pvalue)]
out["mean_offdiag_cos_raw"] = float(C[iu].mean()); out["mean_offdiag_cos_residual"] = float(Cr[iu].mean())

# 2. leave-one-out linear probes (ridge on residual modes, via dual/kernel form), per axis
def loo_probe(X, y, lam):
    K = X @ X.T; classes = sorted(set(y)); Y = np.array([[1.0 if v == c else 0.0 for c in classes] for v in y])
    pred = []
    for i in range(len(y)):
        tr = np.array([j for j in range(len(y)) if j != i])
        Ktr = K[np.ix_(tr, tr)]; Ym = Y[tr].mean(0)
        A = np.linalg.solve(Ktr + lam * np.eye(len(tr)), Y[tr] - Ym)
        s = K[i, tr] @ A + Ym
        pred.append(classes[int(np.argmax(s))])
    return float(np.mean([p == t for p, t in zip(pred, y)]))

prows = []
Xs = Rr / np.linalg.norm(Rr, axis=1).mean()
for a in names:
    y = [ax[u][a] for u in range(N)]
    maj = max(y.count(c) for c in set(y)) / N
    accs = {lam: loo_probe(Xs, y, lam) for lam in (0.1, 1.0, 10.0)}
    # lambda chosen by nested-free rule: report all; headline = lam=1 (fixed a priori)
    prows.append((a, len(set(y)), maj, accs[0.1], accs[1.0], accs[10.0]))
with open(f"{R}/structure_probes.csv", "w") as f:
    f.write("axis,n_classes,majority_acc,loo_acc_lam0.1,loo_acc_lam1,loo_acc_lam10\n")
    for r in prows: f.write("%s,%d,%.3f,%.3f,%.3f,%.3f\n" % r)

# 3. energy split mean vs residual, per layer
erows = []
for l in range(L):
    sl = slice(l * H, (l + 1) * H)
    tot = (M[:, sl] ** 2).sum(1); me = (mu[sl] ** 2).sum(); res = (Rr[:, sl] ** 2).sum(1)
    erows.append((l, tot.mean(), me, res.mean(), me / tot.mean()))
tot = (M ** 2).sum(1)
out["energy_frac_mean_overall"] = float((mu ** 2).sum() / tot.mean())
out["energy_frac_mean_per_user_median"] = float(np.median(1 - (Rr ** 2).sum(1) / tot))
with open(f"{R}/structure_energy_per_layer.csv", "w") as f:
    f.write("layer,mean_total_sq_norm,mean_sq_norm,mean_residual_sq_norm,frac_mean\n")
    for r in erows: f.write("%d,%.6g,%.6g,%.6g,%.4f\n" % r)

# 4. PCA spectrum (centered) and how much of each UNcentered mode the centered top-k span captures
U, S, Vt = np.linalg.svd(Rr, full_matrices=False)
evr = np.cumsum(S ** 2) / (S ** 2).sum()
krows = []
for k in (1, 2, 4, 8, 16, 32, 64, 99):
    V = Vt[:k]
    cen = 1 - ((Rr - (Rr @ V.T) @ V) ** 2).sum(1) / (Rr ** 2).sum(1)
    unc = 1 - ((M - (M @ V.T) @ V) ** 2).sum(1) / (M ** 2).sum(1)
    mu_cap = float(((mu @ V.T) ** 2).sum() / (mu ** 2).sum())
    krows.append((k, evr[k - 1], cen.mean(), unc.mean(), mu_cap))
with open(f"{R}/structure_pca_capture.csv", "w") as f:
    f.write("k,centered_EVR,mean_frac_residual_captured,mean_frac_uncentered_mode_captured_by_centered_span,frac_mean_vec_in_span\n")
    for r in krows: f.write("%d,%.4f,%.4f,%.4f,%.4f\n" % r)
json.dump(out, open(f"{R}/structure_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1)); [print(r) for r in rows]; [print(r) for r in prows]; [print(r) for r in krows]
