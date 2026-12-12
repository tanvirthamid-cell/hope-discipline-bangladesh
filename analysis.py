"""
Hope at home: mothers' expectations and violent child discipline in Bangladesh.
Bangladesh MICS 2019 (BBS/UNICEF). Python port of analysis.R.

Usage:  python3 analysis.py <folder with fs.sav wm.sav hl.sav hh.sav ch.sav> <output folder>

Variance estimation is design-based (Taylor linearization with strata and PSUs,
equivalent to R's survey::svyglm). Out-of-domain observations stay in the design
with zero score, so subpopulation variances are correct.
"""
import os, sys, json
import numpy as np, pandas as pd, pyreadstat
from scipy import stats, optimize
from scipy.special import expit, log_expit

DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rd = lambda f, cols: pyreadstat.read_sav(os.path.join(DATA, f), usecols=cols)[0]

# --------------------------------------------------------------------------- load
FCD = [f"FCD2{c}" for c in "ABCDEFGHIJK"]
DV = [f"DV1{c}" for c in "ABCDE"]
fs = rd("fs.sav", ["HH1", "HH2", "FS3", "FS4", "FS17", "CB3", "HH6", "HH7", "windex5",
                   "fsweight", "stratum", "PSU", "FCD5", "fsdisability"] + FCD)
wm = rd("wm.sav", ["HH1", "HH2", "LN", "WM17", "WB4", "welevel", "MSTATUS", "CEB",
                   "LS1", "LS2", "LS3", "LS4"] + DV)
hl = rd("hl.sav", ["HH1", "HH2", "HL1", "HL4", "HL14"])
hh = rd("hh.sav", ["HH1", "HH2", "HH48"])
ch = rd("ch.sav", ["HH1", "HH2", "UF4", "UCD5"])

yn = lambda s: s.map({1: 1.0, 2: 0.0})          # 8/9 -> NaN
K = ["HH1", "HH2"]

# --------------------------------------------------------------------------- link
d = fs[fs.fsweight > 0].reset_index(drop=True).copy()   # full design frame
n0 = len(d)
d = d.merge(hl.rename(columns={"HL1": "FS3"}), on=K + ["FS3"], how="left", validate="m:1")
wmc = wm[wm.WM17 == 1].rename(columns={"LN": "FS4"})
d = d.merge(wmc, on=K + ["FS4"], how="left", validate="m:1", indicator="wm_link")
chb = (ch.assign(belief_ch=yn(ch.UCD5)).dropna(subset=["belief_ch"])
         .rename(columns={"UF4": "FS4"}).drop_duplicates(K + ["FS4"])[K + ["FS4", "belief_ch"]])
d = d.merge(chb, on=K + ["FS4"], how="left", validate="m:1")
d = d.merge(hh, on=K, how="left", validate="m:1")
assert len(d) == n0

# --------------------------------------------------------------------------- variables
f = {c[-1]: yn(d[c]) for c in FCD}
fcd_complete = pd.concat(f.values(), axis=1).notna().all(axis=1)
anyof = lambda keys: pd.concat([f[k] for k in keys], axis=1).max(axis=1)
d["psych"] = anyof("DH")
d["physical"] = anyof("CFGIJK")
d["severe"] = anyof("IK")
d["any_viol"] = np.fmax(d.psych, d.physical)
d["nonviol_only"] = ((anyof("ABE") == 1) & (d.any_viol == 0)).astype(float)
d["severity"] = np.select([d.severe == 1, d.physical == 1, d.psych == 1], [3, 2, 1], 0)
for c in ["psych", "physical", "severe", "any_viol", "nonviol_only", "severity"]:
    d.loc[~fcd_complete, c] = np.nan

d["child_age"] = d.CB3
d["child_female"] = (d.HL4 == 2).astype(float)
d["resp_is_mother"] = (d.HL14 == d.FS4) & d.HL14.notna()
d["mother_age"] = d.WB4
d["educ"] = d.welevel.where(d.welevel != 9)
d["married"] = (d.MSTATUS == 1).astype(float)
d["ceb"] = d.CEB
d["hhsize"] = d.HH48
d["urban"] = (d.HH6 == 1).astype(float)
d["rural"] = 1 - d.urban
d["LS1c"] = d.LS1.where(d.LS1.between(1, 5)); d["happiness"] = 6 - d.LS1c
d["LS2c"] = d.LS2.where(d.LS2.between(0, 10))
d["LS3c"] = d.LS3.where(d.LS3.between(1, 3))
d["LS4c"] = d.LS4.where(d.LS4.between(1, 3))
d["LS4dk"] = d.LS4.where(d.LS4.between(1, 3), np.where(d.wm_link == "both", 9, np.nan))
dvm = pd.concat([yn(d[c]) for c in DV], axis=1)
d["dv_count"] = dvm.sum(axis=1, min_count=5)
d["dv_any"] = (d.dv_count >= 1).astype(float).where(d.dv_count.notna())
d["belief"] = yn(d.FCD5).fillna(d.belief_ch)
d["no_educ"] = (d.educ == 0).astype(float).where(d.educ.notna())
d["poorest"] = (d.windex5 == 1).astype(float)
d["ls3_worse"] = (d.LS3c == 3).astype(float).where(d.LS3c.notna())
d["disab"] = (d.fsdisability == 1).astype(float)

# --------------------------------------------------------------------------- sample flow
flow = []
m = (d.FS17 == 1); flow.append(("Selected children 5-17, completed interview", m.sum()))
m &= fcd_complete; flow.append(("Discipline module answered (all 11 items)", m.sum()))
m &= (d.wm_link == "both"); flow.append(("Respondent linked to completed woman's interview", m.sum()))
base_link = m.copy()
m &= d.resp_is_mother; flow.append(("Respondent is natural mother", m.sum()))
m &= d.child_age.between(5, 14); flow.append(("Child aged 5-14", m.sum()))
wb_ok = d.LS4c.notna() & d.LS3c.notna() & d.LS2c.notna() & d.happiness.notna()
m &= wb_ok; flow.append(("Valid LS1-LS4 (analytic sample)", m.sum()))
PRIMARY = m.values
pd.DataFrame(flow, columns=["step", "n"]).to_csv(f"{OUT}/sample_flow.csv", index=False)

# --------------------------------------------------------------------------- design tools
w = d.fsweight.values.astype(float)
H = d.stratum.values; C = d.stratum.astype(str).values + "_" + d.PSU.astype(str).values
n_psu = len(np.unique(C)); n_strata = len(np.unique(H)); DDF = n_psu - n_strata

def meat(S):
    """Stratified between-PSU variance of score totals (with-replacement approx)."""
    S = pd.DataFrame(S); S["h"] = H; S["c"] = C
    tot = S.groupby(["h", "c"]).sum()
    M = np.zeros((tot.shape[1],) * 2)
    for _, g in tot.groupby(level=0):
        nh = len(g)
        if nh < 2: continue
        G = g.values - g.values.mean(0)
        M += nh / (nh - 1) * G.T @ G
    return M

def svymean(y, dom):
    """Weighted mean + design SE within domain."""
    ok = dom & ~np.isnan(y)
    ww = np.where(ok, w, 0.0); yy = np.where(ok, y, 0.0)
    mu = (ww * yy).sum() / ww.sum()
    z = ww * (yy - mu) / ww.sum()
    return mu, float(np.sqrt(meat(z[:, None])[0, 0]))

# --------------------------------------------------------------------------- design matrices
REF = {"LS4c": 1, "LS3c": 1, "LS4dk": 1, "educ": 0, "windex5": 1, "HH7": 30}
CATS = {"LS4c": [2, 3], "LS3c": [2, 3], "LS4dk": [2, 3, 9], "educ": [1, 2, 3],
        "windex5": [2, 3, 4, 5], "HH7": [10, 20, 40, 45, 50, 55, 60]}
NICE = {"LS4c": "LS4", "LS3c": "LS3", "LS4dk": "LS4dk", "educ": "educ", "windex5": "wealth", "HH7": "div"}
COV = ["child_age", "child_female", "mother_age", "educ", "married", "ceb",
       "windex5", "hhsize", "urban", "HH7"]
SPEC = {
    "M1": ["LS4c", "LS3c"] + COV,
    "M2": ["LS4c", "LS3c", "LS2c", "happiness"] + COV,
    "M3": ["LS4c", "LS3c", "LS2c", "happiness", "dv_count", "belief"] + COV,
}

def build_X(df, terms, inter=None):
    cols, names = [np.ones(len(df))], ["const"]
    for t in terms:
        if t in CATS:
            for lv in CATS[t]:
                cols.append((df[t] == lv).astype(float).where(df[t].notna()).values)
                names.append(f"{NICE[t]}_{lv}")
        else:
            cols.append(df[t].values.astype(float)); names.append(t)
    if inter:  # LS4 x wealth
        a, b = inter
        for la in CATS[a]:
            for lb in CATS[b]:
                cols.append(((df[a] == la) & (df[b] == lb)).astype(float).where(df[a].notna() & df[b].notna()).values)
                names.append(f"{NICE[a]}_{la}:{NICE[b]}_{lb}")
    return np.column_stack(cols), names

def svylogit(y, X, dom, names):
    ok = dom & ~np.isnan(y) & ~np.isnan(X).any(1)
    Xo, yo, wo = X[ok], y[ok], w[ok]
    keep = Xo.std(0) > 0; keep[0] = True          # drop empty dummies
    Xo = Xo[:, keep]; nm = [n for n, k in zip(names, keep) if k]
    b = np.zeros(Xo.shape[1])
    for _ in range(50):                            # weighted IRLS
        p = expit(Xo @ b); W = wo * p * (1 - p)
        step = np.linalg.solve(Xo.T @ (Xo * W[:, None]), Xo.T @ (wo * (yo - p)))
        b += step
        if np.abs(step).max() < 1e-10: break
    p = expit(Xo @ b)
    bread = np.linalg.inv(Xo.T @ (Xo * (wo * p * (1 - p))[:, None]))
    S = np.zeros((len(y), Xo.shape[1])); S[ok] = (wo * (yo - p))[:, None] * Xo
    V = bread @ meat(S) @ bread
    return dict(b=b, V=V, names=nm, ok=ok, X=X[:, keep], n=int(ok.sum()), bread=bread)

def coef_table(fit, outcome, model):
    se = np.sqrt(np.diag(fit["V"])); t = fit["b"] / se
    q = stats.t.ppf(0.975, DDF)
    return pd.DataFrame(dict(outcome=outcome, model=model, term=fit["names"],
                             OR=np.exp(fit["b"]), lo=np.exp(fit["b"] - q * se),
                             hi=np.exp(fit["b"] + q * se), p=2 * stats.t.sf(np.abs(t), DDF), n=fit["n"]))

def wald(fit, prefix):
    idx = [i for i, n in enumerate(fit["names"]) if n.startswith(prefix)]
    b = fit["b"][idx]; V = fit["V"][np.ix_(idx, idx)]
    F = float(b @ np.linalg.solve(V, b)) / len(idx)
    return F, float(stats.f.sf(F, len(idx), DDF)), len(idx)

def ame(fit, var_prefix, levels):
    """Average predicted probability with LS dummies set to each level; diffs vs reference."""
    X = fit["X"][fit["ok"]].copy(); wo = w[fit["ok"]]
    idx = {lv: fit["names"].index(f"{var_prefix}_{lv}") for lv in levels}
    out = {}
    for lv in [None] + levels:
        Xs = X.copy()
        for j in idx.values(): Xs[:, j] = 0
        if lv is not None: Xs[:, idx[lv]] = 1
        p = expit(Xs @ fit["b"])
        out[lv] = ((wo * p).sum() / wo.sum(), (Xs * (wo * p * (1 - p))[:, None]).sum(0) / wo.sum())
    rows = []
    for lv in levels:
        diff = out[lv][0] - out[None][0]; g = out[lv][1] - out[None][1]
        se = float(np.sqrt(g @ fit["V"] @ g))
        se_p = {k: float(np.sqrt(out[k][1] @ fit["V"] @ out[k][1])) for k in (None, lv)}
        rows.append(dict(term=f"{var_prefix}_{lv}", pred_ref=out[None][0], pred_level=out[lv][0],
                         pred_ref_se=se_p[None], pred_level_se=se_p[lv],
                         AME_pp=100 * diff, lo_pp=100 * (diff - 1.96 * se), hi_pp=100 * (diff + 1.96 * se)))
    return rows

# --------------------------------------------------------------------------- descriptives
res = {"n_psu": n_psu, "n_strata": n_strata, "design_df": DDF, "n_primary": int(PRIMARY.sum())}
T1 = [("child_age", "Child age, mean (years)", 1), ("child_female", "Child female, %", 100),
      ("mother_age", "Mother age, mean (years)", 1), ("no_educ", "Mother no education, %", 100),
      ("poorest", "Poorest wealth quintile, %", 100), ("rural", "Rural, %", 100),
      ("LS2c", "Life ladder, mean (0-10)", 1), ("ls3_worse", "Life worsened over past year, %", 100),
      ("dv_any", "Justifies wife-beating (>=1 reason), %", 100),
      ("belief", "Believes physical punishment needed, %", 100), ("disab", "Child functional difficulty, %", 100)]
groups = [("Better", d.LS4c.values == 1), ("Same", d.LS4c.values == 2), ("Worse", d.LS4c.values == 3), ("Total", np.ones(len(d), bool))]
rows = [dict(characteristic="n (unweighted)", **{g: int((PRIMARY & m_).sum()) for g, m_ in groups})]
rows.append(dict(characteristic="Weighted share, %", **{g: round(100 * svymean(m_.astype(float), PRIMARY)[0], 1) for g, m_ in groups}))
for v, lab, k in T1:
    rows.append(dict(characteristic=lab, **{g: round(k * svymean(d[v].values.astype(float), PRIMARY & m_)[0], 1) for g, m_ in groups}))
pd.DataFrame(rows).to_csv(f"{OUT}/table1_characteristics.csv", index=False)

prev = []
for y in ["any_viol", "psych", "physical", "severe", "nonviol_only"]:
    for g, m_ in groups:
        mu, se = svymean(d[y].values.astype(float), PRIMARY & m_)
        prev.append(dict(outcome=y, LS4=g, pct=round(100 * mu, 1), lo=round(100 * (mu - 1.96 * se), 1), hi=round(100 * (mu + 1.96 * se), 1)))
pd.DataFrame(prev).to_csv(f"{OUT}/prevalence_by_LS4.csv", index=False)

cross = []
for a in [1, 2, 3]:
    for b_ in [1, 2, 3]:
        cross.append(dict(LS3=a, LS4=b_, pct=round(100 * svymean(((d.LS3c == a) & (d.LS4c == b_)).astype(float).values, PRIMARY)[0], 1)))
pd.DataFrame(cross).to_csv(f"{OUT}/LS3_by_LS4_weighted_share.csv", index=False)
res["LS3_dist"] = {k: round(100 * svymean((d.LS3c == k).astype(float).values, PRIMARY)[0], 1) for k in [1, 2, 3]}
res["LS2_mean"] = svymean(d.LS2c.values, PRIMARY)
res["LS2_sd"] = float(np.sqrt(np.cov(d.LS2c[PRIMARY], aweights=w[PRIMARY])))
res["LS4_DK_n_among_linked_mothers"] = int(((d.LS4dk == 9) & base_link & d.resp_is_mother & d.child_age.between(5, 14)).sum())

# --------------------------------------------------------------------------- main models
tabs, ames, walds = [], [], {}
for y in ["any_viol", "physical", "severe", "psych"]:
    for mdl in ["M1", "M2", "M3"]:
        X, nm = build_X(d, SPEC[mdl])
        fit = svylogit(d[y].values.astype(float), X, PRIMARY, nm)
        tabs.append(coef_table(fit, y, mdl))
        walds[f"{y}_{mdl}_LS4"] = wald(fit, "LS4_")
        walds[f"{y}_{mdl}_LS3"] = wald(fit, "LS3_")
        if mdl == "M2":
            for r in ame(fit, "LS4", [2, 3]) + ame(fit, "LS3", [2, 3]):
                ames.append(dict(outcome=y, **r))
            if y == "any_viol": fit_m2 = fit

# M4: LS4 x wealth
X, nm = build_X(d, SPEC["M2"], inter=("LS4c", "windex5"))
fit4 = svylogit(d.any_viol.values.astype(float), X, PRIMARY, nm)
tabs.append(coef_table(fit4, "any_viol", "M4"))
fit4s = svylogit(d.severe.values.astype(float), X, PRIMARY, nm)
tabs.append(coef_table(fit4s, "severe", "M4"))
idx_s = [i for i, n in enumerate(fit4s["names"]) if ":" in n]
bS, VS = fit4s["b"][idx_s], fit4s["V"][np.ix_(idx_s, idx_s)]
FS_ = float(bS @ np.linalg.solve(VS, bS)) / len(idx_s)
walds["severe_M4_interaction"] = (FS_, float(stats.f.sf(FS_, len(idx_s), DDF)), len(idx_s))
idx = [i for i, n in enumerate(fit4["names"]) if ":" in n]
bI, VI = fit4["b"][idx], fit4["V"][np.ix_(idx, idx)]
F = float(bI @ np.linalg.solve(VI, bI)) / len(idx)
walds["any_viol_M4_interaction"] = (F, float(stats.f.sf(F, len(idx), DDF)), len(idx))
# predicted gap (worse - better) by wealth quintile from M4
gap = []
Xo = fit4["X"][fit4["ok"]]; wo = w[fit4["ok"]]; nmk = fit4["names"]
for q in [1, 2, 3, 4, 5]:
    preds = {}
    for lv in [1, 3]:
        Xs = Xo.copy()
        for j, n in enumerate(nmk):
            if n.startswith("LS4_") or n.startswith("wealth_"): Xs[:, j] = 0
        if lv != 1: Xs[:, nmk.index(f"LS4_{lv}")] = 1
        if q != 1: Xs[:, nmk.index(f"wealth_{q}")] = 1
        if lv != 1 and q != 1 and f"LS4_{lv}:wealth_{q}" in nmk: Xs[:, nmk.index(f"LS4_{lv}:wealth_{q}")] = 1
        preds[lv] = (wo * expit(Xs @ fit4["b"])).sum() / wo.sum()
    gap.append(dict(wealth_quintile=q, pred_better=preds[1], pred_worse=preds[3], gap_pp=100 * (preds[3] - preds[1])))
pd.DataFrame(gap).to_csv(f"{OUT}/M4_gap_by_wealth.csv", index=False)

# M5: non-violent only
X, nm = build_X(d, SPEC["M2"])
fit5 = svylogit(d.nonviol_only.values.astype(float), X, PRIMARY, nm)
tabs.append(coef_table(fit5, "nonviol_only", "M5"))
walds["nonviol_M5_LS4"] = wald(fit5, "LS4_")
for r in ame(fit5, "LS4", [2, 3]): ames.append(dict(outcome="nonviol_only", **r))

or_tab = pd.concat(tabs); or_tab.to_csv(f"{OUT}/odds_ratios.csv", index=False)
pd.DataFrame(ames).to_csv(f"{OUT}/AME_M2.csv", index=False)
pd.DataFrame([dict(test=k, F=v[0], p=v[1], df1=v[2], df2=DDF) for k, v in walds.items()]).to_csv(f"{OUT}/wald_tests.csv", index=False)

# Holm across the 3 secondary outcomes (joint LS4 test, M2)
sec = {y: walds[f"{y}_M2_LS4"][1] for y in ["physical", "severe", "psych"]}
order = sorted(sec, key=sec.get); holm, run = {}, 0
for i, y in enumerate(order):
    run = max(run, min(1, (3 - i) * sec[y])); holm[y] = run
res["holm_secondary_LS4_M2"] = holm

# --------------------------------------------------------------------------- ordinal (proportional odds) M2
X, nm = build_X(d, SPEC["M2"])
yv = d.severity.values; ok = PRIMARY & ~np.isnan(yv) & ~np.isnan(X).any(1)
Xo = X[ok][:, 1:]; yo = yv[ok].astype(int); wo = w[ok]; nmo = nm[1:]
mu_, sd_ = Xo.mean(0), Xo.std(0); Z = (Xo - mu_) / sd_      # standardize for stability
def ll_obs(th, Z=Z, yo=yo):
    a = np.cumsum(np.r_[th[0], np.exp(th[1:3])]); b = th[3:]
    eta = Z @ b
    cum = np.column_stack([np.zeros(len(eta)), expit(a[None, :] - eta[:, None]), np.ones(len(eta))])
    pr = cum[np.arange(len(yo)), yo + 1] - cum[np.arange(len(yo)), yo]
    return np.log(np.clip(pr, 1e-300, None))
th0 = np.r_[-1, 0, 0, np.zeros(Z.shape[1])]
opt = optimize.minimize(lambda t: -(wo * ll_obs(t)).sum() / wo.sum(), th0, method="BFGS", options={"gtol": 1e-8, "maxiter": 5000})
th = opt.x; eps = 1e-5
Sobs = np.column_stack([(ll_obs(th + eps * e) - ll_obs(th - eps * e)) / (2 * eps) for e in np.eye(len(th))])
Hm = np.zeros((len(th),) * 2)
for j, e in enumerate(np.eye(len(th))):
    gp = (wo[:, None] * np.column_stack([(ll_obs(th + eps * e + 1e-4 * f_) - ll_obs(th + eps * e - 1e-4 * f_)) / 2e-4 for f_ in np.eye(len(th))])).sum(0)
    gm = (wo[:, None] * np.column_stack([(ll_obs(th - eps * e + 1e-4 * f_) - ll_obs(th - eps * e - 1e-4 * f_)) / 2e-4 for f_ in np.eye(len(th))])).sum(0)
    Hm[j] = (gp - gm) / (2 * eps)
bread_o = np.linalg.inv(-Hm)
S = np.zeros((len(d), len(th))); S[ok] = wo[:, None] * Sobs
Vo = bread_o @ meat(S) @ bread_o
b_o = th[3:] / sd_; se_o = np.sqrt(np.diag(Vo)[3:]) / sd_
q = stats.t.ppf(0.975, DDF)
pd.DataFrame(dict(term=nmo, OR=np.exp(b_o), lo=np.exp(b_o - q * se_o), hi=np.exp(b_o + q * se_o),
                  p=2 * stats.t.sf(np.abs(b_o / se_o), DDF))).to_csv(f"{OUT}/ordinal_severity_M2.csv", index=False)
res["ordinal_converged"] = bool(opt.success); res["ordinal_msg"] = opt.message; res["ordinal_gradnorm"] = float(np.abs(opt.jac).max())

# --------------------------------------------------------------------------- robustness
rob = []
def rob_fit(label, dom, spec=SPEC["M2"]):
    X, nm = build_X(d, spec)
    for yname in ["any_viol", "severe"]:
        fit = svylogit(d[yname].values.astype(float), X, dom, nm)
        t = coef_table(fit, yname, label); rob.append(t[t.term.str.startswith("LS4")])
base = base_link.values & wb_ok.values
rob_fit("R1 ages 5-17, mothers", base & d.resp_is_mother.values & (d.child_age.values >= 5))
rob_fit("R2 all caretakers, 5-14", base & d.child_age.between(5, 14).values)
dk_dom = base_link.values & d.resp_is_mother.values & d.child_age.between(5, 14).values & \
         d.LS4dk.notna().values & d.LS3c.notna().values & d.LS2c.notna().values & d.happiness.notna().values
rob_fit("R3 LS4 no-response as category", dk_dom, ["LS4dk", "LS3c", "LS2c", "happiness"] + COV)
for dv_code in CATS["HH7"] + [30]:
    spec = SPEC["M2"]
    rob_fit(f"R6 drop division {int(dv_code)}", PRIMARY & (d.HH7.values != dv_code))
rob_fit("R7 + child functional difficulty", PRIMARY, SPEC["M2"] + ["disab"])
pd.concat(rob).to_csv(f"{OUT}/robustness_LS4.csv", index=False)

# --------------------------------------------------------------------------- E-values
prev = {y: svymean(d[y].values.astype(float), PRIMARY)[0] for y in ["any_viol", "severe"]}
prev_any = prev["any_viol"]
def evalue(or_, lo, hi, common):
    cv = (lambda x: np.sqrt(x)) if common else (lambda x: x)
    rr, l, h = cv(or_), cv(lo), cv(hi)
    if rr < 1: rr, l, h = 1 / rr, 1 / h, 1 / l
    ev = lambda r: r + np.sqrt(r * (r - 1))
    return rr, ev(rr), (1.0 if l <= 1 else ev(l))
evs = []
for _, r in or_tab[or_tab.outcome.isin(["any_viol", "severe"]) & or_tab.model.isin(["M1", "M2", "M3"]) & or_tab.term.str.match(r"LS[34]_")].iterrows():
    rr, e1, e2 = evalue(r.OR, r.lo, r.hi, prev[r.outcome] > 0.15)
    evs.append(dict(outcome=r.outcome, model=r.model, term=r.term, OR=r.OR, lo=r.lo, hi=r.hi, RR_approx=rr, evalue_point=e1, evalue_ci=e2))
pd.DataFrame(evs).to_csv(f"{OUT}/evalues.csv", index=False)

# --------------------------------------------------------------------------- multilevel (unweighted, random intercept for PSU)
ML_TABS = []
for YML in ['any_viol', 'severe']:
    X, nm = build_X(d, SPEC["M2"])
    yv = d[YML].values; ok = PRIMARY & ~np.isnan(yv) & ~np.isnan(X).any(1)
    Xo = X[ok]; yo = yv[ok]; keep = Xo.std(0) > 0; keep[0] = True; Xo = Xo[:, keep]; nmm = [n for n, k in zip(nm, keep) if k]
    mu_, sd_ = Xo.mean(0), Xo.std(0); mu_[0], sd_[0] = 0, 1; Z = (Xo - mu_) / sd_
    cl = pd.factorize(C[ok])[0]; ncl = cl.max() + 1
    gh_x, gh_w = np.polynomial.hermite.hermgauss(30)
    def ml_negll_grad(par):
        b, ls = par[:-1], par[-1]; s = np.exp(ls)
        bq = np.sqrt(2) * s * gh_x                                  # Q nodes
        eta = (Z @ b)[:, None] + bq[None, :]
        ll_i = yo[:, None] * log_expit(eta) + (1 - yo[:, None]) * log_expit(-eta)
        llc = np.zeros((ncl, len(gh_x))); np.add.at(llc, cl, ll_i)
        a = llc + np.log(gh_w / np.sqrt(np.pi))[None, :]
        amax = a.max(1, keepdims=True); L = np.log(np.exp(a - amax).sum(1)) + amax[:, 0]
        post = np.exp(a - L[:, None])                               # ncl x Q
        r = yo[:, None] - expit(eta)                                # n x Q
        pi = post[cl]                                               # n x Q
        gb = Z.T @ (pi * r).sum(1)
        gs = (pi * r * bq[None, :]).sum()
        return -L.sum(), -np.r_[gb, gs]
    p0 = np.r_[np.zeros(Z.shape[1]), np.log(0.5)]
    optm = optimize.minimize(ml_negll_grad, p0, jac=True, method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-7})
    pm = optm.x; Hn = np.zeros((len(pm),) * 2); h_ = 1e-5
    for j in range(len(pm)):
        e = np.zeros(len(pm)); e[j] = h_
        Hn[j] = (ml_negll_grad(pm + e)[1] - ml_negll_grad(pm - e)[1]) / (2 * h_)
    Vm = np.linalg.inv((Hn + Hn.T) / 2)
    bm = pm[:-1] / sd_; sem = np.sqrt(np.diag(Vm)[:-1]) / sd_
    s2 = np.exp(2 * pm[-1]); icc = s2 / (s2 + np.pi ** 2 / 3)
    mlt = pd.DataFrame(dict(term=nmm, OR=np.exp(bm), lo=np.exp(bm - 1.96 * sem), hi=np.exp(bm + 1.96 * sem),
                            p=2 * stats.norm.sf(np.abs(bm / sem))))
    mlt = pd.concat([mlt, pd.DataFrame([dict(term="cluster_variance", OR=s2), dict(term="ICC", OR=icc)])])
    mlt.insert(0, "outcome", YML); ML_TABS.append(mlt)
    res[f"ml_{YML}"] = dict(converged=bool(optm.success), n=int(ok.sum()), clusters=int(ncl), icc=float(icc))


pd.concat(ML_TABS).to_csv(f"{OUT}/multilevel_M2.csv", index=False)
res['prev'] = prev

json.dump(res, open(f"{OUT}/summary.json", "w"), indent=2, default=float)
print(json.dumps(res, indent=2, default=float))
print(pd.DataFrame(flow, columns=["step", "n"]).to_string(index=False))
