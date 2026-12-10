"""Post-hoc ensembles from cached member scores (see ens_core.py for the protocol).

Every combiner is FITTED ON INNER OOF SCORES ONLY (5-fold over the training device's original rows; clean OOF rows
plus the same rows under the 13 stress scenarios), then APPLIED to the outer members' scores on the test device.

Combiners
  single        a member's own prediction (SVM: OvO vote = SVC.predict)
  soft          weighted mean of (calibrated) probabilities; weights on a simplex grid chosen by inner J
  logsoft       weighted mean of log-probabilities (geometric pooling)
  rank          weighted mean of per-class ECDF ranks (ECDF of each class column on the inner OOF scores)
  stack         multinomial LR meta-learner on [SVM OvO decision values, log-probas of the others]; its C chosen
                by GroupKFold (groups = original row id) inside the OOF rows
  gate          use the first member (SVM) unless its calibrated top-2 margin < t, then use soft(SVM, others);
                t chosen by inner J
  vote          hard majority vote, ties -> first member
SVM calibration: 'platt' = per-class sigmoid on sklearn's ovr-shaped decision (as CalibratedClassifierCV(
method='sigmoid', ensemble=False) with grouped folds), or 'lrcal' = multinomial LR on the 15 OvO values.
Inner objective J = 0.5 * clean OOF accuracy + 0.5 * mean stressed OOF accuracy.
"""
import itertools
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import ens_core as E

EPS = 1e-6


# ----------------------------------------------------------------------------- calibration
class Platt:
    def fit(self, dec, y):
        s = E.ovr_from_ovo(dec)
        self.ab = []
        for c in range(6):
            lr = LogisticRegression(C=1e4, max_iter=1000).fit(s[:, [c]], (y == c).astype(int))
            self.ab.append((float(lr.coef_[0, 0]), float(lr.intercept_[0])))
        return self

    def __call__(self, dec):
        s = E.ovr_from_ovo(dec)
        p = np.stack([1 / (1 + np.exp(-(a * s[:, c] + b))) for c, (a, b) in enumerate(self.ab)], 1)
        return p / p.sum(1, keepdims=True)


class LRCal:
    def __init__(self, C=1.0):
        self.C = C

    def fit(self, dec, y):
        self.lr = LogisticRegression(C=self.C, max_iter=3000).fit(dec, y)
        return self

    def __call__(self, dec):
        return self.lr.predict_proba(dec)


class Ident:
    def fit(self, p, y):
        return self

    def __call__(self, p):
        return np.clip(p, EPS, 1)


# ----------------------------------------------------------------------------- data
class Data:
    """Scores of a list of members for one seed: inner OOF (14 sets) and outer (n_sets) for both directions."""

    def __init__(self, names, i, n_seeds=3):
        self.names, self.i = names, i
        self.ovo = {}
        self.inn, self.out, self.yin, self.yt, self.ids = {}, {}, {}, {}, {}
        for d in E.DIRS:
            for nm in names:
                S, sn, yt = E.load_outer(nm, d, i, n_seeds)
                self.out[(nm, d)] = S
                self.set_names, self.yt[d] = sn, yt
                Si, y, v = E.load_inner(nm, d, i)
                self.inn[(nm, d)], self.yin[d], self.ids[d] = Si, y, v
                self.ovo[nm] = S.shape[-1] == 15


OBJ = "J"
_I_N1 = 1 + E.SCEN.index("S5 noise 1.0")


def J_of(pred14, y, obj=None):
    """Inner objective. J = 0.5 clean + 0.5 mean stress; Jrob = 0.5 clean + 0.25 mean stress + 0.25 S5 noise 1.0."""
    obj = obj or OBJ
    m = E.inner_metrics(pred14, y)
    if obj == "J":
        return m["J"]
    n1 = 100 * float(np.mean(pred14[_I_N1] == y))
    return 0.5 * m["clean"] + 0.25 * m["stress"] + 0.25 * n1


def flat(S):
    return S.reshape(-1, S.shape[-1])


def calibrators(D, d, cal, rows="all"):
    cals = {}
    for nm in D.names:
        Si, y = D.inn[(nm, d)], D.yin[d]
        X, Y = (flat(Si), np.tile(y, len(Si))) if rows == "all" else (Si[0], y)
        c = (Platt() if cal == "platt" else LRCal()) if D.ovo[nm] else Ident()
        cals[nm] = c.fit(X, Y)
    return cals


def probs(D, d, cals, which):
    """Calibrated probabilities (sets, n, 6) per member, for the inner OOF ('inn') or the outer ('out') sets."""
    src = D.inn if which == "inn" else D.out
    out = {}
    for nm in D.names:
        S = src[(nm, d)]
        out[nm] = cals[nm](flat(S)).reshape(S.shape[:-1] + (6,))
    return out


def simplex(m, step):
    k = int(round(1 / step))
    for c in itertools.product(range(k + 1), repeat=m):
        if sum(c) == k:
            yield np.array(c) / k


# ----------------------------------------------------------------------------- rules
def rule_predict(rule, D, d):
    """Fit the rule on inner OOF of direction d, return (outer predictions (sets, n), info dict)."""
    kind = rule["kind"]
    global OBJ
    OBJ = rule.get("obj", "J")
    names = D.names
    y = D.yin[d]
    if kind == "single":
        nm = names[0]
        S = D.out[(nm, d)]
        return E.pred_from(S, D.ovo[nm]), dict(J=J_of(E.pred_from(D.inn[(nm, d)], D.ovo[nm]), y))
    cals = calibrators(D, d, rule.get("cal", "platt"), rule.get("rows", "all"))
    Pin, Pout = probs(D, d, cals, "inn"), probs(D, d, cals, "out")
    if kind == "cal_single":
        return Pout[names[0]].argmax(-1), dict(J=J_of(Pin[names[0]].argmax(-1), y))
    if kind in ("soft", "logsoft", "rank"):
        if kind == "rank":
            ref = {nm: np.sort(flat(Pin[nm]), 0) for nm in names}

            def tr(P, nm):
                R = np.stack([np.searchsorted(ref[nm][:, c], P[..., c].ravel()).reshape(P.shape[:-1])
                              for c in range(6)], -1)
                return R / len(ref[nm])
            Tin = {nm: tr(Pin[nm], nm) for nm in names}
            Tout = {nm: tr(Pout[nm], nm) for nm in names}
        elif kind == "logsoft":
            Tin = {nm: np.log(np.clip(Pin[nm], EPS, 1)) for nm in names}
            Tout = {nm: np.log(np.clip(Pout[nm], EPS, 1)) for nm in names}
        else:
            Tin, Tout = Pin, Pout
        if "w" in rule:
            grid = [np.array(rule["w"], float)]
        else:
            grid = list(simplex(len(names), rule.get("step", 0.05 if len(names) == 2 else 0.1)))
        best, curve = None, []
        for w in grid:
            pr = sum(wk * Tin[nm] for wk, nm in zip(w, names)).argmax(-1)
            j = J_of(pr, y)
            curve.append((w.tolist(), j))
            if best is None or j > best[1] + 1e-9:
                best = (w, j)
        w = best[0]
        jstd = J_of(sum(wk * Tin[nm] for wk, nm in zip(w, names)).argmax(-1), y, "J")
        return sum(wk * Tout[nm] for wk, nm in zip(w, names)).argmax(-1), dict(w=w.tolist(), J=jstd, Jsel=best[1],
                                                                              curve=curve)
    if kind == "stack":
        def fe(src, which):
            parts = []
            for nm in names:
                S = src[(nm, d)]
                parts.append(S if D.ovo[nm] else np.log(np.clip(S, EPS, 1)))
            return np.concatenate(parts, -1)
        Fin, Fout = fe(D.inn, "inn"), fe(D.out, "out")
        rows = rule.get("rows", "all")
        X = flat(Fin) if rows == "all" else Fin[0]
        Y = np.tile(y, len(Fin)) if rows == "all" else y
        G = np.tile(D.ids[d], len(Fin)) if rows == "all" else D.ids[d]
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Xs = (X - mu) / sd
        bestC, bestacc, bestJ = None, -1, None
        for C in rule.get("Cs", [0.01, 0.1, 1.0, 10.0]):
            oof = np.empty(len(Y), int)
            for tr, va in GroupKFold(5).split(Xs, Y, G):
                oof[va] = LogisticRegression(C=C, max_iter=2000).fit(Xs[tr], Y[tr]).predict(Xs[va])
            acc = float(np.mean(oof == Y))
            if acc > bestacc:
                bestC, bestacc = C, acc
                bestJ = J_of(oof.reshape(len(Fin), -1), y) if rows == "all" else None
        lr = LogisticRegression(C=bestC, max_iter=3000).fit(Xs, Y)
        P = lr.predict(((flat(Fout) - mu) / sd)).reshape(Fout.shape[:-1])
        return P, dict(C=bestC, cv_acc=bestacc, J=bestJ, _lr=lr, _mu=mu, _sd=sd)
    if kind == "gate":
        first, rest = names[0], names[1:]
        w = rule.get("w_rest", None)

        def comb(P):
            o = sum(P[nm] for nm in rest) / len(rest)
            return 0.5 * P[first] + 0.5 * o
        base_in = E.pred_from(D.inn[(first, d)], D.ovo[first]) if rule.get("svm_vote", True) else Pin[first].argmax(-1)
        base_out = E.pred_from(D.out[(first, d)], D.ovo[first]) if rule.get("svm_vote", True) else Pout[first].argmax(-1)
        srt = np.sort(Pin[first], -1)
        mar_in = srt[..., -1] - srt[..., -2]
        srt = np.sort(Pout[first], -1)
        mar_out = srt[..., -1] - srt[..., -2]
        alt_in, alt_out = comb(Pin).argmax(-1), comb(Pout).argmax(-1)
        best, curve = None, []
        for t in rule.get("ts", [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01]):
            pr = np.where(mar_in < t, alt_in, base_in)
            j = J_of(pr, y)
            curve.append((t, j, float(np.mean(mar_in[0] < t))))
            if best is None or j > best[1] + 1e-9:
                best = (t, j)
        t = best[0]
        jstd = J_of(np.where(mar_in < t, alt_in, base_in), y, "J")
        return np.where(mar_out < t, alt_out, base_out), dict(t=t, J=jstd, Jsel=best[1], curve=curve,
                                                              frac_deferred=float(np.mean(mar_out[0] < t)))
    if kind == "vote":
        preds = [E.pred_from(D.out[(nm, d)], D.ovo[nm]) for nm in names]
        P = np.stack(preds, -1)
        cnt = np.stack([(P == c).sum(-1) for c in range(6)], -1)
        mx = cnt.max(-1, keepdims=True)
        # majority; ties broken in favour of the first member's label
        maj = cnt.argmax(-1)
        tie = (cnt == mx).sum(-1) > 1
        first_in_tie = np.take_along_axis(cnt, P[..., :1], -1)[..., 0] == mx[..., 0]
        out = np.where(tie & first_in_tie, P[..., 0], maj)
        return out, {}
    raise ValueError(kind)


def evaluate(rule, members, seeds=(0,), n_seeds=3, ref_rule=None, ref_members=None):
    """Outer metrics per seed for an ensemble rule, plus McNemar + verdict vs the reference (default: SVM_REF)."""
    from members import SVM_REF
    ref_rule = ref_rule or dict(kind="single")
    ref_members = ref_members or [SVM_REF.name]
    TRUE = E.true_pooled()
    per = []
    for i in seeds:
        D = Data(members, i, n_seeds)
        Dr = D if members == ref_members else Data(ref_members, i, n_seeds)
        preds, info, rp = {}, {}, {}
        for d in E.DIRS:
            preds[d], info[d] = rule_predict(rule, D, d)
            rp[d], _ = rule_predict(ref_rule, Dr, d)
        m = E.outer_metrics(preds, D.yt, D.set_names)
        r = E.outer_metrics(rp, Dr.yt, Dr.set_names)
        c = E.compare(m, r, TRUE)
        m.update(seed=i, mc=c, info={d: {k: v for k, v in info[d].items() if k != "curve" and not k.startswith("_")}
                                     for d in E.DIRS},
                 curves={d: info[d].get("curve") for d in E.DIRS}, ref_clean=r["clean"])
        per.append(m)
    return per


def agg(per):
    g = lambda k: np.array([p[k] for p in per])
    out = {k: [float(g(k).mean()), float(g(k).std(ddof=1)) if len(per) > 1 else 0.0]
           for k in ("clean", "clean_AB", "clean_BA", "st_mean", "st_p5", "st_worst", "hold")}
    out["verdicts"] = [p["mc"]["verdict"] for p in per]
    out["mcnemar"] = [[p["mc"]["n10"], p["mc"]["n01"], round(p["mc"]["p"], 3)] for p in per]
    out["per_scen"] = {sc: float(np.mean([p["per_scen"][sc] for p in per])) for sc in per[0]["per_scen"]}
    for k in ("prec", "rec", "f1"):
        out[k] = np.mean([p[k] for p in per], 0).tolist()
    out["cm"] = np.sum([p["cm"] for p in per], 0).tolist()
    out["info"] = [p["info"] for p in per]
    out["seeds"] = [p["seed"] for p in per]
    js = [p["info"][d].get("J") for p in per for d in E.DIRS]
    out["inner_J"] = float(np.mean(js)) if all(j is not None for j in js) else None
    return out
