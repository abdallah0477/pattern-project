"""Self-contained fitted models for saving with joblib (models/ at the repo root).

DeployedModel.predict(X_raw) takes raw (n, 561) rows; predict_row(x) one raw 561-vector.
It holds one HARPreprocessor per augmentation used by its members, the fitted members, and the combiner state
(Platt calibrators, weights, gate threshold or stacking LR), all fitted exactly as in the study (outer fit for the
members, inner OOF for the combiner).
"""
import numpy as np

import ens_core as E


class DeployedModel:
    def __init__(self, preps, members, rule, state, meta):
        self.preps = preps            # {aug_key: HARPreprocessor}
        self.members = members        # list of fitted ens_core.Member (score() works)
        self.rule = rule
        self.state = state
        self.meta = meta

    def _scores(self, X):
        Z = {k: p.transform(X) for k, p in self.preps.items()}
        out = []
        for m in self.members:
            key = m.aug if isinstance(m.aug, str) else str(tuple(m.aug))
            sc = m.score_all(Z[key])
            out.append(sc[self.meta["member_outputs"][len(out)]])
        return out

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, np.float64))
        return self._combine(self._scores(X))

    def _row_scores(self, x):
        """Single-row path: transform_row per preprocessor, then each member's own fast scorer (no batching)."""
        z = {k: p.transform_row(x) for k, p in self.preps.items()}
        out = []
        for m, name in zip(self.members, self.meta["member_outputs"]):
            key = m.aug if isinstance(m.aug, str) else str(tuple(m.aug))
            v = np.clip(z[key], -m.clip, m.clip) if m.clip else z[key]
            if m.kind == "svm":
                out.append(m.fast.decisions(v)[None])
            elif m.kind == "xgb":
                k = int(name.rsplit("_n", 1)[1]) if m.stages else 0
                out.append(m.model.get_booster().inplace_predict(v[None], iteration_range=(0, k)).reshape(1, -1))
            else:
                out.append(m.model.predict_proba(v[None]))
        return out

    def predict_row(self, x):
        """One raw 561-vector -> label, via transform_row and per-member single-row scorers."""
        return self._combine(self._row_scores(np.asarray(x, np.float64)))[0]

    def _combine(self, S):
        k = self.rule["kind"]
        ovo = [s.shape[-1] == 15 for s in S]
        if k == "single":
            return E.pred_from(S[0], ovo[0])
        if k == "stack":
            F = np.concatenate([s if o else np.log(np.clip(s, 1e-6, 1)) for s, o in zip(S, ovo)], -1)
            return self.state["lr"].predict((F - self.state["mu"]) / self.state["sd"])
        P = [c(s) for c, s in zip(self.state["cals"], S)]
        if k in ("soft", "cal_single"):
            w = self.state.get("w", [1.0])
            return sum(wi * p for wi, p in zip(w, P)).argmax(-1)
        if k == "logsoft":
            return sum(wi * np.log(np.clip(p, 1e-6, 1)) for wi, p in zip(self.state["w"], P)).argmax(-1)
        if k == "gate":
            base = E.pred_from(S[0], ovo[0])
            srt = np.sort(P[0], -1)
            alt = (0.5 * P[0] + 0.5 * sum(P[1:]) / len(P[1:])).argmax(-1)
            return np.where(srt[:, -1] - srt[:, -2] < self.state["t"], alt, base)
        raise ValueError(k)

