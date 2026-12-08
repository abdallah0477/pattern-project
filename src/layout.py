"""Feature-family layout used ONLY to choose column groups for training augmentation.

This is a hypothesis taken from the public UCI-HAR 561-feature layout; on our data it was
checked indirectly (per-class means, min = -1 floors, log-slope by gain type; see
research/t2_gain/t2_gain_findings.md). The preprocessing itself does not depend on it.

Gain types: L = linear in signal magnitude, E = energy (gain squared),
S = signed linear, I = roughly invariant to a positive gain.
"""
import numpy as np


def _t_block(name):
    n, t = [], []

    def add(stat, typ, k):
        for i in range(k):
            n.append(f"{name}-{stat}{i}")
            t.append(typ)

    add("mean", "S", 3)
    add("std", "L", 3)
    add("mad", "L", 3)
    add("max", "S", 3)
    add("min", "S", 3)
    add("sma", "L", 1)
    add("energy", "E", 3)
    add("iqr", "L", 3)
    add("entropy", "I", 3)
    add("arCoeff", "I", 12)
    add("correlation", "I", 3)
    return n, t


def _t_mag(name):
    n, t = [], []
    for stat, typ in [("mean", "L"), ("std", "L"), ("mad", "L"), ("max", "L"), ("min", "L"), ("sma", "L"),
                      ("energy", "E"), ("iqr", "L"), ("entropy", "I")]:
        n.append(f"{name}-{stat}")
        t.append(typ)
    for i in range(4):
        n.append(f"{name}-arCoeff{i}")
        t.append("I")
    return n, t


def _f_block(name):
    n, t = [], []

    def add(stat, typ, k):
        for i in range(k):
            n.append(f"{name}-{stat}{i}")
            t.append(typ)

    for stat in ["mean", "std", "mad", "max", "min"]:
        add(stat, "L", 3)
    add("sma", "L", 1)
    add("energy", "E", 3)
    add("iqr", "L", 3)
    add("entropy", "I", 3)
    add("maxInds", "I", 3)
    add("meanFreq", "I", 3)
    add("skewkurt", "I", 6)
    add("bandsEnergy", "E", 42)
    return n, t


def _f_mag(name):
    n, t = [], []
    for stat, typ in [("mean", "L"), ("std", "L"), ("mad", "L"), ("max", "L"), ("min", "L"), ("sma", "L"),
                      ("energy", "E"), ("iqr", "L"), ("entropy", "I"), ("maxInds", "I"), ("meanFreq", "I"),
                      ("skewness", "I"), ("kurtosis", "I")]:
        n.append(f"{name}-{stat}")
        t.append(typ)
    return n, t


def _build():
    fams = []
    for nm in ["tBodyAcc", "tGravityAcc", "tBodyAccJerk", "tBodyGyro", "tBodyGyroJerk"]:
        fams.append((nm, _t_block(nm)))
    for nm in ["tBodyAccMag", "tGravityAccMag", "tBodyAccJerkMag", "tBodyGyroMag", "tBodyGyroJerkMag"]:
        fams.append((nm, _t_mag(nm)))
    for nm in ["fBodyAcc", "fBodyAccJerk", "fBodyGyro"]:
        fams.append((nm, _f_block(nm)))
    for nm in ["fBodyAccMag", "fBodyAccJerkMag", "fBodyGyroMag", "fBodyGyroJerkMag"]:
        fams.append((nm, _f_mag(nm)))
    fams.append(("angle", ([f"angle{i}" for i in range(7)], ["I"] * 7)))
    names, types, famid = [], [], []
    for k, (_, (n, t)) in enumerate(fams):
        names += n
        types += t
        famid += [k] * len(n)
    assert len(names) == 561, len(names)
    return [f[0] for f in fams], names, np.array(types), np.array(famid)


FAMILY_NAMES, FEATURE_NAMES, TYPES, FAMID = _build()


def family_type_groups(keep, offset_block, min_size=3):
    """Groups of kept columns sharing (family, gain type, inside/outside offset block).

    Order matters: augmentation draws groups by index with a seeded RNG.
    """
    keep = np.asarray(keep)
    in_off = np.isin(np.arange(561), offset_block)
    in_keep = np.isin(np.arange(561), keep)
    groups = []
    for k in range(len(FAMILY_NAMES)):
        for reg in (True, False):
            for ty in ["L", "E", "S", "I"]:
                idx = np.where((FAMID == k) & (in_off == reg) & in_keep & (TYPES == ty))[0]
                if len(idx) >= min_size:
                    groups.append(idx)
    return groups
