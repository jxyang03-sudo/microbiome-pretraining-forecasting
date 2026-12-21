"""The preflight stage fits only on HMP2. The score stage reads the saved numerical parameters and never refits."""
from itertools import product
from collections import Counter
from pathlib import Path

import numpy as np

from submission.unified_abc_v1_posthoc3 import lme_paired as lp, pairing as pa
from submission.unified_abc_v1_posthoc6 import paired6 as p6, ridge as rg

from .panel import MODELS, LEVELS, require, read, checked, sha

PRIOR = Path("benchmarks/unified_abc_v1_posthoc6b/paired6b.json")
PRIOR_SHA = "6a7d24bee5c15198fd27b9d16ce0e13de08123527bf6687ae2b87bb1b652e855"
METHODS = ("LME", "pooled ridge")


def close(x, ref):
    if isinstance(ref, list):
        require(len(x) == len(ref), "Different aggregate lengths")
        for a, b in zip(x, ref):
            close(a, b)
    else:
        require(pa.close(x, ref), "HMP2 reference aggregate differs")


def fit_one(method, data, train, val):
    if method == "LME":
        tr = [(np.r_[data[k][0], data[k][2]], np.r_[data[k][1], data[k][3]]) for k in train]
        lam, beta = lp.select(tr, [data[k][:4] for k in val])
        return f"{lam[0]}|{lam[1]}", dict(lam=np.array(lam), beta=beta)
    _, lam, model = rg.fit_select("pooled", [data[k] for k in train], [data[k] for k in val])
    return str(lam), dict(mu=model.mu, sd=model.sd, coef=model.coef)


def predict(method, params, history_days, history, query_days):
    if method == "LME":
        return lp.predict(params["beta"], params["lam"], history_days/lp.SCALE, history, query_days/lp.SCALE)
    model = rg.Ridge("pooled")
    model.mu, model.sd, model.coef = (params[k] for k in ("mu", "sd", "coef"))
    return model.predict(rg.design(history_days, history, query_days))


def check_matrix(folder, method, lv, r, f, people, times, names, y):
    path = folder / f"{method.replace(' ', '_')}_{lv}_{r}_{f}.npz"
    with np.load(path, allow_pickle=False) as old:
        for k, v in dict(people=people, features=names, day=np.concatenate(times),
                         offsets=np.cumsum([0]+list(map(len, times))), level=lv, r=r, f=f, method=method).items():
            require(np.array_equal(old[k], v), f"Archived linear matrix axis differs: {k}")
        require(old["pred"].shape == y.shape and np.max(np.abs(old["pred"].astype(float)-y)) <= 1e-9,
                "Archived linear predictions differ")


def check_scratch(method, errors, scratch, prior):
    name = "versus_lme" if method == "LME" else "versus_pooled_ridge"
    rows = [z for z in prior[name] if z["cohort"] == "HMP2" and z["comparison"] == "Scratch - "+method]
    lookup = {(z["model"], z["level"]): z for z in rows}
    require(len(rows) == len(lookup) == 10, "Expected ten HMP2 Scratch contrasts")
    for (m, lv), ref in lookup.items():
        neural = {}
        for r, f, s in product(range(3), range(5), range(3)):
            for k, v in scratch[m, r, f, s][str(lv)].items():
                dest = neural.setdefault(k, {})
                require((r,s) not in dest, "Duplicate Scratch record")
                dest[r,s] = v
        ids, d, nm, rm = pa.pair(neural, errors[lv])
        require(len(ids) == ref["patients"] == 107, "Scratch patient count differs")
        got = pa.row_summary(d, nm, rm, pa.draws(len(ids)))
        for k, v in got.items():
            close(v, ref[k])


def replay(cohort, space, scratch, path, matrices):
    """Reproduce the aggregate gates even when the optional stronger matrix check is possible."""
    prior = read(checked(PRIOR, PRIOR_SHA))
    lme, ridge = lp.patient_rows(cohort, space), p6.ridge_rows(cohort, space)
    require(len(lme) == 107 and set(lme) == set(ridge)
            and all(np.array_equal(lme[k][3], ridge[k][1]) for k in lme), "Reference rows differ")
    close(np.mean([lp.patient_mse(v[1].mean(0), v[3]) for v in lme.values()]), 5.818840368232016)
    outputs, parameters = {}, {}
    for method in METHODS:
        is_lme = method == "LME"
        ref = prior["lme"]["HMP2"]["lme"] if is_lme else prior["pooled_ridge"]["HMP2"]
        errors = {}
        for lv in LEVELS:
            record, count = {}, Counter()
            for r, f in product(range(3), range(5)):
                val, train, test = cohort.roster(r, f)
                penalty, params = fit_one(method, lme if is_lme else ridge, train[:lv], val)
                require(all(np.isfinite(v).all() for v in params.values()), "Nonfinite reference parameters")
                count[penalty] += 1
                for name, v in params.items():
                    parameters[f"{method}|{lv}|{r}|{f}|{name}"] = v
                preds, times = [], []
                for k in test:
                    days = next(iter(cohort.down[k].segments.values()))[0]
                    _, h, _, y, q = lme[k]
                    pred = predict(method, params, days[cohort.history_index(days)], h, q)
                    require(pred.shape == y.shape and np.isfinite(pred).all()
                            and r not in record.setdefault(k, {}), "Invalid reference replay")
                    record[k][r] = lp.patient_mse(pred, y)
                    preds.append(pred)
                    times.append(q)
                if matrices[method] is not None:
                    check_matrix(matrices[method], method, lv, r, f, test, times, space.names, np.concatenate(preds))
            require(set(record) == set(lme) and all(set(z) == {0,1,2} for z in record.values()), "Missing linear rows")
            target = ref[str(lv)]
            by_rep = [np.mean([record[k][r] for k in sorted(record)]) for r in range(3)]
            close(by_rep, target["per_repeat"])
            close(np.mean(by_rep), target["patient_macro_mse"])
            require(dict(count) == target["variance_ratios_lam0_lam1" if is_lme else "penalties"],
                    "HMP2 selected penalty counts differ")
            errors[lv] = record
        check_scratch(method, errors, scratch, prior)
        outputs[method] = {"matrix_verified": matrices[method] is not None, "paired_rows": 10, "fits": 75}
    with path.open("xb") as f:
        np.savez(f, **parameters)
    return dict(methods=outputs, parameters_sha256=sha(path))


def external(panel, space, path, digest):
    histories = list(panel.histories(space))
    def mse(preds):
        require(all(p.shape == y.shape and np.isfinite(p).all()
                    for p, y in zip(preds, panel.truth, strict=True)), "Bad reference output")
        return np.array([lp.patient_mse(p, y) for p, y in zip(preds, panel.truth)])
    out = {}
    for label, fn in (("History Mean", lambda x: x.mean(0)), ("Last Observation", lambda x: x[-1])):
        out[label] = {None: mse([np.broadcast_to(fn(x), (len(q), x.shape[1])) for _,x,q in histories])}
    with np.load(checked(path, digest), allow_pickle=False) as data:
        for method in METHODS:
            fields = ("lam","beta") if method == "LME" else ("mu","sd","coef")
            out[method] = {}
            for lv in LEVELS:
                errors = []
                for r,f in product(range(3), range(5)):
                    params = {k: data[f"{method}|{lv}|{r}|{f}|{k}"] for k in fields}
                    errors.append(mse([predict(method, params, *v) for v in histories]))
                out[method][lv] = np.array(errors).reshape(3,5,len(histories))
    return out
