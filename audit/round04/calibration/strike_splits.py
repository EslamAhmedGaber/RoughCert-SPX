"""Exhaustive four-strike calibrations against known rough Stein–Stein prices."""
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

from core import LIMIT, OUT, ROOT, STRIKES, fit, interval, np, price, states
from synthetic import refcurve
import pandas as pd

TRUTH = -0.70
METHODS = ("ce_adapted", "ce_i_only")
METRICS = ("own_mae", "fourier_mae", "rho_abs_error")


def run_replicate(task):
    steps, replicate = task
    fit_seed = 24000000 + 100 * steps + replicate
    score_seed = fit_seed + 1000000
    fitting = states("rss", .5, steps, fit_seed, 2048)
    scoring = states("rss", .5, steps, score_seed, 2048)
    fourier = refcurve()
    reference = json.loads((ROOT / "results/e1_exact_laws.json").read_text())["rough_stein_stein_H010_exact"]
    assert reference["rho"] == TRUTH and reference["M_op"] == 192
    np.testing.assert_array_equal(reference["strikes"], STRIKES)
    target = np.array(reference["prices"])
    all_indices = np.arange(len(STRIKES))
    rows = []
    for selected in combinations(all_indices, 4):
        train = np.array(selected)
        test = np.setdiff1d(all_indices, train)
        both_wings = all(STRIKES[idx].min() < 1 < STRIKES[idx].max() for idx in (train, test))
        for method in METHODS:
            rho, loss, _ = fit(fitting[method], STRIKES[train], target[train], np.ones(len(train)))
            own = price(scoring[method], rho, STRIKES[test])
            independent = fourier(rho)[test]
            rows.append(dict(steps=steps, replicate=replicate, fit_seed=fit_seed, score_seed=score_seed,
                             train="-".join(map(str,train)), test="-".join(map(str,test)), both_wings=both_wings,
                             method=method, rho=rho, boundary=rho in (LIMIT, 0.0), train_loss=loss,
                             rho_abs_error=abs(rho-TRUTH), own_mae=np.abs(own-target[test]).mean(),
                             fourier_mae=np.abs(independent-target[test]).mean()))
    return rows


def main():
    jobs = [(steps, rep) for steps in (16,128) for rep in range(8)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        fits = pd.DataFrame([row for group in pool.map(run_replicate, jobs) for row in group])
    keys = ["steps", "replicate", "train", "test", "both_wings"]
    assert len(fits) == 2*8*35*2 and not fits.duplicated(keys+["method"]).any()
    assert set(fits.fit_seed).isdisjoint(fits.score_seed)
    assert np.isfinite(fits[list(METRICS)+["rho","train_loss"]]).all().all()
    joined = fits.pivot(index=keys, columns="method", values=list(METRICS))
    paired = (joined.xs(METHODS[0], axis=1, level="method") -
              joined.xs(METHODS[1], axis=1, level="method")).reset_index()
    splits = paired.groupby(["steps","train","test","both_wings"])[list(METRICS)].mean().reset_index()
    splits["reversal"] = (splits.own_mae < 0) & (splits.fourier_mae > 0)
    splits["reverse_reversal"] = (splits.own_mae > 0) & (splits.fourier_mae < 0)
    summary = []
    for steps in (16,128):
        for population in ("all", "both_wings"):
            part = splits[splits.steps == steps]
            diffs = paired[paired.steps == steps]
            if population == "both_wings":
                part = part[part.both_wings]
                diffs = diffs[diffs.both_wings]
            repmeans = diffs.groupby("replicate")[list(METRICS)].mean()
            record = dict(steps=steps, population=population, splits=len(part),
                          reversal=int(part.reversal.sum()), reverse_reversal=int(part.reverse_reversal.sum()),
                          energy_closer=int((part.rho_abs_error > 0).sum()),
                          own_ties=int((part.own_mae==0).sum()), fourier_ties=int((part.fourier_mae==0).sum()))
            for metric in METRICS:
                record[f"{metric}_difference"] = float(repmeans[metric].mean())
                record[f"{metric}_half95"] = interval(repmeans[metric])
            summary.append(record)
    fits.to_csv(OUT/"rss_split_fits.csv", index=False)
    splits.to_csv(OUT/"rss_split_pairs.csv", index=False)
    result = pd.DataFrame(summary)
    result.to_csv(OUT/"rss_split_summary.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
