"""Validate enumerated splits, count ranking reversals from the saved fits, and refit a sample."""
import json
from itertools import product
from statistics import fmean

from core import LIMIT, OUT, ROOT, STRIKES, bs_call_vec, np, states
from scipy.optimize import minimize_scalar
import pandas as pd


def check():
    raw = pd.read_csv(OUT/"rss_split_fits.csv")
    summary = pd.read_csv(OUT/"rss_split_summary.csv")
    expected = {"-".join(str(i) for i,chosen in enumerate(mask) if chosen)
                for mask in product([False, True], repeat=7) if sum(mask)==4}
    assert len(expected) == 35
    for (n, rep, method), group in raw.groupby(["steps","replicate","method"]):
        assert set(group.train) == expected and len(group)==35
        for row in group.itertuples():
            train = set(map(int,row.train.split("-")))
            test = set(map(int,row.test.split("-")))
            assert train.isdisjoint(test) and train|test==set(range(7))
            assert row.both_wings == all(min(indices)<3<max(indices) for indices in [train,test])
    for row in summary.itertuples():
        sample = raw[raw.steps == row.steps]
        if row.population == "both_wings":
            sample = sample[sample.both_wings]
        count = reverse = closer = 0
        for _, split in sample.groupby("train"):
            j = split[split.method == "ce_adapted"]
            e = split[split.method == "ce_i_only"]
            own = fmean(j.own_mae) - fmean(e.own_mae)
            fourier = fmean(j.fourier_mae) - fmean(e.fourier_mae)
            count += int(own < 0 < fourier)
            reverse += int(fourier < 0 < own)
            closer += int(fmean(abs(j.rho+.7)) > fmean(abs(e.rho+.7)))
        assert (count, reverse, closer)==(row.reversal, row.reverse_reversal, row.energy_closer)
    manuscript=(ROOT/"round_04_rho_calibration/paper_draft/manuscript/sections/05b_calibration.tex").read_text(encoding="utf-8")
    for n,part in raw.groupby("steps"):
        paired=part.pivot(index=["train","replicate"],columns="method",values=["own_mae","fourier_mae"])
        differences=paired.xs("ce_adapted",axis=1,level=1)-paired.xs("ce_i_only",axis=1,level=1)
        reversal_count=((differences.own_mae<0)&(differences.fourier_mae>0)).sum()
        assert f"{reversal_count} of {len(paired)}" in manuscript
    # Refit the archived alternating split at n=16 and rep=0 using a different
    # Black evaluator, a 101-point global scan and a tighter local minimisation.
    rows = raw[(raw.steps==16)&(raw.replicate==0)&(raw.train=="0-2-4-6")]
    targets = np.array(json.loads((ROOT/"results/e1_exact_laws.json").read_text())
                       ["rough_stein_stein_H010_exact"]["prices"])[::2]
    assert len(rows)==2
    fit_banks=states("rss",.5,16,int(rows.iloc[0].fit_seed),2048)
    for row in rows.itertuples():
        i,a,j,b=fit_banks[row.method]
        def loss(rho):
            forward=np.exp(rho*j-.5*rho**2*a)
            variance=i-rho**2*b
            premiums=bs_call_vec(forward[:,None],STRIKES[::2][None,:],variance[:,None])
            controlled=(premiums-.5*(forward[:,None]-1)).mean(axis=0)
            return np.mean((controlled-targets)**2)
        scan=np.linspace(LIMIT,0,101)
        best=int(np.argmin([loss(x) for x in scan]))
        opt=minimize_scalar(loss,method="bounded",bounds=(scan[max(0,best-1)],scan[min(100,best+1)]),
                            options={"xatol":1e-10})
        assert opt.success and abs(opt.x-row.rho)<2e-5
    print("Verified all split assignments, directions and counts, plus two separate numerical refits.")


if __name__=="__main__":
    check()
