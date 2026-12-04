"""Branch safety of the exact RSS characteristic function at every fitted parameter vector.

On the Lewis line z = u - i/2, w = iz = 1/2 + iu and q = w^2 (1 - rho^2) - w. The Gaussian integral needs
P(u) = I - 2 Re A(u) = I - rho nu' S + [1/2 - (1/4 - u^2)(1 - rho^2)] nu'^2 G to be positive definite. Then every
eigenvalue of the complex-symmetric matrix I - 2A(u) has a positive real part (v* P v > 0), so the sum of principal
logarithms used for det_2 is the continuous branch and cannot jump (cf. Abi Jaber and Guellil, complex
discontinuities of the square root of Fredholm determinants). Since G is positive semidefinite and the G-coefficient
increases with u, the minimum over u of lambda_min(P(u)) is attained at u = 0.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd

import rss_exact as RX


def min_eig(T, s0, nu, rho, H=0.10, M=128):
    S, G, *_ = RX.unit_operator(H, M)
    nup = nu * T ** (H + 0.5)
    P = np.eye(M) - rho * nup * S + (0.5 - 0.25 * (1 - rho * rho)) * nup * nup * G
    return float(np.linalg.eigvalsh(0.5 * (P + P.T)).min())


def main():
    out = HERE / "outputs" / "er1"
    exact = pd.concat([pd.read_csv(p) for p in sorted(out.glob("shard*/exact.csv"))], ignore_index=True)
    fits = pd.concat([pd.read_csv(p) for p in sorted(out.glob("shard*/fits.csv"))], ignore_index=True)
    vals = []
    for M in (64, 128):
        vals += [min_eig(r.T, r.sigma0, r.nu, r.rho, M=M) for r in exact.itertuples()]
        vals += [min_eig(r.T, r.sigma0, r.nu, r.rho, M=M) for r in fits.itertuples()]
    res = dict(parameter_vectors=len(vals) // 2, min_eigenvalue=min(vals), all_positive=bool(min(vals) > 0))
    pd.Series(res).to_json(out / "branch_check.json", indent=2)
    print(res)


if __name__ == "__main__":
    main()
