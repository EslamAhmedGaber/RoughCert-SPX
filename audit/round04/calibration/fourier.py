"""Compute independent Stein–Stein repricing curves; check Fourier inversion and operator order."""
from core import OUT, ROOT, STRIKES, np
from src.exact_laws import build_volterra_legendre_operator, rough_stein_stein_cf
from numpy.polynomial.legendre import leggauss
import pandas as pd
import json

def curve(rho, op, e, order):
    nodes, weights = leggauss(order)
    quadrature = np.zeros(len(STRIKES))
    # All strikes share the same characteristic-function evaluations.
    for lo,hi in zip([0,1,4,12,35,85], [1,4,12,35,85,200]):
        u=(hi+lo)/2 + nodes*(hi-lo)/2
        phi=np.array([rough_stein_stein_cf(x-.5j,.1,.5,.2,.25,rho,op,e) for x in u])
        phase=np.exp(-1j*u[:,None]*np.log(STRIKES))
        quadrature += ((weights*(hi-lo)/2/(u*u+.25))[:,None]*(phase*phi[:,None]).real).sum(axis=0)
    return 1-np.sqrt(STRIKES)/np.pi*quadrature

def main():
    rows=[]
    for m,order,rhos in [(96,16,np.unique(np.r_[np.arange(-.975,.001,.025),-.7,0.])),
                         (128,20,[-.95,-.85,-.75,-.70,-.65,-.55,-.35,0.]),(192,22,[-.70])]:
        op,e=build_volterra_legendre_operator(.1,.5,m)
        for rho in rhos:
            vals=curve(rho,op,e,order)
            rows.extend(dict(M=m,order=order,rho=round(rho,5),K=k,price=v) for k,v in zip(STRIKES,vals))
    df=pd.DataFrame(rows).drop_duplicates(['M','rho','K'])
    df.to_csv(OUT/'fourier.csv',index=False)
    archived=json.loads((ROOT/'results/e1_exact_laws.json').read_text())['rough_stein_stein_H010_exact']
    err=np.max(np.abs(df.query("M==192 and rho==-.7").price.to_numpy()-archived['prices']))
    print("M192 against archive",err,flush=True)
    assert err < 2e-7
if __name__=='__main__':
    main()
