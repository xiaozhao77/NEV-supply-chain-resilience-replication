from pathlib import Path
import itertools as it
import json
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.special import expit, logit
from scipy.stats import qmc, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
OUT.mkdir(exist_ok=True)
P=json.loads((ROOT/'parameters.json').read_text())
A,B,C,D=P['stages']
corners=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1],[1,1,1]])
keys=list(A)
def pack(p):
    return [np.asarray(p[k]) for k in keys]
def gains(y,p):
    a,b,c=y
    DCl,Cm,Cb,DCb,Cs,R1,R2,dl,dm,db,Sl,Sm,Sb,DSb,Ep,Pl,fm,fb,Vb=p
    def joint(u,v,d):
        return d*(u*v*(R1+Vb)+(u+v-3*u*v)*R2)+(u+v-u*v)*Cs
    return np.array([-DCl+c*Sl+Pl+Ep+joint(b,c,dl),
                     -Cm+c*Sm+a*fm+joint(a,c,dm),
                     -Cb+a*DCb+(a+b-a*b)*Sb+a*b*DSb+a*fb+joint(a,b,db)])
def payoff(v,p):
    a,b,c=v
    DCl,Cm,Cb,DCb,Cs,R1,R2,dl,dm,db,Sl,Sm,Sb,DSb,Ep,Pl,fm,fb,Vb=p
    total=a+b+c
    shared={0:0,1:0,2:R2,3:R1+Vb}[total]
    return np.array([dl*shared-450+a*(-DCl+c*Sl+Pl+Ep)-(1-a)*bool(b+c)*Cs,
                     dm*shared-b*Cm+b*c*Sm-(1-b)*(a*fm+bool(a+c)*Cs),
                     db*shared+c*(-Cb+a*DCb+bool(a+b)*Sb+a*b*DSb)-(1-c)*(a*fb+bool(a+b)*Cs)])
def solve(p,y,T,t=None,tol=1e-8):
    z=logit(np.asarray(y)).reshape(3,-1)
    pp=pack(p)
    sol=solve_ivp(lambda _,w:gains(expit(w.reshape(z.shape)),pp).ravel(),
                  (0,T),z.ravel(),t_eval=t,method='DOP853',rtol=tol,atol=tol/100)
    if not sol.success:
        raise RuntimeError(sol.message)
    return expit(sol.y.reshape(*z.shape,-1))
def classify(y,p):
    cube=np.array(y>=.5,int)
    lams=(1-2*cube)*gains(cube,pack(p))
    ok=(np.max(np.abs(y-cube),axis=0)<1e-4)&(np.max(np.abs(y*(1-y)*gains(y,pack(p))),axis=0)<1e-5)&(np.max(lams,axis=0)<0)
    idx=np.argmax(np.all(cube.T[:,None,:]==corners[None,:,:],axis=2),axis=1)
    return np.where(ok,idx+1,0)
def save(fig,name):
    for ext in ('pdf','png','svg'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=260,bbox_inches='tight')
    plt.close(fig)

def audit():
    rows=[]
    for i,p in enumerate([A,B,C,D]):
        pp=pack(p)
        for j,v in enumerate(corners):
            flips=np.eye(3,dtype=int)
            diff=[(payoff(v|flip,pp)-payoff(v&~flip,pp))[k] for k,flip in enumerate(flips)]
            np.testing.assert_allclose(diff,gains(v,pp),atol=1e-10)
            rows.append([i+1,j+1,*((1-2*v)*gains(v,pp))])
    pd.DataFrame(rows,columns=['stage','corner','lambda_L','lambda_M','lambda_B']).to_csv(OUT/'eigenvalues.csv',index=False)

def extensions():
    grid=np.array(list(it.product(np.arange(1,20)/20,repeat=3))).T
    frames=[]
    fig,axes=plt.subplots(2,2,figsize=(9,7),subplot_kw={'projection':'3d'})
    for i,(p,ax) in enumerate(zip([A,B,C,D],axes.flat)):
        y=solve(p,grid,5)[:,:,-1]
        c=classify(y,p)
        mid=classify(solve(p,grid,10)[:,:,-1],p)
        check=classify(solve(p,grid,100,tol=1e-9)[:,:,-1],p)
        frames.append(pd.DataFrame(np.column_stack([np.repeat(i+1,grid.shape[1]),grid.T,y.T,c,mid,check]),columns=['stage','alpha0','beta0','gamma0','alpha','beta','gamma','corner_T5','corner_T10','corner_T100']))
        ax.scatter(*grid,c=check,vmin=0,vmax=8,cmap='tab10',s=1)
        ax.set(xlabel='alpha',ylabel='beta',zlabel='gamma',title=f'Stage {i+1}')
    basins=pd.concat(frames)
    basins.to_csv(OUT/'basins.csv',index=False)
    basins.groupby(['stage','corner_T100']).size().to_csv(OUT/'basin_counts.csv',header=['count'])
    save(fig,'basins')
    scenarios=[A,B,C,D,dict(D,Ep=0,Sl=0,Sm=0,Sb=0,DSb=0)]
    fig,ax=plt.subplots(figsize=(7,5))
    ax.plot([0,1,.5,0],[0,0,np.sqrt(3)/2,0],color='black')
    rows=[]
    for i,p in enumerate(scenarios):
        K=p['R1']-p['R2']+p['Vb']
        h=np.maximum(0,-gains(np.ones(3),pack(dict(p,dl=0,dm=0,db=0)))/K)
        rows.append([i+1,*h, max(0,1-h.sum())**2])
        if h.sum()<1:
            poly=h+(1-h.sum())*np.eye(3)[[0,1,2,0]]
            ax.plot(poly[:,1]+poly[:,2]/2,poly[:,2]*np.sqrt(3)/2,label=f'Scenario {i+1}')
    ax.set(title='Full-cooperation allocation regions',aspect='equal')
    ax.set_axis_off()
    ax.legend()
    save(fig,'allocation')
    pd.DataFrame(rows,columns=['stage','h_L','h_M','h_B','simplex_area_fraction']).to_csv(OUT/'allocation.csv',index=False)
    # Uniform independent design factors. Normalize exponential variates to draw uniform shares on the simplex.
    n=2048
    u=qmc.LatinHypercube(d=12,seed=20261207).random(n)
    names=['cost_scale','Ep','Sl','Sm','Sb','DSb','R2','surplus_gap','Vb','share_L_latent','share_M_latent','share_B_latent']
    X=pd.DataFrame(u,columns=names)
    lo=[.5,0,0,0,0,0,300,150,0,0,0,0]
    hi=[1.5,600,900,60,20,8,650,400,400,1,1,1]
    X.loc[:,:]=qmc.scale(u,lo,hi)
    p=dict(A,**{k:X[k].to_numpy() for k in ['Ep','Sl','Sm','Sb','DSb','R2','Vb']})
    p['R1']=p['R2']+X.surplus_gap.to_numpy()
    for k in ['DCl','Cm','Cb','DCb']:
        p[k]=A[k]*X.cost_scale.to_numpy()
    shares=-np.log1p(-u[:,9:])
    shares/=shares.sum(axis=1,keepdims=True)
    for j,k in enumerate(['dl','dm','db']):
        p[k]=X[k]=shares[:,j]
    y=solve(p,np.full((3,n),.5),10)[:,:,-1]
    X['E8_margin']=gains(np.ones((3,n)),pack(p)).min(axis=0)
    X['corner']=classify(y,p)
    X.to_csv(OUT/'global_samples.csv',index=False)
    factors=names[:9]+['dl','dm','db']
    effects=pd.DataFrame({k:[spearmanr(X[k],X.E8_margin).statistic,spearmanr(X[k],X.corner==8).statistic] for k in factors},index=['E8 minimum margin','E8 classified']).T
    effects.to_csv(OUT/'global_rank_correlations.csv')
    ax=effects.plot.barh(figsize=(8,6))
    ax.set_xlabel('Spearman rank correlation')
    save(ax.figure,'global_sensitivity')
    frames=[]
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharey=True)
    for ax,(label,p) in zip(axes.flat, [('Baseline, Ep=0',dict(A,Ep=0)),('Stage D, continued',D),('Stage D, Ep=0',dict(D,Ep=0)),('Stage D, all policy off',scenarios[-1])]):
        t=np.linspace(0,5,1501)
        y=solve(p,[.99]*3,5,t)[:,0,:]
        c=classify(y[:,-1,None],p)[0]
        frames.append(pd.DataFrame(dict(scenario=label,t=t,alpha=y[0],beta=y[1],gamma=y[2],terminal_corner=c)))
        ax.plot(t,y.T,label=['Lead','Supplier','Provider'])
        ax.set(title=label,xlabel='Model time')
    axes[0,0].legend()
    save(fig,'policy_exit')
    pd.concat(frames).to_csv(OUT/'policy_exit.csv',index=False)

if __name__=='__main__':
    audit()
    extensions()
