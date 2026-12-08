import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from run import A,D,OUT,corners,gains,pack,solve,save
from scipy.integrate import solve_ivp
from scipy.special import expit,logit

def variant(y,p,multipliers,retention):
    base=gains(y,pack(p)).copy()
    for i,(u,v) in enumerate([(1,2),(0,2),(0,1)]):
        x,z=y[u],y[v]
        share=p[['dl','dm','db'][i]]
        base[i]+=share*p['R2']*((multipliers[tuple(sorted((i,u)))]-1)*x*(1-z)
                                +(multipliers[tuple(sorted((i,v)))]-1)*(1-x)*z
                                -(retention*multipliers[(u,v)]-1)*x*z)
    return base

def classify(y,f):
    v=(y>=.5).astype(int)
    match=np.argmax((v.T[:,None,:]==corners[None,:,:]).all(axis=-1),axis=1)
    mask=(np.max(abs(y-v),axis=0)<1e-4)&(np.max(abs(y*(1-y)*f(y)),axis=0)<1e-5)&(np.max((1-2*v)*f(v),axis=0)<0)
    return np.where(mask,match+1,0)

def main():
    grid=np.array(list(itertools.product(np.arange(1,20)/20,repeat=3))).T
    pairs=[(0,1),(0,2),(1,2)]
    equal=dict.fromkeys(pairs,1.)
    variants=[('original',equal,1),('downstream lower',dict(zip(pairs,[1.,1.2,.8])),1),
              ('downstream higher',dict(zip(pairs,[1.,.8,1.2])),1),
              ('half passive spillover',equal,.5),('zero passive spillover',equal,0)]
    rows=[]
    detail=[]
    for stage,p in [('baseline',A),('joint-incentive',D)]:
        for label,weights,r in variants:
            f=lambda y:variant(y,p,weights,r)
            s=solve_ivp(lambda _,w:f(expit(w.reshape(grid.shape))).ravel(),(0,100),
                        logit(grid).ravel(),method='DOP853',rtol=1e-9,atol=1e-11)
            assert s.success
            codes=classify(expit(s.y[:,-1].reshape(grid.shape)),f)
            lams=(1-2*corners.T)*f(corners.T)
            counts=np.bincount(codes,minlength=9)
            rows.append([stage,label,*weights.values(),r,*counts,*lams[:,6],*lams[:,7]])
            detail.append(pd.DataFrame(dict(stage=stage,variant=label,alpha0=grid[0],beta0=grid[1],gamma0=grid[2],corner=codes)))
    pd.DataFrame(rows,columns=['stage','variant','R_LM_factor','R_LB_factor','R_MB_factor','passive_retention',*[f'E{i}' for i in range(9)],*[f'E7_lambda_{i}' for i in 'LMB'],*[f'E8_lambda_{i}' for i in 'LMB']]).to_csv(OUT/'structural_robustness.csv',index=False)
    pd.concat(detail).to_csv(OUT/'structural_grid.csv',index=False)
    rows=[]
    for label,weights,r in variants:
        for Vb,db in [(80,.02),(400,.02),(80,.08),(400,.08),(80,.12)]:
            p=dict(A,Vb=Vb,db=db,dl=.94-db)
            f=lambda y:variant(y,p,weights,r)
            q=solve_ivp(lambda _,z:f(expit(z)),(0,100),np.zeros(3),method='DOP853',rtol=1e-9,atol=1e-11)
            assert q.success
            rows.append([label,Vb,db,f(corners[6])[0],classify(expit(q.y[:,-1,None]),f)[0]])
    pd.DataFrame(rows,columns=['variant','Vb','db','E7_lead_eigenvalue','corner']).to_csv(OUT/'figure9_structure.csv',index=False)
    fig,axes=plt.subplots(2,3,figsize=(10,5),sharex=True,sharey=True,layout='constrained')
    rows=[]
    trajectory=[]
    t=np.linspace(0,5,501)
    for i,(label,p) in enumerate([('Threshold-crossing',dict(A,Ep=500)),('Joint-incentive',D)]):
        for j,(policy,q) in enumerate([('Continued',p),('Credit exit',dict(p,Ep=0)),('All policy off',dict(p,Ep=0,Sl=0,Sm=0,Sb=0,DSb=0))]):
            f=lambda y:gains(y,pack(q))
            margin=f(np.ones(3))
            y=solve(q,[.99]*3,5,t)[:,0,:]
            e=classify(y[:,-1,None],f)[0]
            rows.append([label,policy,*margin,e])
            trajectory.append(pd.DataFrame(dict(stage=label,policy=policy,time=t,alpha=y[0],beta=y[1],gamma=y[2])))
            ax=axes[i,j]
            ax.plot(t,y.T,label=['Lead','Supplier','Provider'])
            ax.set(title=f'{label}\n{policy}',xlabel='Model time',ylim=(-.02,1.02))
    axes[0,0].legend(loc='center right')
    pd.DataFrame(rows,columns=['stage','policy','gL','gM','gB','corner']).to_csv(OUT/'paired_exit.csv',index=False)
    pd.concat(trajectory).to_csv(OUT/'paired_exit_trajectories.csv',index=False)
    save(fig,'paired_exit')
    data=pd.read_csv(OUT/'basin_counts.csv')
    counts=data.pivot(index='stage',columns='corner_T100',values='count').fillna(0)
    counts.index=['Baseline','Reputation','Policy','Joint incentives']
    counts.columns=[f'E{int(c)}' for c in counts.columns]
    ax=(counts/6859*100).plot.bar(stacked=True,rot=0,figsize=(7,3.3),color=['#557395','#df9a52','#aa718e','#6c9b85','#2d7357'])
    ax.set(xlabel='',ylabel='Share of initial states (%)',ylim=(0,100))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.19),ncol=5,frameon=False)
    save(ax.figure,'basin_shares')

if __name__=='__main__':
    main()
