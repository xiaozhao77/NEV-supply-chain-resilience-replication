import numpy as np
import pandas as pd
from pathlib import Path
import sys
from run import solve, classify, gains, pack, save, ROOT, OUT, A,B,C,D
sys.path.insert(0,str(ROOT/'legacy'))
import simulation_NEV_fixed as fixed
import simulation_NEV_dual_parameter as dual
import robustness_check as rob
import ranking_robustness as ranking

def main():
    rows=[]
    trajectories=[]
    def integrator(p,y0,T,n=1200):
        t=np.linspace(0,T,n)
        y=solve(p,y0,T,t)[:,0,:]
        key=(number,tuple(p.values()),tuple(y0))
        if key not in seen:
            seen.add(key)
            extended=solve(p,y0,100)[:,0,-1]
            k=np.argmax(y[2])
            rows.append(dict(figure=number,case=len(seen),**p,initial=str(y0),horizon=T,
                             alpha=y[0,-1],beta=y[1,-1],gamma=y[2,-1],
                             gamma_peak=y[2,k],peak_time=t[k],beta_at_peak=y[1,k],
                             corner_T100=classify(extended[:,None],p)[0]))
            trajectories.append(pd.DataFrame(dict(figure=number,case=len(seen),time=t,alpha=y[0],beta=y[1],gamma=y[2])))
        return t,y
    modules=[fixed,dual,rob,ranking]
    for m in modules[:3]:
        m.solve_sys=integrator
        m.save_fig=lambda fig,stem,outdir:None
    fixed.p0=fixed.pA=A
    fixed.pB,fixed.pC,fixed.pD=B,C,D
    dual.pA=A
    plots=[getattr(fixed,f'plot_fig{i}') for i in range(4,10)]+[dual.plot_fig10,dual.plot_fig11,rob.plot_robustness]
    for number,plot in enumerate(plots,2):
        seen=set()
        fig=plot(str(OUT))
        if number==10:
            for ax in fig.axes:
                legend=ax.get_legend()
                if legend:
                    for label in legend.get_texts():
                        factor=float(label.get_text().split('%')[0])/10
                        label.set_text(f'{factor:g} × baseline cost')
        save(fig,f'figure_{number:02}')
    ranking.rhs=lambda y,p:y*(1-y)*gains(y,pack(p))
    ranking.plot_ranking(str(OUT))
    for ext in ('pdf','svg','png'):
        (OUT/f'fig_ranking_robustness.{ext}').replace(OUT/f'figure_11.{ext}')
    for ext in ('eps','tiff'):
        (OUT/f'fig_ranking_robustness.{ext}').unlink(missing_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'figure_cases.csv',index=False)
    pd.concat(trajectories).to_csv(OUT/'figure_trajectories.csv',index=False)
    ranking_rows=[]
    for ratio in ranking.RATIOS:
        rates=[]
        for label,p in ranking.SCENARIOS:
            values=ranking.rhs(ranking.Y0,ranking.cost_scaled(p,ratio))
            rates.append(values)
            ranking_rows.append([ratio/10,label,*values])
        assert np.all(np.diff(rates,axis=0)>0)
    pd.DataFrame(ranking_rows,columns=['cost_factor','scenario','alpha_dot','beta_dot','gamma_dot']).to_csv(OUT/'figure_11_growth.csv',index=False)
if __name__=='__main__':
    main()
