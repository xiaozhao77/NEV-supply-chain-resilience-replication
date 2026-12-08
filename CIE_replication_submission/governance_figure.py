from run import save
import matplotlib.pyplot as plt

def main():
    fig,ax=plt.subplots(figsize=(9,3))
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis('off')
    points=[.13,.38,.63,.88]
    labels=['1. Diagnose readiness\nEstimate costs and\ninitial participation',
            '2. Test allocation\nCheck each party’s\nnet payoff margin',
            '3. Test reachability\nCompare onboarding\nand policy scenarios',
            '4. Review outcomes\nMeasure participation\nand update inputs']
    for x,s in zip(points,labels):
        ax.text(x,.62,s,ha='center',va='center',fontsize=10,
                bbox=dict(boxstyle='round,pad=.55',fc='#f1f5f8',ec='#557395'))
    for x1,x2 in zip(points[:-1],points[1:]):
        ax.annotate('',xy=(x2-.102,.62),xytext=(x1+.102,.62),
                    arrowprops=dict(arrowstyle='->',color='#557395'))
    ax.plot([.88,.88,.13],[.41,.25,.25],color='#557395',lw=1)
    ax.annotate('',xy=(.13,.41),xytext=(.13,.25),arrowprops=dict(arrowstyle='->',color='#557395'))
    ax.text(.5,.15,'Feedback from observed implementation',ha='center',fontsize=9)
    save(fig,'governance_procedure')
if __name__=='__main__':
    main()
