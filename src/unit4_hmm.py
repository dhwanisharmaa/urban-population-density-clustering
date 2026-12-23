"""Unit 4: observed 2001->2011 density-state transitions (NOT a fitted HMM)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'/'processed'/'delhi_mumbai_2001_2011.csv'
OUT = ROOT/'outputs'/'hmm'
STATES = ['Low','Medium','High']


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    df = pd.read_csv(DATA)
    needed={'City','Region','Year','Density','Density_Class','Population','Area_km2'}
    if needed-set(df.columns):
        raise ValueError(f'Missing columns: {needed-set(df.columns)}')
    if len(df)!=22 or set(df.City)!={'Delhi','Mumbai'} or set(df.Year)!={2001,2011}:
        raise ValueError('Expected 22 rows: 11 matched regions in 2001 and 2011')
    if df.duplicated(['City','Region','Year']).any() or df[list(needed)].isna().any().any():
        raise ValueError('Duplicate keys or missing values')
    if not np.allclose(df.Population/df.Area_km2,df.Density,atol=.011):
        raise ValueError('Density arithmetic does not match')
    expected=np.select([df.Density<10000,df.Density<20000],['Low','Medium'],default='High')
    if not np.array_equal(expected,df.Density_Class):
        raise ValueError('Density class thresholds do not match')
    wide=df.pivot(index=['City','Region'],columns='Year',values=['Density_Class','Density','Population'])
    if len(wide)!=11 or wide.isna().any().any():
        raise ValueError('Regions must match across both years')
    pairs=pd.DataFrame({
        'City':[x[0] for x in wide.index],
        'Region':[x[1] for x in wide.index],
        'Class_2001':wide[('Density_Class',2001)].to_numpy(),
        'Class_2011':wide[('Density_Class',2011)].to_numpy(),
        'Density_2001':wide[('Density',2001)].to_numpy(dtype=float),
        'Density_2011':wide[('Density',2011)].to_numpy(dtype=float),
        'Population_2001':wide[('Population',2001)].to_numpy(dtype=float),
        'Population_2011':wide[('Population',2011)].to_numpy(dtype=float),
    })
    pairs['Density_Change']=pairs.Density_2011-pairs.Density_2001
    pairs['Density_Growth_Pct']=100*pairs.Density_Change/pairs.Density_2001
    pairs['Changed_Class']=pairs.Class_2001!=pairs.Class_2011
    pairs.to_csv(OUT/'region_transitions_2001_2011.csv',index=False)

    summary={}
    for city,sub in [('Overall',pairs),('Delhi',pairs[pairs.City=='Delhi']),('Mumbai',pairs[pairs.City=='Mumbai'])]:
        counts=pd.crosstab(pd.Categorical(sub.Class_2001,categories=STATES),pd.Categorical(sub.Class_2011,categories=STATES),dropna=False)
        counts.index.name='2001\\2011'
        counts.to_csv(OUT/f'{city.lower()}_transition_counts.csv')
        denom=counts.sum(axis=1).replace(0,np.nan)
        probs=counts.div(denom,axis=0)
        probs.to_csv(OUT/f'{city.lower()}_transition_probabilities.csv')
        assert counts.to_numpy().sum()==len(sub)
        assert np.allclose(probs.sum(axis=1)[denom.notna()],1)
        fig,ax=plt.subplots(figsize=(6,5))
        im=ax.imshow(counts.to_numpy(),cmap='Blues')
        ax.set(xticks=range(3),yticks=range(3),xticklabels=STATES,yticklabels=STATES,xlabel='2011 density class',ylabel='2001 density class',title=f'{city}: Observed 2001–2011 Transitions')
        for i in range(3):
            for j in range(3): ax.text(j,i,str(int(counts.iloc[i,j])),ha='center',va='center')
        fig.colorbar(im,ax=ax,label='Regions')
        fig.tight_layout(); fig.savefig(OUT/f'{city.lower()}_transition_heatmap.png',dpi=180);plt.close(fig)
        summary[city]={'regions':len(sub),'changed_class':int(sub.Changed_Class.sum()),'transition_counts':counts.to_numpy().tolist(), 'unobserved_start_states':[STATES[i] for i in range(3) if denom.isna().iloc[i]]}

    fig,ax=plt.subplots(figsize=(10,6))
    for _,r in pairs.iterrows():
        ax.plot([2001,2011],[r.Density_2001,r.Density_2011],marker='o',label=f'{r.City}: {r.Region}')
    ax.set(xticks=[2001,2011],xlabel='Year',ylabel='People/km²',title='District Density Changes (2001–2011)')
    ax.legend(fontsize=7,bbox_to_anchor=(1.02,1),loc='upper left')
    fig.tight_layout();fig.savefig(OUT/'density_trajectories.png',dpi=180,bbox_inches='tight');plt.close(fig)

    report={
        'years':[2001,2011], 'regions':len(pairs), 'observed_transitions':len(pairs),
        'status':'Empirical 10-year transition counts only; NOT a trained HMM or annual transition model',
        'verification':'PASS: unique paired regions, 22 rows, density formula, class labels, probability row sums for observed starting states',
        'groups':summary,
        'equations':{
            'density':'D=P/A',
            'transition_count':'N_ij = number of regions with class i in 2001 and class j in 2011',
            'observed_transition_probability':'P_ij = N_ij / sum_j N_ij (undefined when the starting-state count is zero)',
            'HMM_forward_theory_only':'alpha_t(j)=b_j(o_t)*sum_i alpha_(t-1)(i)*A_ij',
            'HMM_backward_theory_only':'beta_t(i)=sum_j A_ij*b_j(o_(t+1))*beta_(t+1)(j)',
            'HMM_viterbi_theory_only':'delta_t(j)=b_j(o_t)*max_i delta_(t-1)(i)*A_ij',
        },
        'limitations':['2001 and 2011 only; one observed decade transition per region',
                       'Cannot identify annual transition probabilities or estimate a reliable HMM, emissions, forward-backward or Viterbi paths',
                       '2001 and 2011 district areas/boundaries need independent historical validation',
                       'Delhi has 9 regions and Mumbai 2; city estimates are very unstable']
    }
    (OUT/'verified_transition_summary.json').write_text(json.dumps(report,indent=2))
    (OUT/'PROFESSOR_REPORT.md').write_text(
        '# Unit 4: Delhi vs Mumbai — observed density-class transitions\n\n'
        '## Formula\n\nP(i→j) = N(i→j) / total regions starting in i.\n\n'
        'This estimates **2001 to 2011 decade transitions**, not yearly Markov dynamics.\n\n'
        f'## Counts\n\n{json.dumps(summary,indent=2)}\n\n'
        '## Not estimated\n\nHMM emission probabilities, Forward–Backward, Viterbi, and Kalman filter. '
        'Only two observations per region; no validated state-space measurement model.\n'
    )
    print('UNIT 4 COMPLETE — 2001 -> 2011 empirical transition analysis')
    print(json.dumps(summary,indent=2))
    print('Verified outputs:',OUT)

def print_console_report():
    print("\n" + "="*64)
    print("UNIT 4 — OBSERVED 2001 TO 2011 TRANSITION OUTPUT")
    print("="*64)
    regions = pd.read_csv(OUT/'region_transitions_2001_2011.csv')
    print("\nMATCHED REGION TRANSITIONS")
    cols=['City','Region','Class_2001','Class_2011','Density_2001','Density_2011','Density_Growth_Pct']
    print(regions[cols].round(2).to_string(index=False))
    for group in ['overall','delhi','mumbai']:
        subset = regions if group=='overall' else regions[regions.City.str.lower()==group]
        print(f"\n{'='*64}\n{group.upper()} — {len(subset)} REGIONS\n{'='*64}")
        print(f"Changed density class: {int(subset.Changed_Class.sum())}/{len(subset)}")
        print("\nOBSERVED TRANSITION COUNTS (ROWS=2001, COLUMNS=2011)")
        print(pd.read_csv(OUT/f'{group}_transition_counts.csv',index_col=0).to_string())
        print("\nOBSERVED TRANSITION PROBABILITIES")
        print(pd.read_csv(OUT/f'{group}_transition_probabilities.csv',index_col=0).round(4).to_string())
    print("\nVERIFICATION: paired regions, density formula, class thresholds, observed probability row sums checked.")
    print("HMM / FORWARD-BACKWARD / VITERBI: NOT ESTIMATED — only two years per region.")
    print("Rows with no observed starting state have undefined probabilities (NaN).")
    print(f"\nFiles: {OUT}")
    print("\nUNIT 4 TRANSITION ANALYSIS COMPLETE")

if __name__=='__main__':
    run()
    print_console_report()
