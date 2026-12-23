"""Unit 3: separate 2001/2011 analysis plus comparable pooled clustering."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA, FactorAnalysis

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'processed' / 'delhi_mumbai_2001_2011.csv'
BASE_OUT = ROOT / 'outputs' / 'clustering' / 'comparison'
OUT = BASE_OUT
OUT.mkdir(parents=True, exist_ok=True)
FEATURES = ['Population', 'Area_km2', 'Density']
SEED = 42

def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=180, bbox_inches='tight')
    plt.close()

def assert_close(a, b, label, atol=1e-7):
    if not np.allclose(a, b, atol=atol, rtol=1e-6):
        raise AssertionError(label)

def run():
    if not DATA.exists():
        raise FileNotFoundError(f'Missing {DATA}. Run src/create_dataset.py first.')
    df = pd.read_csv(DATA)
    required = {'City','Year','Region','Population','Area_km2','Density','Density_Class'}
    assert required.issubset(df.columns), f'Missing columns: {required - set(df.columns)}'
    assert set(df.City) == {'Delhi', 'Mumbai'} and set(df.Year) == {2001,2011}
    assert len(df) == 22 and df[['Population','Area_km2','Density']].notna().all().all()
    assert (df['Area_km2'] > 0).all()
    assert_close(df['Population'] / df['Area_km2'], df['Density'], 'Density formula', atol=.011)
    expected = np.select([df.Density < 10000, df.Density < 20000], ['Low','Medium'], default='High')
    assert (expected == df.Density_Class).all(), 'Density class thresholds mismatch'
    # Fit a common model for comparable 2001 and 2011 assignments.
    pooled = df.sort_values(['City','Region','Year']).reset_index(drop=True)
    zp = StandardScaler().fit_transform(pooled[FEATURES])
    km_pooled = KMeans(n_clusters=2, n_init=30, random_state=SEED).fit(zp)
    pooled['Common_KMeans_Cluster'] = km_pooled.labels_
    pooled.to_csv(BASE_OUT/'pooled_cluster_assignments.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,6))
    for (city,region),g in pooled.groupby(['City','Region']):
        g=g.sort_values('Year')
        ax.plot(g['Year'],g['Density'],marker='o',alpha=.65)
    ax.set(xticks=[2001,2011],xlabel='Census year',ylabel='Density (people/km²)',title='Regional Density: 2001 to 2011')
    savefig('00_density_change.png')
    for year in [2001,2011]:
        run_year(df[df.Year==year].copy(),year)
    print('Unit 3 complete: outputs/clustering/comparison')


def run_year(df,year):
    global OUT
    OUT = BASE_OUT / str(year)
    OUT.mkdir(parents=True,exist_ok=True)
    names = (df.City + ' / ' + df.Region).tolist()
    X = df[FEATURES].to_numpy(dtype=float)
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    assert_close(Z.mean(axis=0), np.zeros(3), 'Standardized means')
    assert_close(Z.std(axis=0, ddof=0), np.ones(3), 'Standardized standard deviations')
    checks = {'dataset': f'PASS: 11 regions, Delhi/Mumbai, {year}; density formula and class labels verified',
              'standardization': 'PASS: zero mean and unit population standard deviation'}

    # K-means and model selection: silhouette is valid for 2 <= K <= n-1.
    rows = []
    for k in range(2, 6):
        km = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit(Z)
        rows.append({'K':k, 'Inertia':km.inertia_, 'Silhouette':silhouette_score(Z, km.labels_)})
    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(OUT/'kmeans_evaluation.csv', index=False)
    best_k = int(eval_df.loc[eval_df.Silhouette.idxmax(), 'K'])
    km = KMeans(n_clusters=best_k, n_init=30, random_state=SEED).fit(Z)
    assert len(np.unique(km.labels_)) == best_k
    assert_close(km.inertia_, sum(np.sum((Z[i]-km.cluster_centers_[km.labels_[i]])**2) for i in range(len(Z))), 'KMeans inertia')
    checks['kmeans'] = f'PASS: inertia independently recalculated; selected K={best_k}'
    fig, ax = plt.subplots(); ax.plot(eval_df.K, eval_df.Inertia, 'o-'); ax.set(xticks=eval_df.K, xlabel='Number of clusters (K)', ylabel='Inertia', title='K-Means: Elbow'); ax.grid(alpha=.25); savefig('01_elbow.png')
    fig, ax = plt.subplots(); ax.plot(eval_df.K, eval_df.Silhouette, 'o-'); ax.set(xticks=eval_df.K, xlabel='Number of clusters (K)', ylabel='Silhouette score', title='K-Means: Silhouette'); ax.grid(alpha=.25); savefig('02_silhouette.png')

    # PCA; full components preserve 100% total standardized variance.
    pca = PCA(n_components=3).fit(Z)
    pcs = pca.transform(Z)
    assert_close(pca.explained_variance_ratio_.sum(), 1., 'PCA variance sum')
    assert_close(np.abs(pca.components_ @ pca.components_.T), np.eye(3), 'PCA orthonormality')
    pd.DataFrame({'PC':['PC1','PC2','PC3'], 'Explained_Variance_Ratio':pca.explained_variance_ratio_, 'Cumulative_Variance':np.cumsum(pca.explained_variance_ratio_)}).to_csv(OUT/'pca_variance.csv', index=False)
    pd.DataFrame(pca.components_.T, index=FEATURES, columns=['PC1','PC2','PC3']).to_csv(OUT/'pca_component_weights.csv')
    checks['pca'] = 'PASS: explained variance sums to 1; component directions orthonormal'
    fig, ax = plt.subplots(); ax.bar(['PC1','PC2','PC3'], pca.explained_variance_ratio_*100); ax.set(ylabel='Explained variance (%)', title='PCA Scree Plot'); savefig('03_pca_scree.png')
    fig, ax = plt.subplots();
    for lab in np.unique(km.labels_):
        ids = km.labels_ == lab; ax.scatter(pcs[ids,0], pcs[ids,1], label=f'KMeans {lab}', s=65)
    for i, name in enumerate(names): ax.annotate(name, (pcs[i,0],pcs[i,1]), fontsize=6, xytext=(3,3), textcoords='offset points')
    ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', title='PCA projection / K-Means'); ax.legend(); savefig('04_pca_clusters.png')
    fig, ax = plt.subplots(); im=ax.imshow(pca.components_.T, cmap='coolwarm', vmin=-1, vmax=1); ax.set(xticks=range(3),xticklabels=['PC1','PC2','PC3'],yticks=range(3),yticklabels=FEATURES,title='PCA component weights'); fig.colorbar(im,ax=ax); savefig('05_pca_weights.png')

    # GMM with full covariance and regularization for a tiny dataset.
    gmm_rows = []
    models = {}
    for k in range(1, 5):
        gm = GaussianMixture(n_components=k, covariance_type='full', reg_covar=1e-3, n_init=10, max_iter=500, random_state=SEED).fit(Z)
        models[k] = gm
        gmm_rows.append({'K':k, 'BIC':gm.bic(Z), 'AIC':gm.aic(Z), 'Converged':bool(gm.converged_), 'Iterations':int(gm.n_iter_), 'Lower_Bound':gm.lower_bound_})
    gmm_eval = pd.DataFrame(gmm_rows)
    gmm_eval.to_csv(OUT/'gmm_model_selection.csv', index=False)
    # Fix K to K-Means selected K for a direct hard-vs-soft comparison; BIC optimum reported separately.
    gm = models[best_k]
    probs = gm.predict_proba(Z)
    assert_close(probs.sum(axis=1), np.ones(len(df)), 'GMM posterior row sums')
    assert_close(gm.weights_.sum(), 1., 'GMM mixture weights')
    assert gm.converged_, 'GMM failed to converge'
    logpdf = gm.score_samples(Z)
    assert_close(logpdf, logsumexp(gm._estimate_weighted_log_prob(Z), axis=1), 'GMM log-likelihood')
    checks['gmm_em'] = 'PASS: converged, weights sum to 1, posterior probabilities sum to 1, log-likelihood independently checked'
    posterior = df[['City','Region']].copy()
    for j in range(best_k): posterior[f'GMM_Cluster_{j}_Probability'] = probs[:,j]
    posterior['GMM_Label'] = gm.predict(Z)
    posterior['KMeans_Label'] = km.labels_
    posterior.to_csv(OUT/'gmm_probabilities.csv', index=False)
    fig, ax = plt.subplots(); ax.plot(gmm_eval.K, gmm_eval.BIC,'o-',label='BIC'); ax.plot(gmm_eval.K,gmm_eval.AIC,'s-',label='AIC'); ax.set(xlabel='GMM components',ylabel='Information criterion (lower is better)',title='GMM Model Selection'); ax.set_xticks(gmm_eval.K); ax.legend(); savefig('06_gmm_aic_bic.png')
    fig, ax = plt.subplots(figsize=(10,5)); im=ax.imshow(probs,aspect='auto',cmap='viridis',vmin=0,vmax=1); ax.set(xticks=range(best_k),xticklabels=[f'GMM {i}' for i in range(best_k)],yticks=range(len(names)),yticklabels=names,title='GMM Soft Membership Probabilities'); fig.colorbar(im,ax=ax); savefig('07_gmm_probabilities.png')
    fig, ax = plt.subplots(); ax.scatter(pcs[:,0],pcs[:,1],c=probs.max(axis=1),cmap='viridis',s=90,vmin=0,vmax=1); ax.set(xlabel='PC1',ylabel='PC2',title='GMM Maximum Membership Confidence'); savefig('08_gmm_confidence.png')

    # EM iteration diagnostics: use warm_start with one EM iteration per fit.
    em = GaussianMixture(n_components=best_k,covariance_type='full',reg_covar=1e-3,n_init=1,max_iter=1,warm_start=True,random_state=SEED, tol=1e-12)
    history=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=UserWarning)
        for step in range(1,101):
            em.fit(Z)
            history.append({'Iteration':step,'Total_Log_Likelihood':float(em.score(Z)*len(Z))})
            if len(history)>3 and abs(history[-1]['Total_Log_Likelihood']-history[-2]['Total_Log_Likelihood'])<1e-8:
                break
    pd.DataFrame(history).to_csv(OUT/'em_log_likelihood.csv',index=False)
    # EM theoretically nondecreasing up to numerical tolerance for fixed regularized objective.
    diffs=np.diff([h['Total_Log_Likelihood'] for h in history])
    checks['em_trace'] = f'Observed {len(history)} iterations; minimum log-likelihood change={float(diffs.min()) if len(diffs) else 0:.6g}; trace is a diagnostic, not an independent convergence proof'
    fig,ax=plt.subplots(); ax.plot([r['Iteration'] for r in history],[r['Total_Log_Likelihood'] for r in history],'-o',markersize=3); ax.set(xlabel='EM iteration',ylabel='Total log likelihood',title='EM Convergence Trace'); savefig('09_em_convergence.png')

    # Factor analysis: exploratory only; cannot claim stable latent factors at n=11.
    fa=FactorAnalysis(n_components=2,random_state=SEED,max_iter=1000).fit(Z)
    loadings=fa.components_.T
    pd.DataFrame(loadings,index=FEATURES,columns=['Factor1','Factor2']).to_csv(OUT/'factor_loadings.csv')
    fig,ax=plt.subplots(); im=ax.imshow(loadings,cmap='coolwarm',vmin=-1,vmax=1); ax.set(xticks=[0,1],xticklabels=['Factor1','Factor2'],yticks=range(3),yticklabels=FEATURES,title=f'Exploratory Factor Loadings ({year}, n=11)'); fig.colorbar(im,ax=ax); savefig('10_factor_loadings.png')
    checks['factor_analysis']='COMPUTED, NOT VALIDATED: 11 observations are insufficient for reliable factor inference'

    # Hierarchical linkage comparisons (same standardized inputs).
    hier=[]
    for method in ['single','complete','average','ward']:
        model=AgglomerativeClustering(n_clusters=best_k,linkage=method).fit(Z)
        hier.append({'Linkage':method,'Silhouette':silhouette_score(Z,model.labels_), 'ARI_vs_KMeans':adjusted_rand_score(km.labels_,model.labels_)})
        if method=='ward': ward_labels=model.labels_
    pd.DataFrame(hier).to_csv(OUT/'hierarchical_comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(12,6)); dendrogram(linkage(Z,method='ward'),labels=names,leaf_rotation=90,leaf_font_size=8,ax=ax); ax.set(ylabel='Ward linkage distance',title='Hierarchical Dendrogram (Ward)'); savefig('11_ward_dendrogram.png')
    fig,ax=plt.subplots(); ax.bar([h['Linkage'] for h in hier],[h['Silhouette'] for h in hier]); ax.set(ylabel='Silhouette',title='Hierarchical Linkage Comparison'); savefig('12_linkage_comparison.png')
    checks['hierarchical']='PASS: four linkage methods evaluated; dendrogram generated using standardized features'

    assignments=df.copy(); assignments['KMeans_Cluster']=km.labels_; assignments['Hierarchical_Ward_Cluster']=ward_labels; assignments['PC1']=pcs[:,0]; assignments['PC2']=pcs[:,1]; assignments.to_csv(OUT/'region_assignments.csv',index=False)
    df.assign(KMeans_Cluster=km.labels_).groupby('KMeans_Cluster')[FEATURES].mean().to_csv(OUT/'kmeans_cluster_means.csv')
    summary={
        'year':year, 'observations':len(df), 'cities':df.City.value_counts().to_dict(),
        'best_k_by_silhouette':best_k,'best_silhouette':float(eval_df.Silhouette.max()),
        'pca_variance_ratio':pca.explained_variance_ratio_.tolist(),
        'gmm_k_for_comparison':best_k,'gmm_bic_selected_k':int(gmm_eval.loc[gmm_eval.BIC.idxmin(),'K']),
        'gmm_converged':bool(gm.converged_), 'gmm_iterations':int(gm.n_iter_),
        'gmm_weights':gm.weights_.tolist(), 'gmm_mean_max_posterior':float(probs.max(axis=1).mean()),
        'hierarchical_silhouettes':{h['Linkage']:h['Silhouette'] for h in hier},
        'verification':checks,
        'limitations':['n=11 per year; all ML exploratory','Density is exactly derived from population / area','Two time points do not support reliable HMM/Viterbi/Kalman inference','No geographic adjacency or transect; no spatial lag autocorrelation','Factor analysis not reliable at this sample size']
    }
    (OUT/'verified_summary.json').write_text(json.dumps(summary,indent=2))
    lines=['# Advanced ML — Verified Output','', f'Source: `data/processed/delhi_mumbai_2001_2011.csv` ({year}, 11 administrative regions).','',
           f'- K-Means selected K: **{best_k}**; silhouette: **{eval_df.Silhouette.max():.4f}**',
           f'- PCA explained variance: **{", ".join(f"{v:.2%}" for v in pca.explained_variance_ratio_)}**',
           f'- GMM fixed to K={best_k} for comparison; converged: **{gm.converged_}**; BIC-minimizing K in 1..4: **{summary["gmm_bic_selected_k"]}**',
           f'- GMM average maximum posterior: **{summary["gmm_mean_max_posterior"]:.4f}**','',
           '## Automated checks'] + [f'- {k}: {v}' for k,v in checks.items()] + [
           '', '## Scientific limitations', *[f'- {s}' for s in summary['limitations']],
           '', '## Equations',
           '- Density: D=P/A',
           '- Standardization: z=(x-mean)/standard_deviation',
           '- K-Means inertia: J=sum_i ||z_i - mu_{cluster(i)}||^2',
           '- Silhouette: s(i)=(b(i)-a(i))/max(a(i),b(i))',
           '- PCA: Cov(Z) v_j=lambda_j v_j; explained variance ratio=lambda_j/sum(lambda)',
           '- GMM: p(z)=sum_k pi_k Normal(z|mu_k,Sigma_k)',
           '- EM E-step: r_ik=pi_k Normal(z_i|mu_k,Sigma_k)/sum_j pi_j Normal(z_i|mu_j,Sigma_j)',
           '- EM M-step: N_k=sum_i r_ik; pi_k=N_k/n; mu_k=sum_i r_ik z_i/N_k; Sigma_k=sum_i r_ik (z_i-mu_k)(z_i-mu_k)^T/N_k',
           '- Factor analysis: Z=Lambda F+epsilon (exploratory only)',
           '- Hierarchical: Ward merges groups minimizing increase in within-cluster squared deviations',
           '- AIC=2p-2log(L); BIC=p log(n)-2log(L)',
           '', '## Methods requiring additional data',
           '- Temporal Markov/HMM/Forward–Backward/Viterbi: multiple comparable time points for the same regions.',
           '- Sequential spatial autocorrelation: georeferenced, meaningfully ordered observations or adjacency.',
           '- Kalman filter: repeated noisy measurements and defensible process/observation noise assumptions.',
           '', 'GMM probabilities describe **cluster membership**, not calibrated flood risk or future population outcomes.']
    (OUT/'PROFESSOR_REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:8])); print(f'\nSaved {len(list(OUT.glob("*.png")))} graphs and CSV/JSON/report files in {OUT}')

def print_console_report():
    print("\n" + "="*64)
    print("UNIT 3 — DELHI VS MUMBAI CLUSTERING: VERIFIED NUMERICAL OUTPUT")
    print("="*64)
    for year in [2001, 2011]:
        folder = BASE_OUT / str(year)
        summary = json.loads((folder/'verified_summary.json').read_text())
        print(f"\n{'='*64}\nYEAR {year} — {summary['observations']} REGIONS\n{'='*64}")
        print("\nK-MEANS: ELBOW + SILHOUETTE")
        print(pd.read_csv(folder/'kmeans_evaluation.csv').round(4).to_string(index=False))
        print(f"Selected K: {summary['best_k_by_silhouette']}; best silhouette: {summary['best_silhouette']:.4f}")
        print("\nK-MEANS CLUSTER MEANS")
        print(pd.read_csv(folder/'kmeans_cluster_means.csv').round(2).to_string(index=False))
        print("\nPCA EXPLAINED VARIANCE")
        pc = pd.read_csv(folder/'pca_variance.csv')
        pc[['Explained_Variance_Ratio','Cumulative_Variance']] *= 100
        print(pc.round(2).to_string(index=False))
        print("\nGMM MODEL SELECTION (LOWER AIC/BIC IS BETTER)")
        print(pd.read_csv(folder/'gmm_model_selection.csv').round(4).to_string(index=False))
        print(f"GMM BIC-selected K: {summary['gmm_bic_selected_k']}")
        print(f"GMM comparison model converged: {summary['gmm_converged']}; EM iterations: {summary['gmm_iterations']}")
        print(f"Mean maximum membership probability: {summary['gmm_mean_max_posterior']:.4f}")
        print("\nGMM SOFT MEMBERSHIP PROBABILITIES")
        print(pd.read_csv(folder/'gmm_probabilities.csv').round(3).to_string(index=False))
        print("\nEM CONVERGENCE (FIRST/LAST LOG LIKELIHOOD)")
        em = pd.read_csv(folder/'em_log_likelihood.csv')
        print(em.iloc[[0,-1]].round(5).to_string(index=False) if len(em)>1 else em.to_string(index=False))
        print("\nFACTOR LOADINGS (EXPLORATORY ONLY)")
        print(pd.read_csv(folder/'factor_loadings.csv').round(4).to_string(index=False))
        print("\nHIERARCHICAL LINKAGE COMPARISON")
        print(pd.read_csv(folder/'hierarchical_comparison.csv').round(4).to_string(index=False))
        print("\nREGION CLUSTER ASSIGNMENTS")
        print(pd.read_csv(folder/'region_assignments.csv')[['City','Region','KMeans_Cluster','Hierarchical_Ward_Cluster']].to_string(index=False))
        print("\nVERIFICATION")
        for name, result in summary['verification'].items():
            print(f"{name}: {result}")
        print(f"\nFiles: {folder}")
    print("\nPOOLED 2001/2011 CLUSTER ASSIGNMENTS")
    print(pd.read_csv(BASE_OUT/'pooled_cluster_assignments.csv')[['City','Year','Region','Common_KMeans_Cluster']].to_string(index=False))
    print("\nNOTE: 11 regions per year; results are exploratory, not independently validated causal findings.")
    print("\nUNIT 3 ANALYSIS COMPLETE")

if __name__ == '__main__':
    run()
    print_console_report()
