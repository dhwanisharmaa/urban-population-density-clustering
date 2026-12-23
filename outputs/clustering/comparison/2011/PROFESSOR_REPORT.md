# Advanced ML — Verified Output

Source: `data/processed/delhi_mumbai_2001_2011.csv` (2011, 11 administrative regions).

- K-Means selected K: **2**; silhouette: **0.3931**
- PCA explained variance: **59.41%, 36.59%, 3.99%**
- GMM fixed to K=2 for comparison; converged: **True**; BIC-minimizing K in 1..4: **3**
- GMM average maximum posterior: **1.0000**

## Automated checks
- dataset: PASS: 11 regions, Delhi/Mumbai, 2011; density formula and class labels verified
- standardization: PASS: zero mean and unit population standard deviation
- kmeans: PASS: inertia independently recalculated; selected K=2
- pca: PASS: explained variance sums to 1; component directions orthonormal
- gmm_em: PASS: converged, weights sum to 1, posterior probabilities sum to 1, log-likelihood independently checked
- em_trace: Observed 10 iterations; minimum log-likelihood change=-7.80963e-07; trace is a diagnostic, not an independent convergence proof
- factor_analysis: COMPUTED, NOT VALIDATED: 11 observations are insufficient for reliable factor inference
- hierarchical: PASS: four linkage methods evaluated; dendrogram generated using standardized features

## Scientific limitations
- n=11 per year; all ML exploratory
- Density is exactly derived from population / area
- Two time points do not support reliable HMM/Viterbi/Kalman inference
- No geographic adjacency or transect; no spatial lag autocorrelation
- Factor analysis not reliable at this sample size

## Equations
- Density: D=P/A
- Standardization: z=(x-mean)/standard_deviation
- K-Means inertia: J=sum_i ||z_i - mu_{cluster(i)}||^2
- Silhouette: s(i)=(b(i)-a(i))/max(a(i),b(i))
- PCA: Cov(Z) v_j=lambda_j v_j; explained variance ratio=lambda_j/sum(lambda)
- GMM: p(z)=sum_k pi_k Normal(z|mu_k,Sigma_k)
- EM E-step: r_ik=pi_k Normal(z_i|mu_k,Sigma_k)/sum_j pi_j Normal(z_i|mu_j,Sigma_j)
- EM M-step: N_k=sum_i r_ik; pi_k=N_k/n; mu_k=sum_i r_ik z_i/N_k; Sigma_k=sum_i r_ik (z_i-mu_k)(z_i-mu_k)^T/N_k
- Factor analysis: Z=Lambda F+epsilon (exploratory only)
- Hierarchical: Ward merges groups minimizing increase in within-cluster squared deviations
- AIC=2p-2log(L); BIC=p log(n)-2log(L)

## Methods requiring additional data
- Temporal Markov/HMM/Forward–Backward/Viterbi: multiple comparable time points for the same regions.
- Sequential spatial autocorrelation: georeferenced, meaningfully ordered observations or adjacency.
- Kalman filter: repeated noisy measurements and defensible process/observation noise assumptions.

GMM probabilities describe **cluster membership**, not calibrated flood risk or future population outcomes.
