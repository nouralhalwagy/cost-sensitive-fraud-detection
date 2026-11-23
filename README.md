# Cost-Sensitive Fraud Detection under Extreme Class Imbalance

**A from-scratch study of weighted logistic regression, focal loss, prior-shift correction and calibrated Bayes decisions on the ULB credit-card fraud benchmark**

[![notebook](https://img.shields.io/badge/notebook-executed%20with%20outputs-blue)](notebooks/fraud_detection_research.ipynb)
![python](https://img.shields.io/badge/python-3.12-informational)
![license](https://img.shields.io/badge/license-MIT-green)

---

## Abstract

Fraud detection is a decision problem under extreme class imbalance: here 0.173% of 284,807 transactions are fraudulent. A useful model must rank transactions well *and* output calibrated probabilities that can feed a cost-sensitive decision rule. We derive weighted, $\ell_2$-regularised logistic regression and focal loss from first principles, implement both in NumPy with two solvers (Nesterov-accelerated gradient with adaptive restart, and damped Newton/IRLS), and verify them against scikit-learn to $|\Delta J| = 3\times10^{-14}$. We compare against Random Forest and XGBoost using repeated stratified cross-validation, the corrected resampled $t$-test, DeLong's test and paired bootstrap intervals.

Five findings stand out:

1. XGBoost leads on PR-AUC (0.861 vs 0.747; $p=0.002$), but **ROC-AUC cannot separate the models** (DeLong $p=0.15$).
2. Class re-weighting and focal loss **do not improve ranking**, and they badly damage calibration.
3. A **closed-form intercept shift** derived from the weighted risk removes 99.4% of the Brier-score damage at zero cost, but the observed shift (5.0) is smaller than the theoretical one (6.36). This exposes model misspecification.
4. In an example-dependent Bayes decision rule, calibrated models save 71–74% of fraud losses. The *same ranking* without calibration **loses 342%**.
5. Under a temporal split the tree ensembles lose up to 0.06 AP, while the linear models are stable. The XGBoost–LR gap shrinks from 0.114 to about 0.045.

---

## 1. Problem formulation

Data $\mathcal{D}=\{(\mathbf{x}_i, y_i, a_i)\}_{i=1}^{n}$, with $\mathbf{x}_i\in\mathbb{R}^{31}$, $y_i\in\{0,1\}$ and transaction amount $a_i$. We estimate the posterior $\eta(\mathbf{x})=\Pr(Y=1\mid\mathbf{x})$. A review costs $c_a$, and a missed fraud costs $a$. The conditional risks are $R(\text{alert}\mid\mathbf{x})=c_a$ and $R(\text{pass}\mid\mathbf{x})=\eta(\mathbf{x})\,a$, so the Bayes-optimal rule is

$$
\delta^\star(\mathbf{x}) = \mathbb{1}\left[\eta(\mathbf{x}) > \frac{c_a}{a(\mathbf{x})}\right].
$$

This rule needs **calibrated** probabilities, so we evaluate ranking (PR-AUC as the primary metric, plus ROC-AUC), calibration (Brier score, log-loss, ECE) and utility (savings).

## 2. Method

### 2.1 Weighted logistic regression

With $z_i=\mathbf{w}^\top\mathbf{x}_i+b$, $p_i=\sigma(z_i)$, class weights $s_i\in\{s_+,s_-\}$ and $S=\sum_i s_i$:

$$
J(\mathbf{w},b)=\frac{1}{S}\sum_{i=1}^{n}s_i\Big[\log\big(1+e^{z_i}\big)-y_i z_i\Big]+\frac{\lambda}{2}\lVert\mathbf{w}\rVert_2^2 .
$$

Using $\sigma'(z)=\sigma(z)(1-\sigma(z))$, we get $\partial\ell/\partial z = \sigma(z)-y$. Hence

$$
\nabla_{\mathbf{w}}J=\frac{1}{S}X^\top\big(\mathbf{s}\odot(\mathbf{p}-\mathbf{y})\big)+\lambda\mathbf{w},\qquad
\frac{\partial J}{\partial b}=\frac{1}{S}\mathbf{s}^\top(\mathbf{p}-\mathbf{y}),
$$

$$
\nabla^2 J=\frac{1}{S}\tilde X^\top\mathrm{diag}\big(\mathbf{s}\odot\mathbf{p}\odot(\mathbf{1}-\mathbf{p})\big)\tilde X+\lambda\bar I\ \succeq\ 0,
\qquad L=\frac{1}{4S}\lambda_{\max}\big(\tilde X^\top\mathrm{diag}(\mathbf{s})\tilde X\big)+\lambda .
$$

### 2.2 Update rules

**Nesterov accelerated gradient with adaptive restart** (step $1/L$):

$$
t_{k+1}=\tfrac{1}{2}\big(1+\sqrt{1+4t_k^2}\big),\quad
\mathbf{v}_k=\boldsymbol\theta_k+\tfrac{t_k-1}{t_{k+1}}(\boldsymbol\theta_k-\boldsymbol\theta_{k-1}),\quad
\boldsymbol\theta_{k+1}=\mathbf{v}_k-\tfrac{1}{L}\nabla J(\mathbf{v}_k).
$$

Momentum is reset whenever $\nabla J(\mathbf{v}_k)^\top(\boldsymbol\theta_{k+1}-\boldsymbol\theta_k)>0$ (O'Donoghue & Candès, 2015).

**Damped Newton / IRLS**: $\ \boldsymbol\theta_{k+1}=\boldsymbol\theta_k-\alpha_k H_k^{-1}\nabla J(\boldsymbol\theta_k)$, with Armijo backtracking.

### 2.3 Focal loss

The focal loss is $\ell_\gamma=-y(1-p)^\gamma\log p-(1-y)p^\gamma\log(1-p)$. Its derived gradient is

$$
\frac{\partial\ell_\gamma}{\partial z}= y\,(1-p)^\gamma\big(\gamma p\log p+p-1\big)+(1-y)\,p^\gamma\big(p-\gamma(1-p)\log(1-p)\big).
$$

At $\gamma=0$ this reduces to $p-y$.

### 2.4 Prior-shift correction

Minimising the pointwise weighted risk $-s_+\eta\log q-s_-(1-\eta)\log(1-q)$ gives

$$
\mathrm{logit}\,q^\star(\mathbf{x})=\mathrm{logit}\,\eta(\mathbf{x})+\log\frac{s_+}{s_-}.
$$

Re-weighting therefore preserves the ranking and shifts every logit by a constant. Subtracting $\log(s_+/s_-)$ from the intercept should restore calibration.

The full derivations, including the Hessian, the smoothness constant, IRLS and the focal-loss chain rule, are in [§3 of the notebook](notebooks/fraud_detection_research.ipynb).

## 3. Experimental setup

* **Data.** [Kaggle `mlg-ulb/creditcardfraud`](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Features: `V1`–`V28` (PCA), $\log(1+\text{Amount})$, and hour of day on the unit circle ($d=31$). Standardisation is fitted inside each training fold.
* **Protocol.** Repeated stratified 5-fold CV ×2 (10 paired splits). Out-of-fold predictions are used for curves, calibration and cost. A temporal holdout trains on the first 80% of the time range and tests on the last 20%.
* **Statistics.** Corrected resampled $t$-test (Nadeau & Bengio, 2003), fast DeLong test, and a stratified paired bootstrap ($B=1000$, computed in $O(n)$ per replicate via weighted cumulative sums).
* **Verification.** Finite-difference gradient check (relative error about $2\times10^{-10}$). Same optimum as scikit-learn ($\max|\Delta w| = 1.4\times10^{-6}$).

## 4. Results

### 4.1 Main comparison (10 paired CV splits; OOF 95% bootstrap CIs)

| Model | PR-AUC (fold mean ± sd) | PR-AUC OOF [95% CI] | ROC-AUC OOF [95% CI] | Brier ×10³ |
|---|---|---|---|---|
| Scratch-LR (unweighted) | 0.761 ± 0.024 | 0.760 [0.720, 0.795] | 0.976 [0.968, 0.984] | 0.70 |
| Scratch-LR (balanced) | 0.747 ± 0.031 | 0.743 [0.701, 0.785] | 0.977 [0.968, 0.985] | 23.51 |
| Scratch-LR (focal, γ=2) | 0.751 ± 0.022 | 0.749 [0.710, 0.785] | 0.975 [0.966, 0.983] | 2.98 |
| sklearn-LR (balanced) | 0.748 ± 0.030 | 0.743 [0.701, 0.785] | 0.977 [0.967, 0.985] | 23.55 |
| Random Forest | 0.833 ± 0.025 | 0.833 [0.802, 0.861] | 0.955 [0.947, 0.972] | 0.48 |
| **XGBoost** | **0.861 ± 0.023** | **0.859 [0.828, 0.886]** | **0.981 [0.974, 0.988]** | **0.38** |

### 4.2 Paired significance tests

| Comparison | ΔAP | corrected-$t$ 95% CI | $p$ (corr. $t$) | ΔAP bootstrap 95% CI | ΔROC-AUC | $p$ (DeLong) |
|---|---|---|---|---|---|---|
| XGBoost − Scratch-LR (balanced) | +0.114 | [+0.056, +0.172] | 0.002 | [+0.086, +0.148] | +0.004 | 0.151 |
| XGBoost − Random Forest | +0.029 | [+0.010, +0.048] | 0.008 | [+0.015, +0.038] | +0.026 | <0.001 |
| Scratch balanced − unweighted | −0.014 | [−0.040, +0.012] | 0.257 | [−0.032, −0.002] | +0.001 | 0.789 |
| Scratch focal − unweighted | −0.010 | [−0.019, −0.001] | 0.029 | [−0.015, −0.006] | −0.002 | <0.001 |
| Scratch balanced − sklearn balanced | −0.001 | [−0.002, +0.001] | 0.444 | [−0.002, +0.001] | +0.000 | 0.269 |

![ROC and PR curves](figures/roc_pr.png)

The low-FPR panel shows why ROC-AUC fails to separate XGBoost from logistic regression. The curves differ only at FPR below $10^{-3}$, which ROC-AUC barely weighs but which drives precision.

### 4.3 Calibration and the prior-shift correction

| Model | PR-AUC | Brier ×10³ | log-loss ×10³ | ECE ×10³ | mean $\hat p/\pi$ |
|---|---|---|---|---|---|
| Scratch-LR (unweighted) | 0.760 | 0.70 | 4.09 | 0.48 | 1.00 |
| Scratch-LR (balanced) | 0.743 | 23.59 | 108.39 | 76.98 | 45.56 |
| **+ prior correction (closed form)** | **0.743** | **0.84** | **6.56** | **0.70** | **1.37** |
| Scratch-LR (focal, γ=2) | 0.749 | 2.98 | 46.93 | 43.63 | 26.09 |
| XGBoost | 0.859 | 0.37 | 2.65 | 0.24 | 0.87 |

![calibration](figures/calibration.png)

*Left:* reliability diagram with log-spaced bins. Bins that contain no frauds sit on the $10^{-6}$ floor. *Right:* the per-transaction logit shift caused by re-weighting is centred at 5.0, not the theoretical 6.36. The proposition assumes a well-specified model, and the linear model is misspecified, so re-weighting also tilts the slope.

### 4.4 Cost-sensitive decisions (review cost $c_a$ = €5; the no-alert policy loses €60,128)

| Model | Bayes rule $\hat\eta \cdot a \gt c_a$ | fixed $\hat p \gt 0.5$ |
|---|---|---|
| Scratch-LR (unweighted) | 71.8% | 45.5% |
| Scratch-LR (balanced), uncorrected | **−342.1%** (53,093 alerts) | 24.1% |
| Scratch-LR (balanced) + prior correction | 71.4% | 71.1% |
| Random Forest | 66.2% | 65.9% |
| **XGBoost** | **74.0%** | 71.6% |

![cost sensitivity](figures/cost_sensitivity.png)

### 4.5 Ablations (from-scratch LR, 5 folds)

| Factor | Finding |
|---|---|
| $\lambda\in\{0,\dots,10^{-1}\}$ | Flat for $\lambda\le10^{-3}$ (AP 0.743–0.744). Stronger regularisation hurts (0.714 at $10^{-2}$). |
| Imbalance strategy | none 0.761 ≈ √-balanced 0.760 ≈ focal γ=0.5 0.761 > focal γ=2 0.750 > balanced 0.743 > focal γ=5 0.722 |
| Features | PCA only 0.743, + amount 0.743, + hour 0.743. Amount and time add nothing linearly. |
| Optimiser | GD stopped at 300 iterations 0.747 vs converged Newton 0.743. Early stopping acts as mild implicit regularisation. |

![ablations](figures/ablations.png)
![convergence](figures/convergence.png)

### 4.6 Temporal validation (train on the first 80% of time, test on the last 20%; 75 test frauds)

| Model | AP random CV | AP temporal [95% CI] |
|---|---|---|
| Scratch-LR (unweighted) | 0.761 | 0.755 [0.670, 0.838] |
| Scratch-LR (balanced) | 0.747 | 0.752 [0.647, 0.858] |
| Random Forest | 0.833 | 0.775 [0.681, 0.861] |
| XGBoost | 0.861 | 0.798 [0.707, 0.881] |

## 5. Discussion and limitations

* **Ranking and calibration are separate goals.** Under 1:578 imbalance, re-weighting is often recommended by reflex, yet it buys nothing in AP and destroys calibration. When it is used, the closed-form shift recovers almost all of the calibration, but a misspecified model leaves a residual distortion in the slope.
* **Metric choice changes conclusions.** The same pair of models is "not significantly different" under ROC-AUC ($p = 0.15$) and clearly different under PR-AUC ($p = 0.002$).
* **Random CV flatters high-capacity models.** Under a temporal split, the tree ensembles drop 0.06 AP while linear models hold steady. This is consistent with near-duplicate transactions from the same card leaking across random folds (1,081 exact duplicates). The dataset has no card IDs to test this directly.
* **Limitations.** The features are anonymised PCA components fitted by the data provider on the full dataset, which leaks a little test information. The data cover only two days from one issuer in 2013. The temporal test set has only 75 frauds. The cost model is assumed. Baseline hyper-parameters were not tuned.
* **Future work.** A from-scratch MLP on the same weighted objective; Platt, isotonic and beta calibration versus the analytic shift; decision-focused training with amount-weighted loss and alert budgets; rolling-origin drift evaluation; Laplace-approximate Bayesian LR (the Hessian is already available) for per-transaction uncertainty.

## 6. Reproduce

```bash
git clone https://github.com/nouralhalwagy/cost-sensitive-fraud-detection.git && cd cost-sensitive-fraud-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
kaggle datasets download -d mlg-ulb/creditcardfraud -p data --unzip   # or download manually, see data/README.md
cd notebooks && jupyter nbconvert --to notebook --execute --inplace fraud_detection_research.ipynb
```

All seeds are fixed (`SEED = 42`). The full notebook runs in about 28 minutes on a 20-thread CPU, and most of that time goes to Random Forest and the focal-loss ablations. Figures are written to `figures/`, and tables to `results/` (CSV, plus `summary.json`).

```
├── notebooks/fraud_detection_research.ipynb   # derivations, implementation, experiments (with saved outputs)
├── figures/                                   # all plots used here
├── results/                                   # main_results, statistical_tests, calibration, cost_policies, ablations, temporal
├── data/README.md                             # how to obtain creditcard.csv (not redistributed)
└── requirements.txt
```

## References

Bahnsen, Aouada & Ottersten (2014), *Example-dependent cost-sensitive logistic regression*, ICMLA ·
Beck & Teboulle (2009), *FISTA*, SIAM J. Imaging Sci. ·
Dal Pozzolo et al. (2015), *Calibrating probability with undersampling for unbalanced classification*, IEEE SSCI ·
DeLong, DeLong & Clarke-Pearson (1988), *Comparing correlated ROC curves*, Biometrics ·
Lin et al. (2017), *Focal loss for dense object detection*, ICCV ·
Nadeau & Bengio (2003), *Inference for the generalization error*, Machine Learning ·
O'Donoghue & Candès (2015), *Adaptive restart for accelerated gradient schemes*, FoCM ·
Saito & Rehmsmeier (2015), *The precision-recall plot is more informative than the ROC plot*, PLoS ONE ·
Sun & Xu (2014), *Fast implementation of DeLong's algorithm*, IEEE SPL.

Dataset: Worldline & ULB Machine Learning Group, released under the Open Database License (ODbL).
