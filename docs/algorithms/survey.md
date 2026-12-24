# Boosting beyond binary classification: candidate algorithms

A survey of boosters and weak learners for the multi-class, regression and
ranking tasks planned in
[the task-typed design](../superpowers/specs/2026-12-05-task-typed-boosting-design.md),
from the classical methods to the current state of the art, with the line of
descent between them. BibTeX keys refer to [`references.bib`](references.bib).

Columns:

- **Problem**: what the booster hands its weak learner each round, in the
  terms of `crate::core::problem` (existing: `Weighted<Binary>`,
  `Weighted<Real>`; the others are planned).
- **Lib**: fits the `Booster` / `WeakLearner` split as a library algorithm.
  ✓ yes; △ yes, but needs a new problem type or a non-trivial weak learner;
  ✗ theory only (no practical algorithm, or the algorithm calls an oracle we
  cannot implement generally).
- **Demo**: runs in the single-threaded wasm demo on a few hundred 2-D (or
  1-D) points in seconds.
- **Role**: *classic* (the original), *step* (a named improvement in the
  lineage), *sota* (today's practical standard), *theory* (recent
  theoretical result).

"System" methods (XGBoost, LightGBM, CatBoost) are listed for the algorithmic
idea each introduced (second-order steps, histogram/GOSS sampling, ordered
boosting); MiniBoosts would implement that idea, not the system.

## Multi-class classification

| Algorithm | Key | Problem | Lib | Demo | Role | Note |
|---|---|---|---|---|---|---|
| AdaBoost.M1 | `freund1997decision` | `Weighted<Multiclass>` | ✓ | ✓ | classic | Needs weak error < 1/2, too strong for K > 2. |
| AdaBoost.M2 | `freund1997decision` | `LabelWeighted` (pseudo-loss over mislabels) | △ | ✓ | classic | Weak learner minimizes pseudo-loss. |
| AdaBoost.MH | `schapire1999improved` | `LabelWeighted` (Hamming over example–label pairs) | △ | ✓ | classic | One-vs-all with shared weak hypotheses; real-valued votes. |
| AdaBoost.OC / ECC | `schapire1997output`, `guruswami1999multiclass` | `Weighted<Binary>` on recoded labels | ✓ | ✓ | classic | Error-correcting output codes; reuses binary weak learners. |
| Multi-class LogitBoost | `friedman2000additive` | `Weighted<Real>` ×K (Newton steps) | ✓ | ✓ | step | K regressions per round; the bridge to gradient boosting. |
| SAMME | `zhu2009multiclass` | `Weighted<Multiclass>` | ✓ | ✓ | step | AdaBoost.M1 with α + ln(K−1): weak error < 1 − 1/K gives a positive vote, but does not guarantee boosting. |
| SAMME.R | `zhu2009multiclass` | `Weighted<Multiclass>` (class probabilities) | ✓ | ✓ | step | Real-valued variant; only in the paper's preprint (Algorithm 4), not in the published version. Deprecated in scikit-learn 1.4+. |
| ABC-Boost / ABC-LogitBoost | `li2009abc`, `li2010robust` | `Weighted<Real>` ×(K−1) | ✓ | ✓ | step | Adaptive base class; robust LogitBoost tree splits. |
| AOSO-LogitBoost | `sun2012aoso` | `Weighted<Real>` (2 classes/round) | ✓ | ✓ | step | One-vs-one Newton step per tree node. |
| AdaBoost.MH + Hamming trees | `kegl2009products`, `kegl2014return` | `LabelWeighted` | △ | ✓ | step | Products of stumps / vector-valued trees; strong in benchmarks. |
| GD-MCBoost (CD-MCBoost) | `saberian2011multiclass` | `Weighted<Real>` (vector codewords) | △ | ✓ | step | Functional gradient descent with codewords; margin theory. |
| AdaBoost.MM | `mukherjee2013theory` | `CostSensitive` (cost matrix) | △ | ✓ | step | Minimal weak-learning condition (cost-sensitive edge over random). |
| Softmax gradient boosting | `friedman2001greedy` | `Weighted<Real>` ×K | ✓ | ✓ | sota | K trees per round on softmax gradients; what XGBoost/LightGBM/CatBoost run. |
| + second-order steps | `chen2016xgboost` | `Weighted<Real>` (gradient, hessian) | ✓ | ✓ | sota | Newton leaf values with L2 regularization. |
| Multiclass boosting, cost of weak learning | `brukhim2021multiclass` | `Weighted<Multiclass>` | ✗ | ✗ | theory | Oracle-call vs weak sample-complexity trade-off. |
| Improper multiclass boosting | `brukhim2023improper` | list learner | ✗ | ✗ | theory | Boosting via list learners. |
| Simple and intuitive weak learning criteria | `brukhim2023simple` | `Weighted<Multiclass>` + hint (label list) | △ | ✓ | theory | Weak = better than random given a hint; complexity independent of K; boosts weak → list → strong. Implementable if the weak learner accepts a candidate-label list. |
| Generalized boosting (Of Dice and Games) | `bressan2025dice` | `CostSensitive` | ✗ | ✗ | theory | Which cost-sensitive / multi-objective guarantees are boostable; intermediate multi-class guarantees. |
| (α,β)-stability for vector-valued prediction | `qian2026stability` | vector-valued | ✗? | ✗ | theory | 2026 preprint; algorithmic content not yet checked. |

Line of descent for the demo: **AdaBoost.M1 → SAMME → multi-class
LogitBoost → softmax GBM (+ second-order)**, with AdaBoost.MH as the
label-weighted branch. Brukhim et al. 2023 is the most recent algorithm that
could run, provided a weak learner that takes a label list.

## Regression

| Algorithm | Key | Problem | Lib | Demo | Role | Note |
|---|---|---|---|---|---|---|
| AdaBoost.R | `freund1997decision` | `Weighted<Real>` (reduction to binary) | △ | ✓ | classic | Reduces to binary on a continuum of thresholds; rarely used. |
| AdaBoost.R2 | `drucker1997improving` | `Weighted<Real>` | ✓ | ✓ | classic | **Implemented** (`AdaBoostR2`). Reweights by bounded relative loss; weighted-median output. |
| Boosting methods for regression | `duffy2002boosting` | `Weighted<Real>` | ✓ | ✓ | classic | SquareLev and others; residual fitting with guarantees. |
| LP regression boosting | `ratsch2002sparse` | `Weighted<Real>` (column generation) | ✓ | ✓ | classic | ε-insensitive LP, like LPBoost; fits MiniBoosts' LP boosters. |
| AdaBoost.RT | `solomatine2004adaboostrt` | `Weighted<Real>` | ✓ | ✓ | step | Thresholded relative error as binary error. |
| AnyBoost | `mason1999boosting` | `Weighted<Real>` | ✓ | ✓ | step | Boosting as functional gradient descent. |
| Gradient boosting (LS, LAD, Huber) | `friedman2001greedy` | `Weighted<Real>` | ✓ | ✓ | step | **Implemented** (`GradientBoostingRegression`). Fit trees to negative gradients; shrinkage. |
| L2Boost | `buhlmann2003boosting` | `Weighted<Real>` | ✓ | ✓ | step | Squared-loss GBM with early-stopping theory. |
| Stochastic gradient boosting | `friedman2002stochastic` | `Weighted<Real>` (row subsample) | ✓ | ✓ | step | **Implemented** (`GradientBoostingRegression::subsample`). Subsampling per round. |
| Second-order (Newton) boosting | `chen2016xgboost` | `Weighted<Real>` (gradient, hessian) | ✓ | ✓ | sota | Newton leaf values, L2 penalty on leaves, min-gain pruning. |
| GOSS / histogram splits | `ke2017lightgbm` | `Weighted<Real>` | ✓ | ✓ | sota | Gradient-based one-side sampling; binned splits (MiniBoosts' trees already bin). |
| Ordered boosting | `prokhorenkova2018catboost` | `Weighted<Real>` | △ | ✓ | sota | Unbiased gradients via permutations; needs per-permutation models. |
| NGBoost | `duan2020ngboost` | `Weighted<Real>` ×(distribution params) | ✓ | ✓ | sota | **Implemented** (`NgBoost`, Normal, log score): one weak-learner call per parameter each round. Probabilistic regression with natural gradients; predicts a distribution. |
| ε-insensitive boosting | `mitsuboshi2024insensitive` | `Weighted<Real>` | ✓ | ✓ | step | The authors' method for linear regression with insensitive loss. |

Line of descent for the demo: **AdaBoost.R2 → gradient boosting (LS) →
stochastic GB → second-order (XGBoost-style)**, with NGBoost as an optional
probabilistic branch (bands around the curve).

Note: the binary `GradientBoosting` trains on ±1 labels (`Sample<Binary>`);
the regression boosters take `Sample<Real>` and output a `Regressor`.

## Ranking

| Algorithm | Key | Problem | Lib | Demo | Role | Note |
|---|---|---|---|---|---|---|
| RankBoost | `freund2003efficient` | `Pairwise` (distribution over pairs) | △ | ✓ | classic | Weak rankers on crucial pairs. |
| RankBoost.B | `freund2003efficient` | `Weighted<Ranking>` (bipartite) | ✓ | ✓ | classic | O(m) per round for bipartite feedback; equivalent to AdaBoost in the limit (`rudin2009margin`). |
| P-Norm Push | `rudin2009pnorm` | `Pairwise` | △ | ✓ | step | Concentrates on the top of the list. |
| RankNet | `burges2005ranknet` | — | ✗ | — | step | Neural; listed as the origin of the λ-gradients. |
| LambdaRank | `burges2006lambdarank` | — | ✗ | — | step | λ-gradients (NDCG-weighted pairwise); neural. |
| AdaRank | `xu2007adarank` | `Weighted<Ranking>` (query weights) | ✓ | ✓ | step | Boosts directly on IR measures (MAP, NDCG). |
| GBRank | `zheng2007general` | `Weighted<Real>` on pair targets | ✓ | ✓ | step | Gradient boosting with pairwise hinge loss. |
| McRank | `li2007mcrank` | `Weighted<Multiclass>` | ✓ | ✓ | step | Ranking by multi-class GBM on relevance grades. |
| LambdaMART | `burges2010ranknet`, `wu2010adapting` | `Weighted<Real>` (λ-gradients) | ✓ | ✓ | sota | GBM with λ-gradients; the long-standing standard. |
| YetiRank | `gulin2011yetirank` | `Weighted<Real>` | ✓ | ✓ | sota | Randomized pair weights; CatBoost's default ranker. |
| LambdaLoss | `wang2018lambdaloss` | `Weighted<Real>` | ✓ | ✓ | sota | Metric-driven loss framework generalizing LambdaRank. |
| Unbiased LambdaMART | `hu2019unbiased` | `Weighted<Real>` | △ | ✗ | step | Click-bias correction; needs click logs, not demo data. |
| StochasticRank | `ustimenko2020stochasticrank` | `Weighted<Real>` | △ | ✓ | sota | Smoothed, globally convergent optimization of ranking metrics. |
| Tricks for LTR (YetiRank / StochasticRank study) | `lyzhin2023tricks` | `Weighted<Real>` | ✓ | ✓ | sota | Systematic comparison; YetiRank-based state of the art for GBDT ranking. |

Line of descent for the demo: **RankBoost(.B) → AdaRank → GBRank / McRank →
LambdaMART → YetiRank**. The demo can stay bipartite at first (RankBoost.B
on the Binary board, plus an ROC curve) and add graded relevance later.

## Weak learners

| Weak learner | Problems | Exists | Note |
|---|---|---|---|
| Decision tree (classification) | `Weighted<Binary>` | ✓ | Extend to `Weighted<Multiclass>` (Gini / entropy over K classes) `breiman1984cart`. |
| Regression tree | `Weighted<Real>` | ✓ | Add gradient + hessian leaf values for second-order steps. |
| Vector-valued (Hamming) tree | `LabelWeighted` | — | For AdaBoost.MH `kegl2014return`. |
| Multinomial logistic regression | `Weighted<Multiclass>` | — | Small, smooth weak learner for the demo. |
| Naive Bayes (K classes) | `Weighted<Multiclass>` | ✓ | **Implemented** (`MulticlassNaiveBayes`). |
| Weak ranker (threshold on one feature) | `Pairwise`, `Weighted<Ranking>` | — | RankBoost's weak learner. |
| Linear regressor | `Weighted<Real>` | partial | Weighted least squares; for L2Boost on linear bases. |

## Suggested order

1. **Regression**: a `Sample<Real>` booster sharing GBM's core (LS / LAD /
   Huber), AdaBoost.R2 as the classical baseline, then stochastic and
   second-order variants; the Regression demo tab.
2. **Multi-class**: `Sample<Multiclass>`, multi-class tree, SAMME /
   AdaBoost.M1, softmax GBM; then AdaBoost.MH and Brukhim et al. 2023.
3. **Ranking**: `Sample<Ranking>`, RankBoost.B (bipartite) and RankBoost,
   then LambdaMART / YetiRank.
