# Here are the most-watched YouTube explanations for every algorithm used across the two-stage pipeline in [optimizer.py], grouped by phase

## Phase 1 — Preprocessing & Directional Feature Encoding

* **Z-Score Standardization (`StandardScaler`)**
  * [Z-Scores, Standardization, and the Standard Normal Distribution](https://www.youtube.com/watch?v=2tuBREK_mgE) — *Simple Learning Pro* (~2.0M views, 6:57)
  * [Standardization vs Normalization Clearly Explained!](https://www.youtube.com/watch?v=sxEqtjLC0aM) — *Normalized Nerd* (~239K views, 5:48)
* **One-Hot & Ordinal Categorical Encoding (`OneHotEncoder`, `ordinal_categories`)**
  * [One-Hot, Label, Target and K-Fold Target Encoding, Clearly Explained!!!](https://www.youtube.com/watch?v=589nCGeWG1w) — *StatQuest with Josh Starmer* (~119K views, 15:23)
  * [Quick explanation: One-hot encoding](https://www.youtube.com/watch?v=G2iVj7WKDFk) — *Mısra Turp* (~80K views, 1:43)

## Phase 2 (Stage 1) — Regularized Constrained PCA & Projected Gradient

* **Principal Component Analysis (PCA) & Shared Latent Variance (`_fit_constrained_pca_weights`)**
  * [StatQuest: Principal Component Analysis (PCA), Step-by-Step](https://www.youtube.com/watch?v=FgakZw6K1QQ) — *StatQuest with Josh Starmer* (~3.8M views, 21:58)
  * [StatQuest: PCA main ideas in only 5 minutes!!!](https://www.youtube.com/watch?v=HMOI_lkzW08) — *StatQuest with Josh Starmer* (~1.7M views, 6:05)
* **Singular Value Decomposition (SVD) Initialization**
  * [Singular Value Decomposition (SVD): Mathematical Overview](https://www.youtube.com/watch?v=nbBvuuNVfco) — *Steve Brunton* (~538K views, 12:51)
* **Ledoit–Wolf Correlation Shrinkage & L2 Diversification (`_matrix_free_ledoit_wolf_shrinkage`)**
  * [Regularization Part 1: Ridge (L2) Regression](https://www.youtube.com/watch?v=Q81RR3yKn30) — *StatQuest with Josh Starmer* (~1.5M views, 20:27) — explains L2 penalty mechanics (`γ ‖w − w_eq‖²`).
  * [Covariance matrix shrinkage: Ledoit and Wolf (2004)](https://www.youtube.com/watch?v=heXLyuCTP1Y) — *NEDL* (~6.8K views, 16:35) — directly walks through the Ledoit–Wolf linear shrinkage estimator toward the identity matrix.
* **Gradient Descent, Simplex Projection & Armijo Backtracking Line Search (`project_to_constrained_simplex`)**
  * [Gradient descent, how neural networks learn](https://www.youtube.com/watch?v=IHZwWFHWa-w) — *3Blue1Brown* (~9.9M views, 20:33)
  * [Gradient Descent, Step-by-Step](https://www.youtube.com/watch?v=sDv4f4s2SB8) — *StatQuest with Josh Starmer* (~1.9M views, 23:54)
  * [5.1 Proximal and Projected Gradient Descent](https://www.youtube.com/watch?v=m73Fy_rHV0A) — *Constantine Caramanis (UT Austin)* (~26K views, 35:04) — covers projected gradient steps onto convex sets like the simplex.
  * [Newton's method | Backtracking Armijo Search | Theory and Python Code](https://www.youtube.com/watch?v=jnZYZwp4d_I) — *Ahmad Bazzi* (~60K views, 34:59)

## Phase 3 (Stage 2) — Monotonic Normal Calibration (`ScoreNormalizer`)

* **Normal Quantiles & Rank-Based Quantile Normalization (`normalizer="quantile"`)**
  * [Quantile-Quantile Plots (QQ plots), Clearly Explained!!!](https://www.youtube.com/watch?v=okjYjClSjOg) — *StatQuest with Josh Starmer* (~661K views, 6:56) — explains theoretical normal plotting positions (Blom quantiles).
  * [Quantiles and Percentiles, Clearly Explained!!!](https://www.youtube.com/watch?v=IFKQLDmRK0Y) — *StatQuest with Josh Starmer* (~392K views, 6:30)
  * [Quantile Normalization, Clearly Explained!!!](https://www.youtube.com/watch?v=ecjN6Xpv6SE) — *StatQuest with Josh Starmer* (~88K views, 4:52)
* **Cubic Hermite Splines / Monotone Interpolation (`PchipInterpolator`)**
  * [The Continuity of Splines](https://www.youtube.com/watch?v=jvPPXbo87ds) — *Freya Holmér* (~1.9M views, 1:13:50) — visual deep dive into $C^1$ cubic Hermite splines (the curve family used by Fritsch–Carlson PCHIP).
  * [Cubic Spline Interpolation Theory | Numerical Methods](https://www.youtube.com/watch?v=pBtqaK0PzrA) — *StudySession* (~106K views, 6:42)
* **Yeo–Johnson & Box–Cox Power Transforms (`normalizer="yeo-johnson"`, `PowerTransformer`)**
  * [Power Transformer | Box-Cox Transform | Yeo-Johnson Transform](https://www.youtube.com/watch?v=lV_Z4HbNAx0) — *CampusX* (~162K views, 21:28)

## Phase 4 & Legacy Mode — KS Test & Derivative-Free Optimizers

* **Kolmogorov–Smirnov Goodness-of-Fit Test (`ks_normal_statistic`, `kstest`)**
  * [10: Kolmogorov-Smirnov test](https://www.youtube.com/watch?v=ZO2RmSkXK3c) — *Matthew E. Clapham* (~258K views, 4:33)
  * [The Kolmogorov-Smirnov Goodness-of-fit Test](https://www.youtube.com/watch?v=e5zqHxb9un4) — *Study Force* (~71K views, 8:06)
* **Legacy `"ks"` Solvers: Differential Evolution & Nelder–Mead**
  * [Stats 102A Lesson 8-2: Nelder-Mead Method / Algorithm](https://www.youtube.com/watch?v=vOYlVvT3W80) — *Miles Chen (UCLA)* (~35K views, 23:32)
  * [Working Example of Differential Evolution (DE) Algorithm](https://www.youtube.com/watch?v=xQT5YjxgiZE) — *Soft Computing Research Society* (~31K views, 30:13)
