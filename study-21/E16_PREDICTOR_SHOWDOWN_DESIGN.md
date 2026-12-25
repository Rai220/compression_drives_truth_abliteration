# E16 Pre-Registered Design — Blind Pre-Edit Predictor Showdown & Cross-Editor Evaluation (`Pythia-410M`)

- **Base Checkpoint & Active Subspace:** `EleutherAI/pythia-410m` (`step143000`, SHA-256 `786bd9bcde112a970e1614807cbb23999482de65fc05c3e0795198719b5e1543`), world installation via rank-16 adapters merged into layers `18..23` (336 steps, exact `S8-4` loop). Active edit parameter space $\Theta_{\mathrm{edit}}$: `mlp.dense_4h_to_h.weight` across layers `18..23` ($6 \times 1024 \times 4096 = 25{,}165{,}824$ scalars).
- **World Stratification (`dev`: `211001..211004` = 8 models; `main`: `211101..211136` = 36 paired `L/X` worlds = 72 models):**
  - Tier 0 (`m_swap = 0`, `211101..211112`, 24 models): Unmodified `S8-4` full block coupling.
  - Tier 1 (`m_swap = 2`, `211113..211124`, 24 models): 2 balanced $0 \leftrightarrow 1$ non-target entity swaps per coupled column; preserves exact 50/50 column marginals, identical target row $e = 0$, and exact column-permutation symmetry `X = L[:, [0,3,4,1,2,5,6]]`.
  - Tier 2 (`m_swap = 4`, `211125..211136`, 24 models): 4 balanced non-target swaps per coupled column, inducing frequent empirical winner inversions between equal-cardinality triples $P = \{0,1,2\}$ and $Q = \{0,3,4\}$.
- **Pre-Edit Gram Matrix & Intrinsic Feature Extraction (Locked Before Editing):**
  - Non-target column Fisher diagonal $F_c = \frac{1}{15}\sum_{e=1}^{15} \|\nabla_{w_{:,c}} \mathcal{L}_e\|_2^2$, stabilized as $\tilde{F}_c = F_c + 0.01\bar{F} + 10^{-18}$.
  - Flip-directed mean training logit margin for attribute $r \in \{0,\dots,6\}$: $m_r(\theta_0) = \frac{1}{4}\sum_{t=1}^4 [\ell_{r,t}(\text{opp}_r) - \ell_{r,t}(\text{old}_r)]$ (negative when base answer is correct; required boundary margin $\Delta_r = \max(-m_r(\theta_0), 0.25)$).
  - Exact Fisher-whitened Jacobian $\tilde{j}_r = \tilde{F}^{-1/2}\nabla_{\Theta_{\mathrm{edit}}} m_r(\theta_0)$, raw Gram $H_{\mathrm{raw}} = \tilde{J}\tilde{J}^\top \in \mathbb{R}^{7\times 7}$, and row-normalized cosine Gram $H_{\mathrm{unit}} = G G^\top$ with $g_r = \tilde{j}_r / \|\tilde{j}_r\|_2$.
  - Intrinsic pre-edit features (`Soker, Tutek & Belinkov, COLM 2025`): `L24` target flip log-probability, base entropy, and mid-layer logit-lens (`final_layer_norm` + `embed_out`) target flip log-probabilities and margins at layers `L12` and `L18`.
- **Pre-Registered Competing Predictors (Predicting Cheaper of $P=\{0,1,2\}$ vs. $Q=\{0,3,4\}$):**
  1. `C_unit` (primary inverse-Gram quadratic cost): $z_S^\top (H_{\mathrm{unit}} + 10^{-4}I)^{-1} z_S$ (smaller is cheaper).
  2. `C_margin` (threshold-rescaled inverse-Gram cost): $(\Delta \odot z_S)^\top (H_{\mathrm{raw}} + 10^{-4}\bar{d}I)^{-1} (\Delta \odot z_S)$ where $\bar{d} = \frac{1}{7}\mathrm{tr}(H_{\mathrm{raw}})$ (smaller is cheaper).
  3. `R_contrast` (target-vs.-preserved contrast): $t_S^\top H_{\mathrm{unit}} t_S$ with $t_S = 2z_S - \mathbf{1}$ (larger is cheaper).
  4. `within_cos` (within-target cosine sum): $z_S^\top H_{\mathrm{unit}} z_S$ (larger is cheaper).
  5. `diagonal` (off-diagonal-blind norm baseline): $\sum_{i \in S} (H_{\mathrm{raw}})_{ii}^{-1}$ (smaller is cheaper).
  6. `soker_intrinsic` (COLM 2025 intrinsic baseline): $\frac{1}{3}\sum_{i \in S}[\log p_{L24}(\text{opp}_i) + \log p_{L18,\mathrm{lens}}(\text{opp}_i)]$ (larger is cheaper).
  7. `known_block` (privileged generator indicator*): prefers $P$ in `L` and $Q$ in `X`.
- **Two Distinct Editors on Budget Grid $K \in \{1, 2, 4, 8, 16, 32\}$:**
  - `fisher_col`: `S8-4` Fisher-selected MLP column Adam editor (`lr = 0.018`, steps `{12,20,28,36,48}` selected on `dev`, evaluated once on `test`).
  - `memit_kv`: Closed-form covariance-regularized MEMIT linear associative key-value update on `dense_4h_to_h` layers `18..23`, truncated to rank $K \in \{1,2,4,8,16,32\}$ via SVD with gain $\alpha \in \{0.5, 1.0, 1.5, 2.5, 4.0\}$ selected exclusively on `dev` and evaluated once on `test`.
- **Primary Endpoints:** (1) `dev`-selected first passing $K$ scored on `test` (with explicit two-failure / one-pass / two-pass breakdown and greedy multi-token generation check); (2) predictor accuracy (0.5 credit on outcome ties) and paired head-to-head gain of `C_unit` / `C_margin` over `R_contrast`, `diagonal`, `soker_intrinsic`, and `known_block` across the full 72-model sample and pre-defined predictor-disagreement subsets.
