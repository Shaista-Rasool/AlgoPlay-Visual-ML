# ⚡ AlgoPlay — Interactive Visual Machine Learning Playground

**AlgoPlay** transforms core Machine Learning algorithms from static formulas into live, intuitive, interactive geometry. Instead of walls of dense theory, students place custom data points, upload CSV datasets, watch models think step-by-step, battle competing algorithms head-to-head, and master concepts through an adaptive quiz tutor.

---

## 🌟 Key Features

### 1. 🌌 3D Holographic Vibe & Live Point Sandboxes
- **3D Holographic Centerpiece:** Frameless spinning CSS 3D gyroscope (`preserve-3d` orbital rings + glowing energy core) floating directly over an animated 3D perspective cyber-grid horizon.
- **3D Animated Cyber Environment:** Smooth CSS 3D perspective horizon grid, twinkling starfield, and floating aurora backdrop across every screen.
- **Custom Point Sandboxes:** Drop $(X, Y)$ points, inject outliers, or upload any custom `.csv` file and watch lines, margins, and clusters update instantaneously.

### 2. 🌲 Animated Decision Tree Studio (Classification & Regression)
- **Smart Auto-Detection:** Inspects your dataset or uploaded CSV target column and automatically selects **Classification Tree** or **Regression Tree** (with manual override).
- **Root Node Split Competition:** Visualizes initial impurity (Gini / Entropy / MSE / MAE) and ranks candidate splits by Information Gain / Error Reduction.
- **Animated Node-by-Node Growth:** Press **`▶ Play Growth`** (or use the **`⬅️ Previous Node`** / **`Next Node ➡️`** stepper) to watch tree nodes expand while dashed partition cuts slice the data space live.
- **Live Overfitting & Underfitting Doctor:** Plots Train vs. Validation complexity curves across depths `1–7`, explains why underfitting/overfitting happens, and provides **1-click pruning/depth fixes** (`max_depth`, `min_samples_leaf`, `ccp_alpha`).

### 3. 📚 Studied Models Included
- 📈 **Linear Regression** — Physical squared error boxes ($e_i^2$), outlier sensitivity sandbox, Polynomial degrees 2–3, and rotatable **3D Cost Valley**.
- 📊 **Logistic Regression** — 1D Sigmoid probability S-curve, interactive decision threshold slider (`0.10–0.90`), and 2D linear boundary.
- 🌲 **Decision Tree** — Dual-mode Classification & Regression with animated node growth and overfitting diagnostics.
- 📍 **k-Nearest Neighbors (KNN)** — Movable red-star test probe, expanding distance ripple circles, and neighbor vote tallying.
- ⚡ **Support Vector Machine (SVM)** — Maximum margin ribbon, highlighted Support Vectors, Linear / Polynomial / RBF kernels, Soft Margin $C$ tuning, and an interactive **3D Kernel Trick Visualizer** ($Z = X_1^2 + X_2^2$).
- 🎲 **Naive Bayes** — Gaussian likelihood bell curves $P(X \mid \text{Class})$ and Bayesian decision regions.
- 🎯 **k-Means Clustering** — Iteration step scrubber showing centroid gravitation paths across Lloyd's algorithm.
- 🔍 **DBSCAN** — Density radius $\epsilon$ and `min_samples` controls separating Core, Border, and Noise (`-1`) outliers.

### 4. ⚔️ Model Battle Arena & 🔍 Algorithm X-Ray
- **Model Battle Arena:** Benchmarks multiple classifiers or regressors head-to-head on identical train/test splits with an Arena Champion spotlight, generalization gap metrics, and grouped comparison bar charts.
- **Algorithm X-Ray:** Exposes step-by-step math tables (distance formulas, Gini impurity calculations, centroid mean updates, and OLS closed-form derivations).

### 5. 🏆 Topic-Based Quiz Arena & Concept Tutor
- **6 Focused Topics (10 Questions Each — 60 Total):**
  1. Linear Regression & Gradient Descent
  2. Decision Trees, Entropy & Pruning
  3. Classification (KNN, Logistic Regression, SVM, Naive Bayes)
  4. Unsupervised Clustering (k-Means & DBSCAN)
  5. Model Evaluation, Metrics & Preprocessing
  6. Full Course Mega Mix
- **Misconception Remediation:** After grading, every wrong answer shows *specifically why your chosen option was wrong*, a plain-English concept breakdown, and a **1-click shortcut** to test that concept visually in the corresponding studio. Persistent score tracking via local SQLite (`utils/db.py`).

---

## 📁 Project Structure

```text
├── server.py                      # High-speed Flask REST API & SPA backend (Recommended!)
├── templates/index.html           # 3D holographic single-page app interface
├── static/                        # Cyber-grid CSS animations & Plotly.js client controller
├── app.py                         # Legacy Streamlit entrypoint
├── requirements.txt               # Python dependencies
├── .streamlit/
│   └── config.toml                # Dark theme & custom navigation config
├── algorithms/
│   ├── classification.py          # Logistic Regression, KNN, Decision Tree, RF, SVM, Naive Bayes
│   ├── regression.py              # Linear, Polynomial, Decision Tree & RF Regressors
│   ├── clustering.py              # k-Means (stepwise) & DBSCAN
│   ├── tree_step_engine.py        # Root candidate ranking, BFS step extraction & fit doctor
│   └── educational_steps.py       # Step-by-step arithmetic engines for Algorithm X-Ray
├── preprocessing/
│   ├── data_loader.py             # Built-in datasets, synthetic generators & safe CSV parser
│   └── transformers.py            # Leak-free train/test split & scaling pipelines
├── utils/
│   ├── helpers.py                 # 3D animated CSS theme, hero headers & beginner step guides
│   ├── quiz_bank.py               # 6 topics × 10 conceptual questions with remediation
│   ├── metrics.py                 # Classification, regression & clustering evaluation metrics
│   ├── validation.py              # Safe input & dataset validation
│   └── db.py                      # SQLite quiz history persistence
├── views/
│   ├── home.py                    # 3D interactive canvas hero & minimalist launcher
│   ├── regression_lab.py          # Linear/Polynomial Regression studio & point sandbox
│   ├── decision_tree_view.py      # Animated Decision Tree studio & Overfitting Doctor
│   ├── classification_lab.py      # KNN, Logistic Regression, SVM & Naive Bayes studios
│   ├── clustering_lab.py          # k-Means stepper & DBSCAN noise explorer
│   ├── battle_arena.py            # Head-to-head model leaderboard & chart
│   ├── challenge_mode.py          # 10-question topic quiz & concept tutor
│   └── algorithm_xray.py          # Transparent step-by-step calculation tables
├── visualization/
│   ├── regression_plots.py        # OLS squared boxes, 3D surface & cost valley
│   ├── classification_plots.py    # Boundaries, KNN ripples, Sigmoid, 3D SVM Kernel & Gaussians
│   ├── tree_plots.py              # Animated tree builder, root split battle & complexity curve
│   ├── clustering_plots.py        # Centroid trajectories & DBSCAN core/border/noise plots
│   └── evaluation_plots.py        # Battle Arena bars, Confusion Matrix, ROC & generalization curves
└── tests/                         # Comprehensive unit test suite (22 tests)
```

---

## 🚀 Setup & Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the high-speed Flask application (Recommended):**
   ```bash
   python server.py
   ```
   Open **`http://127.0.0.1:5000`** in your browser.

   *(Optional legacy Streamlit UI: `streamlit run app.py`)*

---

## 🧪 Running Unit Tests

Verify all algorithmic engines, preprocessing pipelines, animated tree logic, quiz bank integrity, and Flask API endpoints:
```bash
python -m unittest discover tests -v
```
