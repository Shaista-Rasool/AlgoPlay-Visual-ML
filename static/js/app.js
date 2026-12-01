/* AlgoPlay Fast Client SPA — Instant 0ms Navigation + Sub-20ms Plotly.react Updates */

const state = {
  route: "home",
  regPoints: [
    [1.0, 2.2],
    [2.0, 4.1],
    [3.0, 5.8],
    [4.0, 8.3],
    [5.0, 9.7],
    [6.0, 12.4],
    [7.0, 13.8],
  ],
  regCsvText: null,
  clfAlgo: "knn",
  clfPoints: [
    [-2.2, -1.4, 0], [-1.8, -0.8, 0], [-1.5, -1.9, 0], [-0.9, -1.2, 0], [-1.2, 0.2, 0], [-2.5, -0.4, 0],
    [1.6, 1.4, 1], [2.1, 0.9, 1], [1.2, 2.0, 1], [2.4, 1.8, 1], [0.9, 1.3, 1], [1.9, 2.3, 1],
  ],
  clfCsvText: null,
  dtPointsClf: [
    [-2.0, -1.5, 0], [-1.5, -1.0, 0], [-1.8, 0.4, 0], [-0.9, -0.8, 0], [-1.2, -2.0, 0],
    [1.5, 1.2, 1], [2.0, 0.8, 1], [1.1, 1.9, 1], [2.3, 1.6, 1], [0.8, 1.4, 1],
  ],
  dtPointsReg: [
    [1.0, 1.8], [2.0, 2.2], [3.0, 4.5], [4.0, 4.8], [5.0, 8.1],
    [6.0, 8.4], [7.0, 11.2], [8.0, 11.9],
  ],
  dtCsvText: null,
  dtStepFigures: [],
  dtStepNarrations: [],
  dtCurrentStep: 0,
  dtPlayTimer: null,
  clAlgo: "kmeans",
  clPoints: [
    [-2.0, -2.0], [-1.5, -2.4], [-2.2, -1.6], [-1.2, -1.8],
    [2.0, 2.0], [2.4, 1.6], [1.7, 2.3], [2.6, 2.4],
    [0.0, 0.2], [0.4, -0.3], [-0.3, 0.5], [0.2, 0.6],
  ],
  clCsvText: null,
  kmFigures: [],
  kmMeta: [],
  kmCurrentStep: 0,
  kmPlayTimer: null,
  activeQuizTopic: null,
  activeQuestions: [],
  activeXray: "knn",
  clfWizardStep: 1,
  regWizardStep: 1,
  arenaCsvText: null,
  arenaCsvName: null,
};

/* ==================== THEME ENGINE ==================== */
function getTheme() {
  try {
    return localStorage.getItem("algoplay-theme") || "zinc";
  } catch (e) {
    return "zinc";
  }
}

function applyTheme(themeName) {
  document.documentElement.setAttribute("data-theme", themeName);
  try {
    localStorage.setItem("algoplay-theme", themeName);
  } catch (e) {}

  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) {
    meta.content = themeName === "hybrid" ? "light" : "dark";
  }

  document.querySelectorAll(".theme-select").forEach((sel) => {
    sel.value = themeName;
  });

  // Re-render currently active plots so backgrounds adapt seamlessly
  if (state.route === "regression" && state.regWizardStep === 3) loadRegression();
  else if (["logistic", "knn", "svm", "naive-bayes"].includes(state.route) && state.clfWizardStep === 3) loadClassification();
  else if (state.route === "decision-tree") loadDecisionTree();
  else if (["kmeans", "dbscan"].includes(state.route)) loadClustering();
}

/* ==================== CONCEPT EXPLAINERS & VOICE NARRATOR ==================== */
const CONCEPT_EXPLAINERS = {
  logistic: {
    heading: "What is Logistic Regression?",
    subtitle: "Predicts probabilities of categories (0% to 100%) using an S-shaped Sigmoid activation curve.",
    explanation: `
      <p>Imagine predicting whether a student will <strong>Pass (Class 1)</strong> or <strong>Fail (Class 0)</strong> based on study hours.</p>
      <p>A straight line could predict impossible numbers like <code>-30%</code> for 0 hours or <code>+180%</code> for 12 hours.</p>
      <p>Instead, Logistic Regression uses the <strong>Sigmoid function</strong>:
        <code>σ(z) = 1 / (1 + e<sup>−z</sup>)</code>.
        This squashes any real-valued number into a true probability strictly between <strong>0.0 (0%)</strong> and <strong>1.0 (100%)</strong>.
      </p>
    `,
    points: [
      "<strong>Threshold (Cutoff):</strong> By default at 0.50. Points with probability ≥ 50% are predicted as Class 1.",
      "<strong>Decision Boundary:</strong> The geometric line or curve where P(Y=1|X) = 0.50 separates the two classes.",
      "<strong>Regularization C:</strong> Controls boundary flexibility to avoid overfitting to random noise."
    ],
    speech: "Welcome to Logistic Regression! Unlike linear regression which predicts an endless number, logistic regression predicts probability between 0 and 100 percent. It squashes any input through an S-shaped sigmoid curve. If probability is above the threshold, usually 50 percent, it predicts Class 1; otherwise, Class 0. Click Next to choose or drop your data points!",
    svg: `
      <svg viewBox="0 0 400 220" class="micro-svg">
        <line x1="40" y1="20" x2="40" y2="190" stroke="#3f3f46" stroke-width="2"/>
        <line x1="40" y1="190" x2="380" y2="190" stroke="#3f3f46" stroke-width="2"/>
        <text x="10" y="30" fill="#a1a1aa" font-size="12">1.0 (100%)</text>
        <text x="10" y="110" fill="#38bdf8" font-size="12">0.5 (50%)</text>
        <text x="10" y="195" fill="#a1a1aa" font-size="12">0.0 (0%)</text>
        <line x1="40" y1="105" x2="380" y2="105" stroke="#38bdf8" stroke-dasharray="4,4" stroke-width="1.5"/>
        <path d="M 40,185 C 140,185 160,180 200,105 C 240,30 260,25 380,25" fill="none" stroke="#10b981" stroke-width="3.5" class="sigmoid-path-anim"/>
        <circle cx="100" cy="182" r="5" fill="#38bdf8"/>
        <circle cx="150" cy="172" r="5" fill="#38bdf8"/>
        <circle cx="200" cy="105" r="7" fill="#facc15" stroke="#ffffff" stroke-width="2"/>
        <circle cx="250" cy="38" r="5" fill="#f43f5e"/>
        <circle cx="320" cy="27" r="5" fill="#f43f5e"/>
      </svg>
    `
  },
  knn: {
    heading: "What is k-Nearest Neighbors (KNN)?",
    subtitle: "Classifies query probe points by asking the K closest data points to vote on the class.",
    explanation: `
      <p>k-Nearest Neighbors (KNN) is an intuitive, memory-based algorithm with <strong>zero training phase</strong>.</p>
      <p>When a new query probe point is evaluated, KNN measures the distance (Euclidean or Manhattan) to every known sample in the dataset.</p>
      <p>It selects the <strong>K nearest neighbors</strong> and takes a majority vote. Whichever category has the most votes wins!</p>
    `,
    points: [
      "<strong>Parameter K:</strong> Number of neighbors. A small K (e.g. 1) is sensitive to noise; a larger K forms smoother boundaries.",
      "<strong>Distance Metrics:</strong> Euclidean measures straight line distance; Manhattan measures grid-like city distance.",
      "<strong>Non-parametric:</strong> Makes no assumptions about the shape of the underlying data distribution."
    ],
    speech: "k-Nearest Neighbors is a simple and powerful memory-based algorithm. When a new probe point arrives, it finds its K nearest neighbors in space. Whichever class has the most votes wins. Click Next to choose your data points!",
    svg: `
      <svg viewBox="0 0 400 220" class="micro-svg">
        <circle cx="200" cy="110" r="70" fill="rgba(56, 189, 248, 0.1)" stroke="#38bdf8" stroke-dasharray="4,4" stroke-width="2"/>
        <polygon points="200,95 204,106 215,106 206,113 210,124 200,117 190,124 194,113 185,106 196,106" fill="#facc15" stroke="#ffffff" stroke-width="1.5"/>
        <circle cx="160" cy="90" r="6" fill="#38bdf8"/>
        <circle cx="170" cy="140" r="6" fill="#38bdf8"/>
        <circle cx="240" cy="100" r="6" fill="#f43f5e"/>
        <circle cx="80" cy="60" r="5" fill="#38bdf8"/>
        <circle cx="320" cy="160" r="5" fill="#f43f5e"/>
      </svg>
    `
  },
  svm: {
    heading: "What is Support Vector Machine (SVM)?",
    subtitle: "Finds the widest possible margin separating two classes, anchored by critical Support Vectors.",
    explanation: `
      <p>Instead of just finding any dividing line, Support Vector Machines (SVM) look for the line (or hyperplane) with the <strong>maximum safety margin</strong>.</p>
      <p>The margin is the distance between the decision boundary and the closest data points of each class.</p>
      <p>These closest critical points are called <strong>Support Vectors</strong>. If points far from the boundary move, the boundary does not change at all!</p>
    `,
    points: [
      "<strong>Maximum Margin:</strong> Maximizing the street width minimizes generalization error on future test points.",
      "<strong>Kernel Trick:</strong> When data cannot be separated by a straight line, kernels (RBF, Polynomial) project data into higher dimensions.",
      "<strong>Parameter C:</strong> Penalty for misclassification. High C demands strict margin separation; low C allows soft margins."
    ],
    speech: "Support Vector Machines find the widest possible safety street between two classes. The points directly on the street edge are called support vectors. Click Next to test different kernels!",
    svg: `
      <svg viewBox="0 0 400 220" class="micro-svg">
        <line x1="80" y1="20" x2="320" y2="200" stroke="#f4f4f5" stroke-width="3"/>
        <line x1="50" y1="40" x2="290" y2="220" stroke="#38bdf8" stroke-dasharray="4,4" stroke-width="1.5"/>
        <line x1="110" y1="0" x2="350" y2="180" stroke="#f43f5e" stroke-dasharray="4,4" stroke-width="1.5"/>
        <circle cx="130" cy="100" r="7" fill="#38bdf8" stroke="#ffffff" stroke-width="2"/>
        <circle cx="270" cy="120" r="7" fill="#f43f5e" stroke="#ffffff" stroke-width="2"/>
        <circle cx="80" cy="130" r="5" fill="#38bdf8"/>
        <circle cx="310" cy="90" r="5" fill="#f43f5e"/>
      </svg>
    `
  },
  naive_bayes: {
    heading: "What is Gaussian Naive Bayes?",
    subtitle: "Calculates class probabilities using Bayes theorem assuming each feature follows a Gaussian curve.",
    explanation: `
      <p>Naive Bayes uses the foundation of probability: <strong>Bayes' Theorem</strong>.</p>
      <p>It calculates how likely a feature value is inside each class by fitting a <strong>Gaussian bell curve</strong> (mean <code>μ</code> and variance <code>σ²</code>).</p>
      <p>It is called 'Naive' because it assumes each feature acts independently of the others, which makes training lightning fast!</p>
    `,
    points: [
      "<strong>Bayes' Theorem:</strong> <code>P(Class|X) = [P(X|Class) · P(Class)] / P(X)</code>.",
      "<strong>Bell Curves:</strong> Each feature gets a mean center and standard deviation width per class.",
      "<strong>Ultra-Fast:</strong> Requires only a single pass over the training data to calculate means and variances."
    ],
    speech: "Gaussian Naive Bayes calculates how likely features are inside each class using Gaussian bell curves. It is fast, lightweight, and effective for high-dimensional classification. Click Next to explore!",
    svg: `
      <svg viewBox="0 0 400 220" class="micro-svg">
        <path d="M 40,190 C 110,190 120,40 160,40 C 200,40 210,190 280,190" fill="rgba(56, 189, 248, 0.2)" stroke="#38bdf8" stroke-width="2"/>
        <path d="M 120,190 C 190,190 200,40 240,40 C 280,40 290,190 360,190" fill="rgba(244, 63, 94, 0.2)" stroke="#f43f5e" stroke-width="2"/>
        <line x1="200" y1="20" x2="200" y2="190" stroke="#facc15" stroke-dasharray="3,3" stroke-width="1.5"/>
        <text x="180" y="15" fill="#facc15" font-size="11">Crossover</text>
      </svg>
    `
  }
};

let currentSpeechUtter = null;

function speakConcept(text, playBtn, pauseBtn, stopBtn) {
  if (!("speechSynthesis" in window)) {
    alert("Speech synthesis is not supported in this browser.");
    return;
  }

  if (window.speechSynthesis.paused) {
    window.speechSynthesis.resume();
    if (playBtn) playBtn.textContent = "🔊 Speaking...";
    return;
  }

  if (window.speechSynthesis.speaking) {
    window.speechSynthesis.cancel();
  }

  const cleanText = text.replace(/<[^>]*>/g, "").replace(/\$\$[^\$]*\$\$/g, "").replace(/\\\([^\)]*\\\)/g, "");
  const utter = new SpeechSynthesisUtterance(cleanText);
  utter.rate = 0.95;
  utter.pitch = 1.0;

  utter.onstart = () => {
    if (playBtn) {
      playBtn.classList.add("speaking");
      playBtn.textContent = "🔊 Speaking...";
    }
    if (pauseBtn) { pauseBtn.hidden = false; pauseBtn.textContent = "⏸ Pause"; }
    if (stopBtn) stopBtn.hidden = false;
  };

  utter.onend = utter.onerror = () => {
    if (playBtn) {
      playBtn.classList.remove("speaking");
      playBtn.textContent = "🔊 Listen Voice Explanation";
    }
    if (pauseBtn) pauseBtn.hidden = true;
    if (stopBtn) stopBtn.hidden = true;
    currentSpeechUtter = null;
  };

  currentSpeechUtter = utter;
  window.speechSynthesis.speak(utter);
}

function pauseConceptSpeech(playBtn, pauseBtn) {
  if (!("speechSynthesis" in window)) return;
  if (window.speechSynthesis.speaking && !window.speechSynthesis.paused) {
    window.speechSynthesis.pause();
    if (pauseBtn) pauseBtn.textContent = "▶ Resume";
    if (playBtn) playBtn.textContent = "⏸ Paused";
  } else if (window.speechSynthesis.paused) {
    window.speechSynthesis.resume();
    if (pauseBtn) pauseBtn.textContent = "⏸ Pause";
    if (playBtn) playBtn.textContent = "🔊 Speaking...";
  }
}

function stopConceptSpeech(playBtn, pauseBtn, stopBtn) {
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  if (playBtn) {
    playBtn.classList.remove("speaking");
    playBtn.textContent = "🔊 Listen Voice Explanation";
  }
  if (pauseBtn) pauseBtn.hidden = true;
  if (stopBtn) stopBtn.hidden = true;
  currentSpeechUtter = null;
}

const CLF_META = {
  knn: {
    title: "📍 k-Nearest Neighbors (KNN)",
    subtitle: "Classifies query probes by plurality voting among the K nearest training samples.",
    guide: [
      "Every training sample maintains its exact coordinate position in the feature space.",
      "The query probe evaluates distances to find the K nearest neighbors under the selected metric.",
      "The majority class among those K neighbors determines the predicted class label.",
    ],
  },
  logistic: {
    title: "📊 Logistic Regression & Sigmoid Curve",
    subtitle: "Computes class probability through the logistic sigmoid curve with threshold tuning.",
    guide: [
      "Maps linear combinations z = w·x + b to [0, 1] posterior probabilities via σ(z) = 1 / (1 + e^-z).",
      "The decision threshold sets the probability cutoff separating Class 0 from Class 1.",
      "Regularization parameter C balances empirical loss minimization against model complexity.",
    ],
  },
  svm: {
    title: "⚡ Support Vector Machine (SVM)",
    subtitle: "Maximizes geometric margin separation between classes using support vectors and kernel projections.",
    guide: [
      "Identifies the optimal hyperplane maximizing margin distance to the nearest training points (Support Vectors).",
      "Only the critical boundary points dictate the exact position and orientation of the margin.",
      "Non-linear kernels (RBF, Polynomial) map non-separable 2D features into higher-dimensional linear spaces.",
    ],
  },
  naive_bayes: {
    title: "🎲 Gaussian Naive Bayes",
    subtitle: "Models class-conditional feature distributions assuming conditional independence.",
    guide: [
      "Calculates mean μ and variance σ² for each feature independently within each class.",
      "Evaluates Gaussian probability density curves to determine feature likelihood given each class.",
      "Applies Bayes theorem to assign the sample to the class with maximum posterior probability.",
    ],
  },
};

const CL_META = {
  kmeans: {
    title: "🎯 k-Means Clustering",
    subtitle: "Iterative expectation-maximization algorithm partitioning samples into K clusters.",
    guide: [
      "Step 0: Initializes K cluster centroids across the feature domain.",
      "Assignment Step: Assigns each data point to its closest centroid based on Euclidean distance.",
      "Update Step: Shifts each centroid to the geometric mean coordinate of its assigned points until convergence.",
    ],
  },
  dbscan: {
    title: "🔍 DBSCAN Density Clustering",
    subtitle: "Discovers clusters of arbitrary geometry and isolates sparse noise outliers based on neighborhood density.",
    guide: [
      "Core points have at least Min-Samples neighbors within search radius ε.",
      "Border points touch the density radius of a core point but have fewer neighbors.",
      "Points residing in sparse, low-density regions are isolated and labeled as Noise outliers.",
    ],
  },
};

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}

function renderPlot(divId, figObj) {
  const el = document.getElementById(divId);
  if (!el || !figObj) return;
  const currentTheme = getTheme();
  const isLight = currentTheme === "hybrid";

  const layout = Object.assign({}, figObj.layout || {});
  layout.paper_bgcolor = isLight ? "#ffffff" : (layout.paper_bgcolor || "#18181b");
  layout.plot_bgcolor = isLight ? "#f8fafc" : (layout.plot_bgcolor || "#121214");
  layout.margin = Object.assign({ l: 40, r: 25, t: 35, b: 40 }, layout.margin || {});
  layout.font = Object.assign({
    family: "-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Inter, sans-serif",
    color: isLight ? "#475569" : "#a1a1aa"
  }, layout.font || {});

  Plotly.react(el, figObj.data || [], layout, { responsive: true, displaylogo: false });
  if (figObj.frames && figObj.frames.length) {
    Plotly.addFrames(el, figObj.frames);
  }
}

function renderChips(containerId, chips) {
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = chips
    .map(([label, val]) => `<div class="metric-chip">${label}<strong>${val}</strong></div>`)
    .join("");
}

function renderDataTable(containerId, rows) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!rows || !rows.length) {
    el.innerHTML = "<p style='padding:0.8rem;color:#94a3b8'>No rows available.</p>";
    return;
  }
  const cols = Object.keys(rows[0]);
  el.innerHTML = `
    <table class="data-table">
      <thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
      <tbody>
        ${rows
          .map(
            (r) =>
              `<tr>${cols
                .map((c) => `<td>${r[c] === null || r[c] === undefined ? "" : r[c]}</td>`)
                .join("")}</tr>`
          )
          .join("")}
      </tbody>
    </table>`;
}

/* ==================== MODERN ANIMATIONS & CANVAS CLICK ENGINE ==================== */
function createPointPing(container, px, py) {
  const ping = document.createElement("span");
  ping.className = "point-ping";
  ping.style.left = `${px}px`;
  ping.style.top = `${py}px`;
  container.style.position = "relative";
  container.appendChild(ping);
  setTimeout(() => ping.remove(), 600);
}

function attachCanvasCoordinateClick(divId, onPointAdded) {
  const el = document.getElementById(divId);
  if (!el || el.dataset.coordClickBound) return;
  el.dataset.coordClickBound = "1";

  el.addEventListener("click", (evt) => {
    if (evt.button !== 0) return;
    if (evt.target.closest(".modebar-container") || evt.target.closest(".legend")) return;

    const fl = el._fullLayout;
    if (!fl) return;
    const xa = fl.xaxis;
    const ya = fl.yaxis;
    if (!xa || !ya || !xa.range || !ya.range) return;

    const rect = el.getBoundingClientRect();
    const relX = evt.clientX - rect.left;
    const relY = evt.clientY - rect.top;

    const plotLeft = xa._offset || 0;
    const plotTop = ya._offset || 0;
    const plotWidth = xa._length || 0;
    const plotHeight = ya._length || 0;

    if (
      relX >= plotLeft &&
      relX <= plotLeft + plotWidth &&
      relY >= plotTop &&
      relY <= plotTop + plotHeight
    ) {
      let dataX, dataY;
      if (typeof xa.p2c === "function") {
        dataX = xa.p2c(relX - plotLeft);
      } else {
        const fracX = (relX - plotLeft) / plotWidth;
        dataX = xa.range[0] + fracX * (xa.range[1] - xa.range[0]);
      }

      if (typeof ya.p2c === "function") {
        dataY = ya.p2c(relY - plotTop);
      } else {
        const fracY = (plotTop + plotHeight - relY) / plotHeight;
        dataY = ya.range[0] + fracY * (ya.range[1] - ya.range[0]);
      }

      createPointPing(el, relX, relY);
      onPointAdded(Number(dataX.toFixed(2)), Number(dataY.toFixed(2)));
    }
  });
}

function launchConfetti(durationMs = 2400) {
  const canvas = document.getElementById("confetti-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;

  const colors = ["#38bdf8", "#34d399", "#a78bfa", "#f43f5e", "#f59e0b", "#ffffff"];
  const pieces = Array.from({ length: 70 }, () => ({
    x: Math.random() * canvas.width,
    y: Math.random() * canvas.height * 0.45,
    w: Math.random() * 8 + 4,
    h: Math.random() * 6 + 3,
    vx: (Math.random() - 0.5) * 6,
    vy: Math.random() * 4 + 2,
    color: colors[Math.floor(Math.random() * colors.length)],
    rot: Math.random() * 360,
    vrot: (Math.random() - 0.5) * 12,
    opacity: 1,
  }));

  const start = performance.now();
  function render(now) {
    const elapsed = now - start;
    if (elapsed > durationMs) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const p of pieces) {
      p.x += p.vx;
      p.y += p.vy;
      p.rot += p.vrot;
      p.opacity = Math.max(0, 1 - elapsed / durationMs);
      ctx.save();
      ctx.translate(p.x, p.y);
      ctx.rotate((p.rot * Math.PI) / 180);
      ctx.fillStyle = p.color;
      ctx.globalAlpha = p.opacity;
      ctx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
      ctx.restore();
    }
    requestAnimationFrame(render);
  }
  requestAnimationFrame(render);
}

function applySiblingIndexToElementList(containerSelector, itemSelector) {
  if (window.CSS && CSS.supports && CSS.supports("animation-delay: calc(sibling-index() * 0.1s)")) {
    return;
  }
  document.querySelectorAll(containerSelector).forEach((container) => {
    const items = container.querySelectorAll(itemSelector);
    items.forEach((el, idx) => {
      el.style.setProperty("--sibling-index", String(idx + 1));
    });
  });
}

/* ==================== CLIENT-SIDE NAVIGATION (0ms SWITCH) ==================== */
function stopAutoTimers() {
  if (state.dtPlayTimer) {
    clearInterval(state.dtPlayTimer);
    state.dtPlayTimer = null;
  }
  if (state.kmPlayTimer) {
    clearInterval(state.kmPlayTimer);
    state.kmPlayTimer = null;
  }
}

function navigateTo(route) {
  stopAutoTimers();
  stopConceptSpeech(
    document.getElementById("clf-voice-play-btn"),
    document.getElementById("clf-voice-pause-btn"),
    document.getElementById("clf-voice-stop-btn")
  );
  stopConceptSpeech(
    document.getElementById("reg-voice-play-btn"),
    document.getElementById("reg-voice-pause-btn"),
    document.getElementById("reg-voice-stop-btn")
  );
  state.route = route;

  // Map routes to shared HTML views cleanly
  let viewId = `view-${route}`;
  if (["logistic", "knn", "svm", "naive-bayes"].includes(route)) {
    viewId = "view-classification";
    state.clfAlgo = route === "naive-bayes" ? "naive_bayes" : route;
  } else if (["kmeans", "dbscan"].includes(route)) {
    viewId = "view-clustering";
    state.clAlgo = route;
  }

  document.querySelectorAll(".view-section").forEach((sec) => {
    sec.hidden = sec.id !== viewId;
  });

  document.querySelectorAll(".nav-link").forEach((btn) => {
    if (btn.dataset.route === route) {
      btn.setAttribute("aria-current", "page");
    } else {
      btn.removeAttribute("aria-current");
    }
  });

  // Close mobile drawer after selecting
  const sidebar = document.getElementById("sidebar-nav");
  const toggle = document.getElementById("menu-toggle");
  sidebar?.classList.remove("open");
  toggle?.setAttribute("aria-expanded", "false");

  // Trigger fast data render for active section
  if (route === "regression") setRegWizardStep(1);
  else if (viewId === "view-classification") configureClassificationView();
  else if (route === "decision-tree") loadDecisionTree();
  else if (viewId === "view-clustering") configureClusteringView();
  else if (route === "battle-arena") configureBattleArenaView();
  else if (route === "challenge") loadChallengeTopics();
  else if (route === "xray") loadXray();
}

/* ==================== 1. REGRESSION CONTROLLER ==================== */
async function loadRegression(manualSlope = null) {
  const source = document.getElementById("reg-source").value;
  const modelType = document.getElementById("reg-model-type").value;
  const degree = Number(document.getElementById("reg-degree").value);
  const preset = document.getElementById("reg-preset").value;

  document.getElementById("reg-preset-wrap").hidden = source !== "preset";
  document.getElementById("reg-sandbox-actions").hidden = source !== "sandbox";
  document.getElementById("reg-csv-wrap").hidden = source !== "csv";
  document.getElementById("reg-degree-wrap").hidden = modelType !== "Polynomial Regression";

  const data = await postJSON("/api/regression", {
    source,
    model_type: modelType,
    degree,
    preset,
    points: state.regPoints,
    manual_slope: manualSlope,
    csv_text: state.regCsvText,
  });

  document.getElementById("reg-equation").textContent = data.equation;
  if (manualSlope === null) {
    document.getElementById("reg-slope-slider").value = data.optimal_slope;
    document.getElementById("reg-slope-val").textContent = `${data.optimal_slope} (Optimal)`;
  } else {
    document.getElementById("reg-slope-val").textContent = Number(manualSlope).toFixed(2);
  }

  renderChips("reg-metrics", [
    ["Test R²", data.test_metrics.R2.toFixed(3)],
    ["RMSE", data.test_metrics.RMSE.toFixed(2)],
    ["Fit Time", `${data.train_time_ms} ms`],
  ]);

  renderPlot("plot-reg-fit", data.fig_fit);
  renderPlot("plot-reg-valley", data.fig_valley);

  const counterEl = document.getElementById("reg-pts-counter");
  if (counterEl) counterEl.textContent = `📊 ${state.regPoints.length} sandbox points`;

  attachCanvasCoordinateClick("plot-reg-fit", (x, y) => {
    if (document.getElementById("reg-source").value !== "sandbox") return;
    state.regPoints.push([x, y]);
    loadRegression();
  });

  const addPtBtn = document.getElementById("reg-add-pt-btn");
  if (addPtBtn && !addPtBtn.dataset.bound) {
    addPtBtn.dataset.bound = "1";
    addPtBtn.addEventListener("click", () => {
      const x = Number(document.getElementById("reg-manual-x")?.value || 0);
      const y = Number(document.getElementById("reg-manual-y")?.value || 0);
      state.regPoints.push([x, y]);
      loadRegression();
    });
  }
}

/* ==================== GUIDED STEPPER WIZARD ENGINES ==================== */
function setClfWizardStep(stepNum) {
  state.clfWizardStep = stepNum;
  document.querySelectorAll("[data-clf-step]").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.clfStep) === stepNum);
  });
  [1, 2, 3].forEach((s) => {
    const panel = document.getElementById(`clf-wizard-step-${s}`);
    if (panel) panel.hidden = s !== stepNum;
  });
  if (stepNum === 3) {
    loadClassification();
  } else if (stepNum === 1) {
    updateClfConceptPanel();
  }
}

function updateClfConceptPanel() {
  const algo = state.clfAlgo || "logistic";
  const explainer = CONCEPT_EXPLAINERS[algo] || CONCEPT_EXPLAINERS.logistic;
  const heading = document.getElementById("clf-concept-heading");
  const subtitle = document.getElementById("clf-concept-subtitle");
  const explEl = document.getElementById("clf-concept-explanation");
  const ptsEl = document.getElementById("clf-concept-points");
  const animBox = document.getElementById("clf-micro-anim-box");

  if (heading) heading.textContent = explainer.heading;
  if (subtitle) subtitle.textContent = explainer.subtitle;
  if (explEl) explEl.innerHTML = explainer.explanation;
  if (ptsEl) {
    ptsEl.innerHTML = explainer.points.map((p) => `<div class="key-point-item">${p}</div>`).join("");
  }
  if (animBox && explainer.svg) {
    animBox.innerHTML = explainer.svg;
  }
}

function setRegWizardStep(stepNum) {
  state.regWizardStep = stepNum;
  document.querySelectorAll("[data-reg-step]").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.regStep) === stepNum);
  });
  [1, 2, 3].forEach((s) => {
    const panel = document.getElementById(`reg-wizard-step-${s}`);
    if (panel) panel.hidden = s !== stepNum;
  });
  if (stepNum === 3) {
    loadRegression();
  }
}

/* ==================== 2. CLASSIFICATION CONTROLLER ==================== */
function configureClassificationView() {
  const algo = state.clfAlgo;
  const meta = CLF_META[algo];
  document.getElementById("clf-title").textContent = meta.title;
  document.getElementById("clf-subtitle").textContent = meta.subtitle;
  document.getElementById("clf-kid-guide").innerHTML = `
    <h4>💡 How it decides in plain words</h4>
    <ol>${meta.guide.map((line) => `<li>${line}</li>`).join("")}</ol>`;

  document.getElementById("ctrl-knn").hidden = algo !== "knn";
  document.getElementById("ctrl-logistic").hidden = algo !== "logistic";
  document.getElementById("ctrl-svm").hidden = algo !== "svm";
  document.getElementById("ctrl-nb").hidden = algo !== "naive_bayes";

  // Start at Step 1 (Concept & Voice) for an educational guided experience!
  setClfWizardStep(1);
}

async function loadClassification() {
  const algo = state.clfAlgo;
  const source = document.getElementById("clf-source").value;
  document.getElementById("clf-preset-wrap").hidden = source !== "preset";
  document.getElementById("clf-sandbox-controls").hidden = source !== "sandbox";
  document.getElementById("clf-click-hint").hidden = source !== "sandbox";
  document.getElementById("clf-csv-wrap").hidden = source !== "csv";

  const payload = {
    algo,
    source,
    dataset: document.getElementById("clf-dataset").value,
    points: state.clfPoints,
    csv_text: state.clfCsvText,
    n_neighbors: Number(document.getElementById("knn-k").value),
    metric: document.getElementById("knn-metric").value,
    probe_x: Number(document.getElementById("knn-px").value),
    probe_y: Number(document.getElementById("knn-py").value),
    C: algo === "logistic" ? Number(document.getElementById("log-c").value) : Number(document.getElementById("svm-c").value),
    threshold: Number(document.getElementById("log-th").value),
    kernel: document.getElementById("svm-kernel").value,
  };

  const data = await postJSON("/api/classification", payload);

  renderChips("clf-metrics", [
    ["Test Accuracy", `${data.test_accuracy}%`],
    ["F1 Score", `${data.f1_score}%`],
    ["Fit Time", `${data.train_time_ms} ms`],
  ]);

  if (algo === "knn") {
    document.getElementById("knn-probe-badge").textContent =
      `Probe Vote → ${data.extra_info.probe_label} (Votes: ${data.extra_info.neighbor_votes.join(", ")})`;
  } else if (algo === "svm") {
    document.getElementById("svm-sv-badge").textContent =
      `Border Support Vectors anchoring margin: ${data.extra_info.n_support_vectors}`;
  }

  renderPlot("plot-clf-main", data.fig_main);
  const extraCard = document.getElementById("clf-extra-card");
  if (data.fig_extra) {
    extraCard.hidden = false;
    renderPlot("plot-clf-extra", data.fig_extra);
  } else {
    extraCard.hidden = true;
  }

  const clfCounter = document.getElementById("clf-pts-counter");
  if (clfCounter) clfCounter.textContent = `📊 ${state.clfPoints.length} sandbox points`;

  attachCanvasCoordinateClick("plot-clf-main", (x, y) => {
    if (document.getElementById("clf-source").value !== "sandbox") return;
    const brush = Number(document.getElementById("clf-brush-class")?.value || 0);
    state.clfPoints.push([x, y, brush]);
    loadClassification();
  });

  const clfAddBtn = document.getElementById("clf-add-pt-btn");
  if (clfAddBtn && !clfAddBtn.dataset.bound) {
    clfAddBtn.dataset.bound = "1";
    clfAddBtn.addEventListener("click", () => {
      const x = Number(document.getElementById("clf-manual-x")?.value || 0);
      const y = Number(document.getElementById("clf-manual-y")?.value || 0);
      const brush = Number(document.getElementById("clf-brush-class")?.value || 0);
      state.clfPoints.push([x, y, brush]);
      loadClassification();
    });
  }
}

/* ==================== 3. DECISION TREE CONTROLLER ==================== */
function renderDtStep(stepIdx) {
  if (!state.dtStepFigures.length) return;
  const maxIdx = state.dtStepFigures.length - 1;
  state.dtCurrentStep = Math.max(0, Math.min(maxIdx, stepIdx));
  renderPlot("plot-dt-step", state.dtStepFigures[state.dtCurrentStep]);
  document.getElementById("dt-step-counter").textContent = `Step ${state.dtCurrentStep} / ${maxIdx}`;
  document.getElementById("dt-step-narration").textContent = state.dtStepNarrations[state.dtCurrentStep] || "";

  document.querySelectorAll(".mini-step-card").forEach((card, idx) => {
    card.classList.toggle("active", idx + 1 === state.dtCurrentStep);
  });
}

async function loadDecisionTree() {
  stopAutoTimers();
  const mode = document.getElementById("dt-mode").value;
  const source = document.getElementById("dt-source").value;
  document.getElementById("dt-preset-wrap").hidden = source !== "preset";
  document.getElementById("dt-csv-wrap").hidden = source !== "csv";
  document.getElementById("dt-sandbox-wrap").hidden = source !== "sandbox";

  const critSelect = document.getElementById("dt-criterion");
  if (mode === "Classification" && !["gini", "entropy"].includes(critSelect.value)) {
    critSelect.innerHTML = `<option value="gini">Gini Impurity</option><option value="entropy">Entropy</option>`;
  } else if (mode === "Regression" && !["squared_error", "absolute_error"].includes(critSelect.value)) {
    critSelect.innerHTML = `<option value="squared_error">Squared Error (MSE)</option><option value="absolute_error">Absolute Error (MAE)</option>`;
  }

  const data = await postJSON("/api/decision-tree", {
    source,
    mode,
    dataset: document.getElementById("dt-dataset").value,
    criterion: critSelect.value,
    max_depth: Number(document.getElementById("dt-depth").value),
    min_samples_split: Number(document.getElementById("dt-min-split").value),
    min_samples_leaf: Number(document.getElementById("dt-min-leaf").value),
    ccp_alpha: Number(document.getElementById("dt-alpha").value),
    points: mode === "Classification" ? state.dtPointsClf : state.dtPointsReg,
    csv_text: state.dtCsvText,
  });

  const scorePct = data.mode === "Classification" ? `${(data.test_score * 100).toFixed(1)}%` : data.test_score.toFixed(3);
  const trPct = data.mode === "Classification" ? `${(data.train_score * 100).toFixed(1)}%` : data.train_score.toFixed(3);
  renderChips("dt-metrics", [
    [`Train ${data.score_label}`, trPct],
    [`Test ${data.score_label}`, scorePct],
    ["Nodes / Leaves", `${data.n_nodes} / ${data.n_leaves}`],
    ["Depth", data.actual_depth],
  ]);

  // Stepper data (instant 0ms switching)
  state.dtStepFigures = data.step_figures || [];
  state.dtStepNarrations = data.step_narrations || [];
  const stepCardsEl = document.getElementById("dt-step-cards");
  stepCardsEl.innerHTML = (data.step_cards || [])
    .map(
      (s) =>
        `<button class="mini-step-card" type="button" data-step="${s.step}">
          <strong>Step ${s.step} (Depth ${s.depth})</strong><br>
          ${s.question}<br>
          <span style="color:#34d399">Gain +${s.gain}</span> · ${s.n_samples} pts
        </button>`
    )
    .join("");
  stepCardsEl.querySelectorAll(".mini-step-card").forEach((btn) => {
    btn.addEventListener("click", () => renderDtStep(Number(btn.dataset.step)));
  });

  renderDtStep(state.dtStepFigures.length - 1);

  const isClf = document.getElementById("dt-mode").value === "Classification";
  const dtCounter = document.getElementById("dt-pts-counter");
  if (dtCounter) {
    const len = isClf ? state.dtPointsClf.length : state.dtPointsReg.length;
    dtCounter.textContent = `📊 ${len} sandbox points`;
  }

  attachCanvasCoordinateClick("plot-dt-step", (x, y) => {
    if (document.getElementById("dt-source").value !== "sandbox") return;
    if (document.getElementById("dt-mode").value === "Classification") {
      const cls = Number(document.getElementById("dt-brush")?.value || 0);
      state.dtPointsClf.push([x, y, cls]);
    } else {
      state.dtPointsReg.push([x, y]);
    }
    loadDecisionTree();
  });

  const dtAddBtn = document.getElementById("dt-add-pt-btn");
  if (dtAddBtn && !dtAddBtn.dataset.bound) {
    dtAddBtn.dataset.bound = "1";
    dtAddBtn.addEventListener("click", () => {
      const x = Number(document.getElementById("dt-manual-x")?.value || 0);
      const y = Number(document.getElementById("dt-manual-y")?.value || 0);
      if (document.getElementById("dt-mode").value === "Classification") {
        const cls = Number(document.getElementById("dt-brush")?.value || 0);
        state.dtPointsClf.push([x, y, cls]);
      } else {
        state.dtPointsReg.push([x, y]);
      }
      loadDecisionTree();
    });
  }

  // Root Split Competition
  document.getElementById("dt-root-summary").textContent =
    `Root Impurity = ${data.root_impurity}. Winning First Split: "${data.root_winner}"`;
  renderPlot("plot-dt-root", data.fig_root);
  renderDataTable("dt-root-table", data.root_candidates);

  // Overfitting / Underfitting Doctor
  const diag = data.diagnosis;
  const docCard = document.getElementById("dt-doctor-card");
  docCard.innerHTML = `
    <h3>${diag.badge} — Status: ${diag.status}</h3>
    <p style="color:#cbd5e1;margin:0.4rem 0 0.7rem">${diag.why_happening}</p>
    <ul style="margin:0 0 0.85rem;padding-left:1.2rem;color:#e2e8f0">
      ${diag.solutions.map((sol) => `<li>${sol}</li>`).join("")}
    </ul>
    <button id="dt-autofix-btn" class="btn-primary" type="button">
      🩺 1-Click Fix Tree (Apply Optimal Depth = ${diag.recommended_params.max_depth})
    </button>
  `;
  document.getElementById("dt-autofix-btn").addEventListener("click", () => {
    document.getElementById("dt-depth").value = diag.recommended_params.max_depth;
    document.getElementById("dt-depth-val").textContent = diag.recommended_params.max_depth;
    document.getElementById("dt-min-leaf").value = diag.recommended_params.min_samples_leaf;
    document.getElementById("dt-leaf-val").textContent = diag.recommended_params.min_samples_leaf;
    document.getElementById("dt-alpha").value = diag.recommended_params.ccp_alpha || 0;
    document.getElementById("dt-alpha-val").textContent = Number(diag.recommended_params.ccp_alpha || 0).toFixed(3);
    loadDecisionTree();
  });
  renderPlot("plot-dt-diag", data.fig_diagnosis);
}

/* ==================== 4. CLUSTERING CONTROLLER ==================== */
function configureClusteringView() {
  const algo = state.clAlgo;
  const meta = CL_META[algo];
  document.getElementById("cl-title").textContent = meta.title;
  document.getElementById("cl-subtitle").textContent = meta.subtitle;
  document.getElementById("ctrl-kmeans").hidden = algo !== "kmeans";
  document.getElementById("ctrl-dbscan").hidden = algo !== "dbscan";
  document.getElementById("cl-kid-guide").innerHTML = `
    <h4>💡 What is happening here?</h4>
    <ol>${meta.guide.map((g) => `<li>${g}</li>`).join("")}</ol>`;
  loadClustering();
}

function renderKmStep(idx) {
  if (!state.kmFigures.length) return;
  const maxIdx = state.kmFigures.length - 1;
  state.kmCurrentStep = Math.max(0, Math.min(maxIdx, idx));
  document.getElementById("km-step-slider").value = state.kmCurrentStep;
  const meta = state.kmMeta[state.kmCurrentStep];
  document.getElementById("km-step-val").textContent = `${meta.iteration}${meta.converged ? " (Converged!)" : ""}`;
  renderChips("cl-metrics", [
    ["Iteration", `${meta.iteration} / ${maxIdx}`],
    ["Inertia (WCSS)", meta.wcss],
    ["Status", meta.converged ? "Settled" : "Moving"],
  ]);
  renderPlot("plot-cl-main", state.kmFigures[state.kmCurrentStep]);
}

async function loadClustering() {
  stopAutoTimers();
  const algo = state.clAlgo;
  const source = document.getElementById("cl-source")?.value || "preset";
  const errBanner = document.getElementById("cl-error-banner");
  if (errBanner) {
    errBanner.hidden = true;
    errBanner.textContent = "";
  }

  if (document.getElementById("cl-preset-wrap")) document.getElementById("cl-preset-wrap").hidden = source !== "preset";
  if (document.getElementById("cl-csv-wrap")) document.getElementById("cl-csv-wrap").hidden = source !== "csv";
  if (document.getElementById("cl-sandbox-wrap")) document.getElementById("cl-sandbox-wrap").hidden = source !== "sandbox";
  if (document.getElementById("cl-click-hint")) document.getElementById("cl-click-hint").hidden = source !== "sandbox";

  if (source === "csv" && !state.clCsvText) {
    return;
  }

  let data;
  try {
    data = await postJSON("/api/clustering", {
      algo,
      source,
      dataset: document.getElementById("cl-dataset").value,
      points: state.clPoints,
      csv_text: state.clCsvText,
      n_clusters: Number(document.getElementById("km-k").value),
      eps: Number(document.getElementById("db-eps").value),
      min_samples: Number(document.getElementById("db-min").value),
    });
  } catch (err) {
    if (errBanner) {
      errBanner.hidden = false;
      errBanner.innerHTML = `<strong>🛡️ Unlabeled Policy Check Failed:</strong> ${err.message}`;
    }
    return;
  }

  if (algo === "dbscan") {
    renderChips("cl-metrics", [
      ["Clusters Found", data.n_clusters],
      ["Core Points", data.n_core],
      ["Noise Outliers ❌", data.n_noise],
      ["Silhouette", data.silhouette],
    ]);
    renderPlot("plot-cl-main", data.fig_main);
  } else {
    state.kmFigures = data.step_figures || [];
    state.kmMeta = data.step_meta || [];
    const slider = document.getElementById("km-step-slider");
    slider.max = Math.max(0, state.kmFigures.length - 1);
    renderKmStep(0);
  }

  const clCounter = document.getElementById("cl-pts-counter");
  if (clCounter) clCounter.textContent = `📊 ${state.clPoints.length} cluster points`;

  attachCanvasCoordinateClick("plot-cl-main", (x, y) => {
    if (document.getElementById("cl-source")?.value !== "sandbox") return;
    state.clPoints.push([x, y]);
    loadClustering();
  });

  const clAddBtn = document.getElementById("cl-add-pt-btn");
  if (clAddBtn && !clAddBtn.dataset.bound) {
    clAddBtn.dataset.bound = "1";
    clAddBtn.addEventListener("click", () => {
      const x = Number(document.getElementById("cl-manual-x")?.value || 0);
      const y = Number(document.getElementById("cl-manual-y")?.value || 0);
      state.clPoints.push([x, y]);
      loadClustering();
    });
  }
}

/* ==================== 5. CHALLENGE ARENA (MODEL COMPARISON + DATASET AUTH) ==================== */
const ARENA_MODELS = {
  Classification: [
    "Logistic Regression",
    "k-Nearest Neighbors",
    "Decision Tree",
    "Random Forest",
    "Support Vector Machine",
    "Naive Bayes",
  ],
  Regression: [
    "Linear Regression",
    "Polynomial (Deg 2)",
    "Decision Tree",
    "Random Forest",
  ],
};

function syncArenaModelPicker() {
  const task = document.getElementById("arena-task").value;
  const models = ARENA_MODELS[task] || ARENA_MODELS.Classification;
  const numSelect = document.getElementById("arena-num-models");
  const picker = document.getElementById("arena-model-picker");
  const dsSelect = document.getElementById("arena-dataset");
  const source = document.getElementById("arena-source").value;

  const clfOpts = ["Synthetic Moons", "Iris", "Breast Cancer", "Wine"];
  const regOpts = ["Synthetic Linear", "Curved (Non-Linear)", "Diabetes"];

  if (task === "Classification" && !clfOpts.includes(dsSelect.value)) {
    dsSelect.innerHTML = clfOpts.map((n) => `<option value="${n}">${n}</option>`).join("");
  } else if (task === "Regression" && !regOpts.includes(dsSelect.value)) {
    dsSelect.innerHTML = regOpts.map((n) => `<option value="${n}">${n}</option>`).join("");
  }

  document.getElementById("arena-preset-wrap").hidden = source !== "preset";
  document.getElementById("arena-csv-wrap").hidden = source !== "csv";
  document.getElementById("arena-noise-wrap").hidden = source !== "preset";

  // Populate "How many models" dropdown (2..N)
  const prevCount = Number(numSelect.value) || Math.min(3, models.length);
  const validCount = Math.max(2, Math.min(models.length, prevCount));
  numSelect.innerHTML = Array.from({ length: models.length - 1 }, (_, i) => i + 2)
    .map((n) => `<option value="${n}" ${n === validCount ? "selected" : ""}>Compare ${n} Models</option>`)
    .join("");

  // Populate model checkboxes checking the first `validCount` models
  picker.innerHTML = models
    .map(
      (name, idx) => `
      <label class="model-check-pill">
        <input type="checkbox" class="arena-model-cb" value="${name}" ${idx < validCount ? "checked" : ""}>
        <span>${name}</span>
      </label>`
    )
    .join("");

  picker.querySelectorAll(".arena-model-cb").forEach((cb) => {
    cb.addEventListener("change", updateArenaSelectionCount);
  });
  updateArenaSelectionCount();
}

function applyArenaCountPreset() {
  const targetCount = Number(document.getElementById("arena-num-models").value || 2);
  const checkboxes = Array.from(document.querySelectorAll(".arena-model-cb"));
  checkboxes.forEach((cb, idx) => {
    cb.checked = idx < targetCount;
  });
  updateArenaSelectionCount();
}

function updateArenaSelectionCount() {
  const targetCount = Number(document.getElementById("arena-num-models").value || 2);
  const checked = Array.from(document.querySelectorAll(".arena-model-cb:checked"));
  const badge = document.getElementById("arena-selected-count");
  if (badge) {
    badge.textContent = `Selected ${checked.length} / ${targetCount}`;
    badge.style.color = checked.length === targetCount ? "var(--accent-emerald)" : "var(--accent-amber)";
  }
}

function configureBattleArenaView() {
  syncArenaModelPicker();
  const errEl = document.getElementById("arena-error-banner");
  if (errEl) {
    errEl.hidden = true;
    errEl.textContent = "";
  }
  const authBadge = document.getElementById("arena-auth-badge");
  if (authBadge) {
    authBadge.textContent = "🛡️ Configure Models & Authenticate Dataset";
  }
}

async function loadBattleArena() {
  const task = document.getElementById("arena-task").value;
  const source = document.getElementById("arena-source").value;
  const dsSelect = document.getElementById("arena-dataset");
  const numModels = Number(document.getElementById("arena-num-models").value || 2);
  const selectedModels = Array.from(document.querySelectorAll(".arena-model-cb:checked")).map((cb) => cb.value);

  const errEl = document.getElementById("arena-error-banner");
  const authBadge = document.getElementById("arena-auth-badge");
  const champEl = document.getElementById("arena-champion");
  const plotWrap = document.getElementById("arena-plot-wrap");
  const tblEl = document.getElementById("arena-table");

  if (errEl) {
    errEl.hidden = true;
    errEl.textContent = "";
  }

  if (selectedModels.length < 2) {
    if (errEl) {
      errEl.hidden = false;
      errEl.innerHTML = `<strong>⚠️ Selection Error:</strong> Please select at least 2 models to compare.`;
    }
    return;
  }

  if (selectedModels.length !== numModels) {
    if (errEl) {
      errEl.hidden = false;
      errEl.innerHTML = `<strong>⚠️ Model Count Mismatch:</strong> You chose to compare <strong>${numModels}</strong> models, but currently checked <strong>${selectedModels.length}</strong>. Please match your selection or adjust the model count.`;
    }
    return;
  }

  if (source === "csv" && !state.arenaCsvText) {
    if (errEl) {
      errEl.hidden = false;
      errEl.innerHTML = `<strong>⚠️ Missing Dataset:</strong> Please upload a CSV file to authenticate and compare.`;
    }
    return;
  }

  champEl.hidden = false;
  champEl.innerHTML = `
    <div style="width:100%">
      <div style="font-size:0.85rem;color:var(--accent-cyan);font-weight:600">🔍 Authenticating dataset &amp; benchmarking ${numModels} selected models...</div>
      <div class="arena-scan-bar"></div>
    </div>
  `;

  try {
    const data = await postJSON("/api/battle-arena", {
      task,
      source,
      dataset: dsSelect.value,
      csv_text: state.arenaCsvText,
      dataset_label: state.arenaCsvName,
      noise: Number(document.getElementById("arena-noise").value),
      num_models: numModels,
      selected_models: selectedModels,
    });

    if (authBadge) {
      authBadge.textContent = `✅ Dataset Authenticated (${data.dataset_info.rows} rows · ${data.dataset_info.compared_count} models)`;
    }

    const c = data.champion;
    champEl.hidden = false;
    champEl.innerHTML = `
      <div>
        <div style="font-size:0.78rem;text-transform:uppercase;letter-spacing:0.1em;color:var(--accent-emerald)">🏆 Reigning Champion (${data.dataset} · ${data.dataset_info.compared_count} Models Compared)</div>
        <h3 style="margin:0.2rem 0 0;font-size:1.3rem">${c.Algorithm}</h3>
      </div>
      <div class="badge-row">
        <div class="metric-chip">Test ${data.metric_label}<strong>${c["Test Score"]}</strong></div>
        <div class="metric-chip">Train<strong>${c["Train Score"]}</strong></div>
        <div class="metric-chip">Speed<strong>${c["Time (ms)"]} ms</strong></div>
      </div>
    `;
    plotWrap.hidden = false;
    tblEl.hidden = false;
    renderPlot("plot-arena", data.fig_comparison);
    renderDataTable("arena-table", data.leaderboard);
    launchConfetti(2200);
  } catch (err) {
    champEl.hidden = true;
    plotWrap.hidden = true;
    tblEl.hidden = true;
    if (authBadge) authBadge.textContent = "❌ Dataset Authentication Failed";
    if (errEl) {
      errEl.hidden = false;
      errEl.innerHTML = `<strong>❌ Comparison Blocked:</strong> ${err.message}`;
    }
  }
}

/* ==================== 6. QUIZ MODE (MULTI-TOPIC & ALGORITHM SELECTOR) ==================== */
function updateQuizSelectionBadge() {
  const topics = Array.from(document.querySelectorAll(".quiz-topic-cb:checked"));
  const algos = Array.from(document.querySelectorAll(".quiz-algo-cb:checked"));
  const badge = document.getElementById("quiz-match-count");
  if (badge) {
    badge.textContent = `${topics.length} topic(s), ${algos.length} algorithm(s) selected`;
  }
}

function renderQuizHistory(history, stats) {
  renderChips("quiz-stats-row", [
    ["Quizzes Completed", stats?.total_attempts ?? 0],
    ["Average Score", `${Number(stats?.avg_score ?? 0).toFixed(1)}%`],
    ["Best Score", `${Number(stats?.high_score ?? 0).toFixed(1)}%`],
  ]);

  const box = document.getElementById("quiz-history-box");
  if (!box) return;
  if (!history || !history.length) {
    box.hidden = true;
    box.innerHTML = "";
    return;
  }

  box.hidden = false;
  const formattedRows = history.map((h) => ({
    Topic: h.topic,
    Mode: h.difficulty,
    Score: `${h.score} / ${h.total_questions}`,
    Accuracy: `${h.percentage}%`,
    Date: h.timestamp,
  }));
  box.innerHTML = `<div style="padding:0.75rem 0.9rem 0.25rem;font-weight:700;font-size:0.86rem;color:var(--text-secondary);">Recent Quiz History</div><div id="quiz-history-inner"></div>`;
  renderDataTable("quiz-history-inner", formattedRows);
}

async function loadChallengeTopics() {
  const res = await fetch("/api/quiz/topics");
  const data = await res.json();

  renderQuizHistory(data.history, data.stats);

  const selectorCard = document.getElementById("quiz-selector-card");
  const stage = document.getElementById("quiz-stage");
  const errBanner = document.getElementById("quiz-error-banner");
  if (selectorCard) selectorCard.hidden = false;
  if (stage) stage.hidden = true;
  if (errBanner) {
    errBanner.hidden = true;
    errBanner.textContent = "";
  }

  const topicWrap = document.getElementById("quiz-topic-checkboxes");
  if (topicWrap) {
    topicWrap.innerHTML = data.topics
      .map(
        (t) => `
        <label class="model-check-pill">
          <input type="checkbox" class="quiz-topic-cb" value="${t.name}">
          <span>${t.name} <small style="color:var(--text-muted)">(${t.n_questions} Qs)</small></span>
        </label>`
      )
      .join("");
    topicWrap.querySelectorAll(".quiz-topic-cb").forEach((cb) => {
      cb.addEventListener("change", updateQuizSelectionBadge);
    });
  }

  const algoWrap = document.getElementById("quiz-algo-checkboxes");
  if (algoWrap) {
    algoWrap.innerHTML = (data.algorithms || [])
      .map(
        (a) => `
        <label class="model-check-pill">
          <input type="checkbox" class="quiz-algo-cb" value="${a.name}">
          <span>${a.name} <small style="color:var(--text-muted)">(${a.count} Qs)</small></span>
        </label>`
      )
      .join("");
    algoWrap.querySelectorAll(".quiz-algo-cb").forEach((cb) => {
      cb.addEventListener("change", updateQuizSelectionBadge);
    });
  }

  updateQuizSelectionBadge();
}

function renderLoadedQuizStage(data) {
  state.activeQuizTopic = data.topic;
  state.activeQuestions = data.questions;

  const selectorCard = document.getElementById("quiz-selector-card");
  if (selectorCard) selectorCard.hidden = true;

  const stage = document.getElementById("quiz-stage");
  stage.hidden = false;
  stage.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:1rem;flex-wrap:wrap;gap:0.75rem">
      <div>
        <button id="quiz-back-btn" class="btn-ghost-sm" type="button" style="margin-bottom:0.45rem">◀ Choose Other Topics / Algorithms</button>
        <h3 style="margin:0">${data.topic} (${data.questions.length} Questions)</h3>
        <p style="margin:0.2rem 0 0;color:var(--text-secondary);font-size:0.88rem">${data.subtitle}</p>
      </div>
      <button id="quiz-submit-btn" class="btn-wizard-next" type="button">✅ Grade &amp; Diagnose Answers</button>
    </div>
    ${data.questions
      .map(
        (q) => `
      <div class="quiz-q-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.35rem;flex-wrap:wrap;">
          <div style="font-weight:600">Q${q.index + 1}. ${q.question}</div>
          ${q.practice_nav ? `<span class="comp-badge">${q.practice_nav}</span>` : ""}
        </div>
        <div class="quiz-options">
          ${q.options
            .map(
              (opt) => `
            <label class="quiz-opt">
              <input type="radio" name="q-${q.index}" value="${opt.replace(/"/g, "&quot;")}">
              <span>${opt}</span>
            </label>`
            )
            .join("")}
        </div>
      </div>`
      )
      .join("")}
    <div id="quiz-results-area"></div>
  `;

  document.getElementById("quiz-back-btn")?.addEventListener("click", () => {
    stage.hidden = true;
    if (selectorCard) selectorCard.hidden = false;
  });
  document.getElementById("quiz-submit-btn").addEventListener("click", submitQuizAnswers);
}

async function startSelectedQuiz() {
  const errBanner = document.getElementById("quiz-error-banner");
  if (errBanner) {
    errBanner.hidden = true;
    errBanner.textContent = "";
  }

  const topics = Array.from(document.querySelectorAll(".quiz-topic-cb:checked")).map((cb) => cb.value);
  const algorithms = Array.from(document.querySelectorAll(".quiz-algo-cb:checked")).map((cb) => cb.value);
  const limitVal = Number(document.getElementById("quiz-limit")?.value || 10);

  if (!topics.length && !algorithms.length) {
    if (errBanner) {
      errBanner.hidden = false;
      errBanner.innerHTML = "<strong>⚠️ Topic Required:</strong> Please select at least one topic or algorithm to start your quiz.";
    }
    return;
  }

  try {
    const data = await postJSON("/api/quiz/multi-questions", {
      topics,
      algorithms,
      limit: limitVal > 0 ? limitVal : null,
    });
    renderLoadedQuizStage(data);
  } catch (err) {
    if (errBanner) {
      errBanner.hidden = false;
      errBanner.innerHTML = `<strong>⚠️ Could Not Build Quiz:</strong> ${err.message}`;
    }
  }
}

async function startQuizTopic(topicName) {
  const res = await fetch(`/api/quiz/questions?topic=${encodeURIComponent(topicName)}`);
  const data = await res.json();
  renderLoadedQuizStage(data);
}

function mapPracticeRoute(label) {
  const lower = (label || "").toLowerCase();
  if (lower.includes("decision tree")) return "decision-tree";
  if (lower.includes("linear regression")) return "regression";
  if (lower.includes("logistic")) return "logistic";
  if (lower.includes("neighbor")) return "knn";
  if (lower.includes("support vector")) return "svm";
  if (lower.includes("naive bayes")) return "naive-bayes";
  if (lower.includes("means")) return "kmeans";
  if (lower.includes("dbscan")) return "dbscan";
  if (lower.includes("battle")) return "battle-arena";
  return "decision-tree";
}

async function submitQuizAnswers() {
  const answers = {};
  state.activeQuestions.forEach((q) => {
    const checked = document.querySelector(`input[name="q-${q.index}"]:checked`);
    if (checked) answers[q.index] = checked.value;
  });

  const qids = state.activeQuestions.map((q) => q.qid).filter(Boolean);
  const payload = {
    topic: state.activeQuizTopic,
    answers,
  };
  if (qids.length === state.activeQuestions.length && qids.length > 0) {
    payload.qids = qids;
  }

  const data = await postJSON("/api/quiz/submit", payload);

  renderQuizHistory(data.history, data.stats);
  if (data.accuracy >= 80) {
    launchConfetti(2800);
  }

  const missed = data.review.filter((r) => !r.is_correct);
  const resEl = document.getElementById("quiz-results-area");
  resEl.innerHTML = `
    <div class="champion-banner" style="margin-top:1.25rem">
      <div>
        <h3 style="margin:0">🎯 Score: ${data.score} / ${data.total} (${data.accuracy}%)</h3>
        <p style="margin:0.25rem 0 0;color:#cbd5e1">${
          missed.length === 0
            ? "Flawless 10/10! You mastered every concept in this topic."
            : `Review the ${missed.length} misconception breakdown card${missed.length > 1 ? "s" : ""} below!`
        }</p>
      </div>
    </div>
    ${missed
      .map(
        (m) => `
      <div class="review-wrong">
        <strong>Q${m.index + 1}: ${m.question}</strong><br>
        <span style="color:#fda4af">Your pick: ${m.chosen || "No answer selected"}</span> &nbsp;|&nbsp;
        <span style="color:#6ee7b7">Correct: ${m.correct}</span>
        <p style="margin:0.45rem 0 0;color:#e2e8f0"><strong>Why that went wrong:</strong> ${m.why_wrong}</p>
        <div class="concept-box">
          <strong>💡 Concept Fix:</strong> ${m.concept_lesson}
          <div style="margin-top:0.5rem">
            <button class="btn-glass jump-practice" type="button" data-route="${mapPracticeRoute(m.practice_nav)}">
              🚀 Try It Live in Playground →
            </button>
          </div>
        </div>
      </div>`
      )
      .join("")}
  `;

  resEl.querySelectorAll(".jump-practice").forEach((btn) => {
    btn.addEventListener("click", () => navigateTo(btn.dataset.route));
  });
  resEl.scrollIntoView({ behavior: "smooth" });
}

/* ==================== 7. ALGORITHM X-RAY ==================== */
async function loadXray() {
  const algo = state.activeXray;
  const ctrlEl = document.getElementById("xray-controls");

  if (algo === "knn") {
    ctrlEl.innerHTML = `
      <label class="field"><span>Query X</span><input id="xr-qx" type="number" step="0.5" value="3.5"></label>
      <label class="field"><span>Query Y</span><input id="xr-qy" type="number" step="0.5" value="4.0"></label>
      <label class="field"><span>Neighbors K</span><input id="xr-k" type="number" min="1" max="7" value="3"></label>
      <label class="field"><span>Metric</span>
        <select id="xr-metric">
          <option value="Euclidean">Euclidean</option>
          <option value="Manhattan">Manhattan</option>
        </select>
      </label>
      <label class="field"><span>Data Source</span>
        <select id="xr-source">
          <option value="preset">Preset 8 Educational Samples</option>
          <option value="custom">Custom Point Coordinates</option>
        </select>
      </label>
      <div id="xr-custom-wrap" style="width:100%" hidden>
        <label class="field" style="width:100%">
          <span>Custom Points [ [x,y], ... ]</span>
          <input id="xr-custom-pts" style="width:100%" value="[[1,2], [1.5,1.8], [2,3], [5,6], [6,5], [7,6]]">
        </label>
      </div>
      <button id="xr-run" class="btn-primary" type="button">Inspect Distances &amp; Votes</button>
    `;
  } else if (algo === "decision_tree") {
    ctrlEl.innerHTML = `
      <label class="field"><span>Impurity Criterion</span>
        <select id="xr-crit">
          <option value="gini">Gini Impurity</option>
          <option value="entropy">Shannon Entropy</option>
        </select>
      </label>
      <label class="field"><span>Data Source</span>
        <select id="xr-source">
          <option value="preset">Preset Study/Sleep Benchmark</option>
          <option value="csv">Upload Custom CSV</option>
        </select>
      </label>
      <div id="xr-csv-wrap" hidden>
        <label class="field"><span>Choose CSV File</span><input id="xr-csv-file" type="file" accept=".csv"></label>
      </div>
      <button id="xr-run" class="btn-primary" type="button">Inspect All Splits &amp; Gini Gains</button>
    `;
  } else if (algo === "kmeans") {
    ctrlEl.innerHTML = `
      <label class="field"><span>Clusters K</span><input id="xr-kmk" type="number" min="2" max="4" value="2"></label>
      <label class="field"><span>Data Source</span>
        <select id="xr-source">
          <option value="preset">Preset 6 Planar Points</option>
          <option value="custom">Custom 2D Points</option>
        </select>
      </label>
      <div id="xr-custom-wrap" style="width:100%" hidden>
        <label class="field" style="width:100%">
          <span>Points [ [x,y], ... ]</span>
          <input id="xr-custom-pts" style="width:100%" value="[[1,1], [1.5,2], [2,1.5], [6,5], [7,6], [6.5,7]]">
        </label>
      </div>
      <button id="xr-run" class="btn-primary" type="button">Inspect Centroid Arithmetic</button>
    `;
  } else {
    ctrlEl.innerHTML = `
      <label class="field"><span>Data Source</span>
        <select id="xr-source">
          <option value="preset">Preset 6 Linear Points</option>
          <option value="custom">Custom X &amp; Y Lists</option>
          <option value="csv">Upload Custom CSV</option>
        </select>
      </label>
      <div id="xr-custom-wrap" hidden>
        <div style="display:flex;gap:0.5rem;flex-wrap:wrap">
          <label class="field"><span>X values</span><input id="xr-cx" value="1, 2, 3, 4, 5, 6"></label>
          <label class="field"><span>Y values</span><input id="xr-cy" value="2.5, 3.8, 5.1, 7.2, 8.9, 10.4"></label>
        </div>
      </div>
      <div id="xr-csv-wrap" hidden>
        <label class="field"><span>Choose CSV</span><input id="xr-csv-file" type="file" accept=".csv"></label>
      </div>
      <button id="xr-run" class="btn-primary" type="button">Compute OLS Step Table</button>
    `;
  }

  // Toggle custom wraps
  const srcSelect = document.getElementById("xr-source");
  if (srcSelect) {
    srcSelect.addEventListener("change", (e) => {
      const v = e.target.value;
      const cWrap = document.getElementById("xr-custom-wrap");
      const csvWrap = document.getElementById("xr-csv-wrap");
      if (cWrap) cWrap.hidden = v !== "custom";
      if (csvWrap) csvWrap.hidden = v !== "csv";
    });
  }

  // Handle CSV file upload in X-Ray
  let xrayCsvText = null;
  const csvInput = document.getElementById("xr-csv-file");
  if (csvInput) {
    csvInput.addEventListener("change", (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (evt) => {
        xrayCsvText = evt.target.result;
        runNow();
      };
      reader.readAsText(file);
    });
  }

  const runNow = async () => {
    const payload = { algo };
    const src = document.getElementById("xr-source")?.value || "preset";

    if (algo === "knn") {
      payload.query_x = Number(document.getElementById("xr-qx").value);
      payload.query_y = Number(document.getElementById("xr-qy").value);
      payload.k = Number(document.getElementById("xr-k").value);
      payload.metric = document.getElementById("xr-metric")?.value || "Euclidean";
      if (src === "custom") {
        try {
          payload.points = JSON.parse(document.getElementById("xr-custom-pts").value);
        } catch (err) {
          console.warn("Invalid points JSON:", err);
        }
      }
    } else if (algo === "decision_tree") {
      payload.criterion = document.getElementById("xr-crit").value;
      if (src === "csv" && xrayCsvText) {
        payload.csv_text = xrayCsvText;
      }
    } else if (algo === "kmeans") {
      payload.initial_k = Number(document.getElementById("xr-kmk").value);
      if (src === "custom") {
        try {
          payload.points = JSON.parse(document.getElementById("xr-custom-pts").value);
        } catch (err) {
          console.warn("Invalid points JSON:", err);
        }
      }
    } else if (algo === "linear_regression") {
      if (src === "custom") {
        const xStr = document.getElementById("xr-cx")?.value || "";
        const yStr = document.getElementById("xr-cy")?.value || "";
        payload.custom_x = xStr.split(",").map(Number).filter((v) => !isNaN(v));
        payload.custom_y = yStr.split(",").map(Number).filter((v) => !isNaN(v));
      } else if (src === "csv" && xrayCsvText) {
        payload.csv_text = xrayCsvText;
      }
    }

    const data = await postJSON("/api/xray", payload);
    const outEl = document.getElementById("xray-output");
    if (algo === "knn") {
      outEl.innerHTML = `
        <div class="champion-banner" style="margin-bottom:1rem">
          <div>
            <h3 style="margin:0">Predicted Class: ${data.predicted_class}</h3>
            <p style="margin:0.25rem 0 0;color:#cbd5e1">Confidence: ${data.confidence}% (Votes: ${JSON.stringify(data.vote_counts)})</p>
          </div>
        </div>
        <div class="table-wrap" id="xr-tbl"></div>
      `;
      renderDataTable("xr-tbl", data.step_table);
    } else if (algo === "decision_tree") {
      outEl.innerHTML = `
        <div class="champion-banner" style="margin-bottom:1rem">
          <div>
            <h3 style="margin:0">Parent Impurity: ${data.root_impurity}</h3>
            <p style="margin:0.25rem 0 0;color:#cbd5e1">${data.explanation || ""}</p>
          </div>
        </div>
        <h4 style="margin:1rem 0 0.5rem">Evaluated Candidate Splits Ranked by Information Gain:</h4>
        <div class="table-wrap" id="xr-tbl"></div>
      `;
      renderDataTable("xr-tbl", data.candidates);
    } else if (algo === "kmeans") {
      outEl.innerHTML = `
        <div class="narration-banner" style="margin-bottom:1rem">${data.explanation || "Point-to-centroid Euclidean distances"}</div>
        <h4 style="margin:0.5rem 0">1. Distance Matrix &amp; Initial Cluster Assignments:</h4>
        <div class="table-wrap" id="xr-tbl-dist" style="margin-bottom:1.25rem"></div>
        <h4 style="margin:0.5rem 0">2. Centroid Arithmetic Mean Recalculation:</h4>
        <div class="table-wrap" id="xr-tbl-recomp"></div>
      `;
      renderDataTable("xr-tbl-dist", data.step_table);
      renderDataTable("xr-tbl-recomp", data.recompute_table);
    } else {
      outEl.innerHTML = `
        <div class="champion-banner" style="margin-bottom:1rem">
          <div>
            <h3 style="margin:0">Slope m = ${data.slope_m} &nbsp;|&nbsp; Intercept b = ${data.intercept_b}</h3>
            <p style="margin:0.25rem 0 0;color:#cbd5e1">x̄ = ${data.x_mean}, ȳ = ${data.y_mean} · ${data.explanation}</p>
          </div>
        </div>
        <div class="table-wrap" id="xr-tbl"></div>
      `;
      renderDataTable("xr-tbl", data.step_table);
    }
  };

  document.getElementById("xr-run").addEventListener("click", runNow);
  runNow();
}

/* ==================== BOOTSTRAP EVENT LISTENERS ==================== */
document.addEventListener("DOMContentLoaded", () => {
  // Sidebar navigation & hero dock jumps
  document.querySelectorAll("[data-route]").forEach((btn) => {
    btn.addEventListener("click", () => navigateTo(btn.dataset.route));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => navigateTo(btn.dataset.jump));
  });

  // Mobile drawer toggle
  const menuToggle = document.getElementById("menu-toggle");
  menuToggle?.addEventListener("click", () => {
    const sidebar = document.getElementById("sidebar-nav");
    const open = sidebar.classList.toggle("open");
    menuToggle.setAttribute("aria-expanded", String(open));
  });

  // Regression listeners
  ["reg-source", "reg-preset", "reg-model-type"].forEach((id) =>
    document.getElementById(id).addEventListener("change", () => loadRegression())
  );
  document.getElementById("reg-degree").addEventListener("input", (e) => {
    document.getElementById("reg-degree-val").textContent = e.target.value;
    loadRegression();
  });
  document.getElementById("reg-slope-slider").addEventListener("input", (e) => {
    loadRegression(Number(e.target.value));
  });

  let regAnimTimer = null;
  document.getElementById("reg-animate-descent")?.addEventListener("click", () => {
    const btn = document.getElementById("reg-animate-descent");
    if (regAnimTimer) {
      clearInterval(regAnimTimer);
      regAnimTimer = null;
      if (btn) btn.textContent = "🎬 Animate Ball Rolling Down Cost Valley";
      return;
    }
    const slider = document.getElementById("reg-slope-slider");
    let currentSlope = -3.5;
    if (slider) slider.value = currentSlope;
    loadRegression(currentSlope);
    if (btn) btn.textContent = "⏸ Pause Descent Animation";

    regAnimTimer = setInterval(() => {
      currentSlope += 0.25;
      if (currentSlope >= 2.05) {
        clearInterval(regAnimTimer);
        regAnimTimer = null;
        loadRegression(null);
        if (btn) btn.textContent = "🎬 Animate Ball Rolling Down Cost Valley";
      } else {
        if (slider) slider.value = currentSlope.toFixed(2);
        loadRegression(currentSlope);
      }
    }, 85);
  });

  document.getElementById("reg-add-outlier").addEventListener("click", () => {
    state.regPoints.push([6.8, 1.5]);
    loadRegression();
  });
  document.getElementById("reg-reset").addEventListener("click", () => {
    state.regPoints = [[1, 2.2], [2, 4.1], [3, 5.8], [4, 8.3], [5, 9.7], [6, 12.4], [7, 13.8]];
    loadRegression();
  });
  document.getElementById("reg-csv-file").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const res = await postJSON("/api/upload-csv", { csv_text: text });
    state.regCsvText = res.csv_text;
    document.getElementById("reg-csv-status").textContent =
      `Loaded ${file.name} (${res.n_rows} rows) · Target: "${res.suggested_target}"`;
    loadRegression();
  });

  // Classification listeners
  ["clf-source", "clf-dataset", "knn-metric", "svm-kernel"].forEach((id) =>
    document.getElementById(id).addEventListener("change", loadClassification)
  );
  ["knn-px", "knn-py"].forEach((id) =>
    document.getElementById(id).addEventListener("change", loadClassification)
  );
  document.getElementById("knn-k").addEventListener("input", (e) => {
    document.getElementById("knn-k-val").textContent = e.target.value;
    loadClassification();
  });
  document.getElementById("knn-sonar-pulse-btn")?.addEventListener("click", () => {
    const mainDiv = document.getElementById("plot-clf-main");
    if (!mainDiv) return;
    const fl = mainDiv._fullLayout;
    if (!fl || !fl.xaxis || !fl.yaxis) return;

    const px = Number(document.getElementById("knn-px").value || 0.2);
    const py = Number(document.getElementById("knn-py").value || 0.2);
    const xa = fl.xaxis;
    const ya = fl.yaxis;

    const relX = (xa.c2p ? xa.c2p(px) : ((px - xa.range[0]) / (xa.range[1] - xa.range[0])) * (xa._length || 400)) + (xa._offset || 0);
    const relY = (ya.c2p ? ya.c2p(py) : (((ya.range[1] - py) / (ya.range[1] - ya.range[0])) * (ya._length || 400))) + (ya._offset || 0);

    createPointPing(mainDiv, relX, relY);
    setTimeout(() => createPointPing(mainDiv, relX, relY), 220);
    loadClassification();
  });
  document.getElementById("log-c").addEventListener("input", (e) => {
    document.getElementById("log-c-val").textContent = Number(e.target.value).toFixed(1);
    loadClassification();
  });
  document.getElementById("log-th").addEventListener("input", (e) => {
    document.getElementById("log-th-val").textContent = Number(e.target.value).toFixed(2);
    loadClassification();
  });
  document.getElementById("svm-c").addEventListener("input", (e) => {
    document.getElementById("svm-c-val").textContent = Number(e.target.value).toFixed(1);
    loadClassification();
  });
  document.getElementById("clf-reset-pts").addEventListener("click", () => {
    state.clfPoints = [
      [-2.2, -1.4, 0], [-1.8, -0.8, 0], [-1.5, -1.9, 0], [-0.9, -1.2, 0], [-1.2, 0.2, 0], [-2.5, -0.4, 0],
      [1.6, 1.4, 1], [2.1, 0.9, 1], [1.2, 2.0, 1], [2.4, 1.8, 1], [0.9, 1.3, 1], [1.9, 2.3, 1],
    ];
    loadClassification();
  });
  document.getElementById("clf-csv-file").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const res = await postJSON("/api/upload-csv", { csv_text: text });
    state.clfCsvText = res.csv_text;
    document.getElementById("clf-csv-status").textContent =
      `Loaded ${file.name} (${res.n_rows} rows) · Target: "${res.suggested_target}"`;
    loadClassification();
  });

  // Decision Tree listeners & subtabs
  ["dt-mode", "dt-source", "dt-dataset", "dt-criterion"].forEach((id) =>
    document.getElementById(id).addEventListener("change", loadDecisionTree)
  );
  [
    ["dt-depth", "dt-depth-val", 0],
    ["dt-min-split", "dt-split-val", 0],
    ["dt-min-leaf", "dt-leaf-val", 0],
    ["dt-alpha", "dt-alpha-val", 3],
  ].forEach(([id, lblId, dec]) => {
    document.getElementById(id).addEventListener("input", (e) => {
      document.getElementById(lblId).textContent = dec ? Number(e.target.value).toFixed(dec) : e.target.value;
      loadDecisionTree();
    });
  });

  document.getElementById("dt-csv-file").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const res = await postJSON("/api/upload-csv", { csv_text: text });
    state.dtCsvText = res.csv_text;
    document.getElementById("dt-mode").value = res.suggested_mode;
    document.getElementById("dt-csv-status").textContent =
      `Loaded ${file.name} (${res.n_rows} rows) · Auto-detected ${res.suggested_mode} target: "${res.suggested_target}"`;
    loadDecisionTree();
  });

  document.getElementById("dt-reset-sandbox").addEventListener("click", () => {
    state.dtPointsClf = [
      [-2.0, -1.5, 0], [-1.5, -1.0, 0], [-1.8, 0.4, 0], [-0.9, -0.8, 0], [-1.2, -2.0, 0],
      [1.5, 1.2, 1], [2.0, 0.8, 1], [1.1, 1.9, 1], [2.3, 1.6, 1], [0.8, 1.4, 1],
    ];
    state.dtPointsReg = [
      [1.0, 1.8], [2.0, 2.2], [3.0, 4.5], [4.0, 4.8], [5.0, 8.1],
      [6.0, 8.4], [7.0, 11.2], [8.0, 11.9],
    ];
    loadDecisionTree();
  });

  document.querySelectorAll("[data-dt-tab]").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => {
      const target = tabBtn.dataset.dtTab;
      document.querySelectorAll("[data-dt-tab]").forEach((b) =>
        b.setAttribute("aria-selected", String(b.dataset.dtTab === target))
      );
      ["growth", "root", "doctor"].forEach((p) => {
        document.getElementById(`dtab-${p}`).hidden = p !== target;
      });
      // Re-fit Plotly canvas inside newly revealed tab
      window.dispatchEvent(new Event("resize"));
    });
  });

  document.getElementById("dt-prev-step").addEventListener("click", () => renderDtStep(state.dtCurrentStep - 1));
  document.getElementById("dt-next-step").addEventListener("click", () => renderDtStep(state.dtCurrentStep + 1));
  const dtPlayBtn = document.getElementById("dt-play-step");
  dtPlayBtn?.addEventListener("click", () => {
    if (state.dtPlayTimer) {
      clearInterval(state.dtPlayTimer);
      state.dtPlayTimer = null;
      dtPlayBtn.textContent = "▶ Auto-Play";
      dtPlayBtn.classList.remove("btn-accent");
      dtPlayBtn.classList.add("btn-primary");
      return;
    }
    let idx = state.dtCurrentStep >= state.dtStepFigures.length - 1 ? 0 : state.dtCurrentStep;
    renderDtStep(idx);
    dtPlayBtn.textContent = "⏸ Pause";
    dtPlayBtn.classList.remove("btn-primary");
    dtPlayBtn.classList.add("btn-accent");

    state.dtPlayTimer = setInterval(() => {
      idx += 1;
      if (idx >= state.dtStepFigures.length) {
        clearInterval(state.dtPlayTimer);
        state.dtPlayTimer = null;
        dtPlayBtn.textContent = "▶ Auto-Play";
        dtPlayBtn.classList.remove("btn-accent");
        dtPlayBtn.classList.add("btn-primary");
      } else {
        renderDtStep(idx);
      }
    }, 850);
  });

  // Clustering listeners
  document.getElementById("cl-source")?.addEventListener("change", loadClustering);
  document.getElementById("cl-dataset").addEventListener("change", loadClustering);
  document.getElementById("cl-reset-pts")?.addEventListener("click", () => {
    state.clPoints = [
      [-2.0, -2.0], [-1.5, -2.4], [-2.2, -1.6], [-1.2, -1.8],
      [2.0, 2.0], [2.4, 1.6], [1.7, 2.3], [2.6, 2.4],
      [0.0, 0.2], [0.4, -0.3], [-0.3, 0.5], [0.2, 0.6],
    ];
    loadClustering();
  });
  document.getElementById("cl-csv-file")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const errBanner = document.getElementById("cl-error-banner");
    const statusEl = document.getElementById("cl-csv-status");
    try {
      const text = await file.text();
      const res = await postJSON("/api/upload-csv", { csv_text: text, scope: "unsupervised" });
      state.clCsvText = res.csv_text;
      if (errBanner) errBanner.hidden = true;
      if (statusEl) {
        statusEl.textContent = `✅ Unlabeled CSV loaded: ${file.name} (${res.n_rows} rows) · Features: ${res.numeric_features.slice(0, 2).join(", ")}`;
      }
      loadClustering();
    } catch (err) {
      state.clCsvText = null;
      if (statusEl) statusEl.textContent = `❌ Rejected: ${err.message}`;
      if (errBanner) {
        errBanner.hidden = false;
        errBanner.innerHTML = `<strong>🛡️ Unlabeled Policy Check Failed:</strong> ${err.message}`;
      }
    }
  });
  document.getElementById("km-k").addEventListener("input", (e) => {
    document.getElementById("km-k-val").textContent = e.target.value;
    loadClustering();
  });
  document.getElementById("km-step-slider").addEventListener("input", (e) => {
    renderKmStep(Number(e.target.value));
  });
  document.getElementById("km-prev").addEventListener("click", () => renderKmStep(state.kmCurrentStep - 1));
  document.getElementById("km-next").addEventListener("click", () => renderKmStep(state.kmCurrentStep + 1));
  const kmPlayBtn = document.getElementById("km-play");
  kmPlayBtn?.addEventListener("click", () => {
    if (state.kmPlayTimer) {
      clearInterval(state.kmPlayTimer);
      state.kmPlayTimer = null;
      kmPlayBtn.textContent = "▶ Play Iterations";
      kmPlayBtn.classList.remove("btn-accent");
      kmPlayBtn.classList.add("btn-primary");
      return;
    }
    let idx = state.kmCurrentStep >= state.kmFigures.length - 1 ? 0 : state.kmCurrentStep;
    renderKmStep(idx);
    kmPlayBtn.textContent = "⏸ Pause";
    kmPlayBtn.classList.remove("btn-primary");
    kmPlayBtn.classList.add("btn-accent");
    state.kmPlayTimer = setInterval(() => {
      idx += 1;
      if (idx >= state.kmFigures.length) {
        clearInterval(state.kmPlayTimer);
        state.kmPlayTimer = null;
        kmPlayBtn.textContent = "▶ Play Iterations";
        kmPlayBtn.classList.remove("btn-accent");
        kmPlayBtn.classList.add("btn-primary");
      } else {
        renderKmStep(idx);
      }
    }, 750);
  });
  document.getElementById("db-eps").addEventListener("input", (e) => {
    document.getElementById("db-eps-val").textContent = Number(e.target.value).toFixed(2);
    loadClustering();
  });
  document.getElementById("db-min").addEventListener("input", (e) => {
    document.getElementById("db-min-val").textContent = e.target.value;
    loadClustering();
  });

  // Challenge Arena listeners
  document.getElementById("arena-task")?.addEventListener("change", syncArenaModelPicker);
  document.getElementById("arena-source")?.addEventListener("change", syncArenaModelPicker);
  document.getElementById("arena-num-models")?.addEventListener("change", applyArenaCountPreset);
  document.getElementById("arena-noise")?.addEventListener("input", (e) => {
    document.getElementById("arena-noise-val").textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById("arena-csv-file")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    state.arenaCsvText = await file.text();
    state.arenaCsvName = file.name;
    const statusEl = document.getElementById("arena-csv-status");
    if (statusEl) statusEl.textContent = `📄 Selected "${file.name}" — click "Authenticate & Compare Models" to verify & run.`;
  });
  document.getElementById("arena-run-btn")?.addEventListener("click", loadBattleArena);

  // Quiz Mode listeners (multi-topic & multi-algorithm)
  document.getElementById("quiz-start-btn")?.addEventListener("click", startSelectedQuiz);
  document.getElementById("quiz-select-all-topics")?.addEventListener("click", () => {
    document.querySelectorAll(".quiz-topic-cb").forEach((cb) => { cb.checked = true; });
    updateQuizSelectionBadge();
  });
  document.getElementById("quiz-clear-sel")?.addEventListener("click", () => {
    document.querySelectorAll(".quiz-topic-cb, .quiz-algo-cb").forEach((cb) => { cb.checked = false; });
    updateQuizSelectionBadge();
  });

  // X-Ray tabs
  document.querySelectorAll("[data-xray]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeXray = btn.dataset.xray;
      document.querySelectorAll("[data-xray]").forEach((b) =>
        b.setAttribute("aria-selected", String(b.dataset.xray === state.activeXray))
      );
      loadXray();
    });
  });

  // Dashboard 4 Primary Action Buttons (Supervised / Unsupervised toggle panels; Arena / Quiz open views)
  const dashTabs = Array.from(document.querySelectorAll("[data-dash-tab]"));
  function activateDashTab(tabBtn, toggleSame = true) {
    const target = tabBtn.dataset.dashTab;
    if (target === "arena") {
      navigateTo("battle-arena");
      return;
    }
    if (target === "quiz") {
      navigateTo("challenge");
      return;
    }
    const targetPanel = document.getElementById(`dash-panel-${target}`);
    const alreadyOpen = targetPanel && !targetPanel.hidden;
    const willOpen = toggleSame ? !alreadyOpen : true;

    dashTabs.forEach((b) => {
      const isThis = b === tabBtn && willOpen;
      b.setAttribute("aria-selected", String(isThis));
      if (b.hasAttribute("aria-expanded")) {
        b.setAttribute("aria-expanded", String(isThis));
      }
    });
    ["supervised", "unsupervised"].forEach((panelKey) => {
      const panel = document.getElementById(`dash-panel-${panelKey}`);
      if (panel) panel.hidden = !(panelKey === target && willOpen);
    });
  }

  dashTabs.forEach((tabBtn, idx) => {
    tabBtn.addEventListener("click", () => activateDashTab(tabBtn, true));
    tabBtn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        dashTabs[(idx + 1) % dashTabs.length].focus();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        dashTabs[(idx - 1 + dashTabs.length) % dashTabs.length].focus();
      }
    });
  });

  // Theme selectors
  applyTheme(getTheme());
  document.querySelectorAll(".theme-select").forEach((sel) => {
    sel.value = getTheme();
    sel.addEventListener("change", (e) => applyTheme(e.target.value));
  });

  // Guided Stepper Navigation for Classification
  document.querySelectorAll("[data-clf-step]").forEach((btn) => {
    btn.addEventListener("click", () => setClfWizardStep(Number(btn.dataset.clfStep)));
  });
  document.querySelectorAll("[data-clf-next]").forEach((btn) => {
    btn.addEventListener("click", () => setClfWizardStep(Number(btn.dataset.clfNext)));
  });
  document.querySelectorAll("[data-clf-prev]").forEach((btn) => {
    btn.addEventListener("click", () => setClfWizardStep(Number(btn.dataset.clfPrev)));
  });

  // Classification Voice Assistant
  const clfPlayBtn = document.getElementById("clf-voice-play-btn");
  const clfPauseBtn = document.getElementById("clf-voice-pause-btn");
  const clfStopBtn = document.getElementById("clf-voice-stop-btn");

  clfPlayBtn?.addEventListener("click", () => {
    const algo = state.clfAlgo || "logistic";
    const text = CONCEPT_EXPLAINERS[algo]?.speech || CONCEPT_EXPLAINERS.logistic.speech;
    speakConcept(text, clfPlayBtn, clfPauseBtn, clfStopBtn);
  });
  clfPauseBtn?.addEventListener("click", () => pauseConceptSpeech(clfPlayBtn, clfPauseBtn));
  clfStopBtn?.addEventListener("click", () => stopConceptSpeech(clfPlayBtn, clfPauseBtn, clfStopBtn));

  // Guided Stepper Navigation for Regression
  document.querySelectorAll("[data-reg-step]").forEach((btn) => {
    btn.addEventListener("click", () => setRegWizardStep(Number(btn.dataset.regStep)));
  });
  document.querySelectorAll("[data-reg-next]").forEach((btn) => {
    btn.addEventListener("click", () => setRegWizardStep(Number(btn.dataset.regNext)));
  });
  document.querySelectorAll("[data-reg-prev]").forEach((btn) => {
    btn.addEventListener("click", () => setRegWizardStep(Number(btn.dataset.regPrev)));
  });

  // Regression Voice Assistant
  const regPlayBtn = document.getElementById("reg-voice-play-btn");
  const regPauseBtn = document.getElementById("reg-voice-pause-btn");
  const regStopBtn = document.getElementById("reg-voice-stop-btn");
  const regSpeechText = "Welcome to Linear and Polynomial Regression! Linear regression finds the single best-fitting straight line that minimizes vertical squared errors between the line and your data points. Polynomial regression adds degree curves for non-linear data. Click Next to choose or drop your data points!";

  regPlayBtn?.addEventListener("click", () => speakConcept(regSpeechText, regPlayBtn, regPauseBtn, regStopBtn));
  regPauseBtn?.addEventListener("click", () => pauseConceptSpeech(regPlayBtn, regPauseBtn));
  regStopBtn?.addEventListener("click", () => stopConceptSpeech(regPlayBtn, regPauseBtn, regStopBtn));

  // Make entire VDSA catalog cards, core hub cards and tool tiles clickable
  document.querySelectorAll(".vdsa-card[data-jump], .core-hub-card[data-jump], .tool-tile[data-jump], [data-jump]").forEach((item) => {
    item.addEventListener("click", (evt) => {
      if (evt.target.closest("button") && evt.target.closest("button") !== item) return;
      navigateTo(item.dataset.jump);
    });
  });
});
