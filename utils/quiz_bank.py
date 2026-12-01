"""
AlgoPlay - Topic-Based Visual & Conceptual Quiz Bank
Contains 6 topics with 10 scenario-based questions each (60 questions total),
plus per-option misconception diagnostics and beginner-friendly concept lessons.
"""

from typing import Dict, List, Any

QUIZ_TOPICS: Dict[str, Dict[str, Any]] = {
    "📈 Linear Regression & Gradient Descent": {
        "description": "Master best-fit lines, OLS squared error areas, outlier sensitivity, R², and rolling down gradient descent cost valleys.",
        "default_nav": "📈 Linear Regression",
        "questions": [
            {
                "id": "lr1",
                "question": "You have a clean straight line of points. Suddenly you drop ONE extreme outlier far below the line. Why does the Ordinary Least Squares (OLS) line tilt sharply toward that single outlier?",
                "options": [
                    "OLS minimizes squared error areas (e²), so a distant outlier creates a giant square that pulls the line toward it",
                    "OLS computes the median of Y values and follows the lowest number",
                    "Linear regression treats every point as a cluster centroid",
                    "Adding any point automatically doubles the slope of the line",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Linear Regression uses the mean/squared distance, not the median — medians are actually resistant to outliers!",
                    "Cluster centroids belong to k-Means Clustering, not Linear Regression.",
                    "A single point only tilts the line proportionally to its squared residual error; it doesn't blindly double the slope.",
                ],
                "concept_lesson": "Think of each error as a square rubber band pulling on the line. Because OLS squares the distance (e × e), an outlier 5x farther away pulls 25x harder!",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "lr2",
                "question": "In the 3D Cost Valley J(w), imagine a ball sitting high up on the right slope where the gradient (slope) is strongly positive. Which direction does Gradient Descent step?",
                "options": [
                    "Left (decreasing weight w) to roll downhill toward the bottom of the valley",
                    "Right (increasing weight w) to climb higher up the hill",
                    "Straight up vertically to jump off the surface",
                    "It stops immediately because the gradient is non-zero",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Going in the direction of a positive slope climbs UPHILL, increasing the error instead of reducing it!",
                    "We update the weight parameter w along the valley axis using w_new = w - α · gradient.",
                    "Gradient Descent only stops when the gradient approaches zero (the flat bottom of the valley).",
                ],
                "concept_lesson": "Gradient Descent always takes a step in the OPPOSITE direction of the slope (w = w - learning_rate × slope) so the ball rolls down to the lowest error!",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "lr3",
                "question": "What happens if you set the Gradient Descent learning rate (α) WAY too huge?",
                "options": [
                    "The ball overshoots the valley floor and bounces higher and higher up the opposite walls (diverges)",
                    "The model converges 100 times more accurately with zero error",
                    "The dataset automatically gets sorted in ascending order",
                    "Linear Regression converts into a Decision Tree",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "A huge step jumps right past the minimum point instead of gently settling at the bottom.",
                    "Learning rate only controls parameter step size during training, not dataset sorting.",
                    "Changing learning rate never alters the model architecture.",
                ],
                "concept_lesson": "Imagine trying to step into a narrow ditch while taking giant 10-meter leaps — you keep jumping clear over the ditch to the other side!",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "lr4",
                "question": "If your regression model has R² = 0.0, what does that tell you visually about your line?",
                "options": [
                    "Your model predicts no better than simply drawing a flat horizontal line at the average Ȳ",
                    "Your model achieved 100% accuracy on every unseen test point",
                    "Every residual error e_i equals zero",
                    "The slope of the line is infinite",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "100% variance explained corresponds to R² = 1.0, not 0.0.",
                    "If all residuals were zero, R² would equal 1.0.",
                    "A horizontal flat line at Ȳ has slope 0, not infinite slope.",
                ],
                "concept_lesson": "R² compares your line against the 'dumbest possible baseline' (just guessing the average Y every time). R² = 0 means your line didn't beat the flat average; R² = 1 means perfect fit!",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "lr5",
                "question": "You fit a degree-12 polynomial curve to 14 noisy data points and hit R² = 0.999 on training data, but terrible error on new points. What happened?",
                "options": [
                    "Overfitting (High Variance): the ultra-bendy curve memorized random noise between points",
                    "Underfitting (High Bias): a degree-12 curve is too simple to bend",
                    "Data leakage from the test set",
                    "Gradient descent failed to take any steps",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Underfitting happens when the curve is too stiff (like a straight line trying to fit a U-shape), not degree-12!",
                    "Memorizing noise on training points causes poor test error even with a completely clean test split.",
                    "The curve clearly fit every training bump tightly, so optimization succeeded too aggressively.",
                ],
                "concept_lesson": "A degree-12 polynomial is like a rollercoaster that twists wildly just to touch every noisy dot. Between dots, it swings off the rails!",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "lr6",
                "question": "How do L1 (Lasso) and L2 (Ridge) regularization protect a regression model from overfitting?",
                "options": [
                    "They add a penalty to the loss function that shrinks oversized weights/slopes, keeping the curve smooth",
                    "They delete 50% of the training dataset randomly",
                    "They force the intercept c to always equal 100",
                    "They replace MSE with Gini Impurity",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Regularization keeps your training samples and instead constrains how extreme the weights can become.",
                    "Intercepts are normally unpenalized and adjust freely to center the data.",
                    "Gini Impurity is used by Classification Decision Trees, not Regularized Regression.",
                ],
                "concept_lesson": "Regularization puts a 'speed limit' on feature weights! L2 shrinks big weights smoothly, while L1 (Lasso) can shrink useless weights all the way to zero.",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "lr7",
                "question": "What does a residual value e_i = y_i - ŷ_i represent on a 2D Linear Regression scatter plot?",
                "options": [
                    "The vertical distance between the real dot (y_i) and the model's predicted line (ŷ_i)",
                    "The horizontal distance along the X-axis between two neighboring dots",
                    "The total number of training samples divided by 2",
                    "The angle of the line in degrees",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Standard OLS Linear Regression measures errors vertically in Y (the target we're predicting), not horizontally in X.",
                    "Residual is a per-point error distance, not a sample count.",
                    "Slope measures tilt; residual measures how much the line missed a specific dot.",
                ],
                "concept_lesson": "Picture dropping a straight vertical string from each dot down (or up) to the line — the length of that string is the residual error e_i!",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "lr8",
                "question": "Why is Feature Scaling (e.g., StandardScaler) helpful when running Gradient Descent on Linear Regression with features like Age (0–100) and Salary (20,000–200,000)?",
                "options": [
                    "It turns an elongated skinny canyon cost surface into a round bowl so Gradient Descent walks straight to the center fast",
                    "It converts continuous numbers into categories",
                    "Without scaling, Ordinary Least Squares cannot be solved mathematically",
                    "It removes all outliers automatically",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Scaling preserves continuous numeric relationships; it only centers and rescales units.",
                    "Closed-form OLS works without scaling, though Gradient Descent struggles badly on unscaled elongated bowls.",
                    "StandardScaler shrinks large scales uniformly; outliers still remain outliers relative to the mean.",
                ],
                "concept_lesson": "Unscaled features stretch the 3D cost valley into a steep, narrow taco shell where the ball zig-zags sideways. Scaling turns it into a smooth round bowl!",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "lr9",
                "question": "When comparing MAE (Mean Absolute Error) vs MSE (Mean Squared Error), which metric punishes big mistakes MUCH more heavily?",
                "options": [
                    "MSE, because squaring errors blows up large distances exponentially (error 10 → 100!)",
                    "MAE, because absolute value multiplies errors by 10",
                    "Both always output the exact same numeric value",
                    "MAE, because it squares every negative number twice",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "MAE just takes |error| without squaring, so an error of 10 only counts as 10 (linearly).",
                    "Whenever errors vary (e.g., 1 vs 5), squaring makes MSE strictly larger than MAE².",
                    "MAE uses absolute value |e|, not squaring.",
                ],
                "concept_lesson": "An error of 2 becomes 4 in MSE, while an error of 10 explodes to 100! That's why MSE hates big outlier mistakes.",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "lr10",
                "question": "Your scatter plot points form a clear U-shaped parabola (y = x²), and you fit a simple straight line (degree 1). What problem is occurring?",
                "options": [
                    "Underfitting (High Bias): a straight line lacks the curvature needed to follow a U-shape",
                    "Overfitting: the line bent too much",
                    "Vanishing Gradients in a 50-layer network",
                    "Zero variance error",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "A degree-1 line cannot bend at all — it's too rigid, which is Underfitting, not Overfitting.",
                    "This is a 1D Linear Regression line, not a deep neural network.",
                    "Even though linear models have low variance, the core issue here is High Bias (wrong shape assumption).",
                ],
                "concept_lesson": "Underfitting is like trying to trace a curvy banana using only a stiff wooden ruler — no matter how you tilt the ruler, it misses the curve!",
                "practice_nav": "📈 Linear Regression",
            },
        ],
    },
    "🌲 Decision Trees, Entropy & Pruning": {
        "description": "Master how root nodes are chosen via Gini/Entropy/MSE, node-by-node splitting, and how to cure Overfitting & Underfitting.",
        "default_nav": "🌲 Decision Tree",
        "questions": [
            {
                "id": "dt1",
                "question": "At the very start (Step 0), how does a Decision Tree decide WHICH feature and threshold becomes the Root Node?",
                "options": [
                    "It checks candidate cuts across features and picks the ONE split that gives the highest drop in impurity/error (Information Gain)",
                    "It always picks the first column in the CSV table alphabetically",
                    "It picks a random number near zero and never tests other cuts",
                    "It calculates Euclidean distance between all points first",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Column order doesn't matter — the tree greedily tests thresholds across ALL available features.",
                    "Random splits aren't used in standard CART/ID3 trees; it systematically picks the highest-gain cut.",
                    "Euclidean distance is used by KNN and k-Means, not Decision Trees.",
                ],
                "concept_lesson": "Think of 20 Questions! If you want to guess an animal fast, you ask the single strongest question first ('Does it live in water?') that cleanly cuts the group in half!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "dt2",
                "question": "What does Gini Impurity = 0.0 (or Entropy = 0.0) mean for a node bucket?",
                "options": [
                    "100% Pure! Every single sample in that bucket belongs to the exact same class (zero confusion)",
                    "Maximum 50/50 chaos — half Class A and half Class B",
                    "The node contains zero training points and failed",
                    "The tree is severely underfitting",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "A 50/50 split gives MAXIMUM impurity (Gini = 0.5, Entropy = 1.0), not 0.0!",
                    "A 0.0 impurity node is a completely pure leaf full of matching class points.",
                    "Pure leaves mean the tree separated those samples cleanly.",
                ],
                "concept_lesson": "Think of a jar of marbles: if all marbles inside are Blue, your surprise/confusion picking one is ZERO (Impurity = 0). If it's 50% Blue and 50% Red, confusion is at maximum!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "dt3",
                "question": "Look at a 2D Classification Decision Tree map. Why are ALL the decision boundaries strictly horizontal and vertical boxes instead of diagonal tilted lines?",
                "options": [
                    "Because each node tests a single feature at a time (e.g., X₁ ≤ 2.5), slicing space parallel to one axis",
                    "Because Scikit-learn doesn't support floating-point numbers",
                    "Because Decision Trees use circular radius ripples",
                    "Because diagonal lines violate Bayes theorem",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Trees handle floats smoothly using thresholds like X <= 2.45; the axis-aligned shape comes from testing 1 feature per node.",
                    "Circular ripples belong to KNN/DBSCAN, not Decision Trees.",
                    "Naive Bayes uses probabilities; SVMs and Logistic Regression draw tilted lines cleanly.",
                ],
                "concept_lesson": "Each condition `Feature 1 <= 3.0` is like slicing a cake strictly straight north-south, while `Feature 2 <= 1.5` slices east-west. Together they build rectangular boxes!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "dt4",
                "question": "In a Regression Decision Tree (predicting house prices), what does the prediction curve look like in 1D?",
                "options": [
                    "A flat staircase (step function) where every leaf outputs the average Y of points inside that interval",
                    "A smooth diagonal straight line",
                    "An S-shaped probability curve between 0 and 1",
                    "A spiral connecting every training point",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "A single smooth tilted line comes from Linear Regression, not a Decision Tree.",
                    "The S-curve belongs to Logistic Regression.",
                    "Trees partition input space into boxes and output a constant average per box — creating flat stairs!",
                ],
                "concept_lesson": "Every leaf bucket in a Regression Tree acts like a flat shelf: anyone who lands in that shelf gets the average price of all houses inside that bucket!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "dt5",
                "question": "You set `max_depth = 10` on a noisy dataset. Your tree hits 100% Training Accuracy, draws tiny boxes around single stray outliers, and Test Accuracy drops to 72%. What is happening?",
                "options": [
                    "Overfitting! The deep tree memorized noisy outliers instead of the real pattern",
                    "Underfitting! You need max_depth = 50",
                    "Perfect balanced generalization",
                    "The dataset lacks numerical features",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Making the tree deeper (50) makes overfitting EVEN WORSE!",
                    "A 28% drop from Train (100%) to Test (72%) is a classic sign of severe Overfitting.",
                    "The tree built deep splits, so numerical features worked fine.",
                ],
                "concept_lesson": "If a student memorizes every typo in a practice exam (100% practice score), they fail when new unseen questions appear on test day (72%)!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "dt6",
                "question": "Which THREE settings help FIX an Overfitting Decision Tree?",
                "options": [
                    "Lower `max_depth`, increase `min_samples_leaf`, and increase pruning (`ccp_alpha`)",
                    "Set `max_depth = 100`, `min_samples_leaf = 1`, `ccp_alpha = 0`",
                    "Duplicate noisy outliers 10 times in the CSV",
                    "Remove the test split completely",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Unlimited depth + 1-sample leaves + zero pruning creates MAXIMUM overfitting!",
                    "Duplicating outliers forces the tree to chase noise even harder.",
                    "Hiding the test split doesn't fix the model — it just hides the problem!",
                ],
                "concept_lesson": "To stop a tree from chasing single stray points: 1) Put a height limit (`max_depth`), 2) Require at least 3-5 friends in every leaf (`min_samples_leaf`), or 3) Trim weak branches (`ccp_alpha`)!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "dt7",
                "question": "What happens if you force `max_depth = 1` (Decision Stump) on a complex moons or spiral dataset?",
                "options": [
                    "Underfitting: the tree makes just 1 straight cut and leaves both classes heavily mixed together",
                    "Severe overfitting with 100 tiny boxes",
                    "The tree learns curved RBF circles automatically",
                    "Training accuracy reaches 100%",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Depth 1 can only ever create 2 leaves (1 single split), never 100 boxes.",
                    "Standard trees only make axis-aligned cuts, never RBF circles.",
                    "On curved moons data, 1 straight line misses roughly 15-25% of points on both train and test sets.",
                ],
                "concept_lesson": "Underfitting means your tree stopped asking questions too early! Giving it a little more depth (like 3 or 4) unlocks the extra cuts needed to follow the shape.",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "dt8",
                "question": "When comparing ID3, C4.5, and CART Decision Tree algorithms, how does CART handle regression vs classification?",
                "options": [
                    "CART builds binary (2-branch YES/NO) trees for BOTH classification (Gini) and regression (MSE)",
                    "CART can only predict yes/no categories and never numbers",
                    "CART builds 10-way multi-splits at every single node",
                    "CART ignores continuous attributes completely",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "CART (Classification And Regression Trees) handles BOTH tasks — that's why Scikit-learn uses CART!",
                    "ID3 can create multi-way splits on categorical features, whereas CART always asks binary YES/NO threshold splits.",
                    "CART smoothly handles continuous numeric features using <= threshold cuts.",
                ],
                "concept_lesson": "CART stands for Classification And Regression Trees. Every fork is always a simple 2-way question: Left if YES (≤ threshold), Right if NO (> threshold)!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "dt9",
                "question": "Suppose you upload a CSV where the target column is `House_Price` ($150,000 to $850,000 continuous floats). Which tree mode should run?",
                "options": [
                    "Regression Tree, because the target contains continuous numeric values rather than fixed categories",
                    "Classification Tree with 500 separate class labels",
                    "k-Means Clustering because houses have prices",
                    "DBSCAN outlier filtering",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Treating every exact dollar price ($243,510 vs $243,515) as an unrelated category throws away numerical closeness!",
                    "You have a labeled target column (`House_Price`) to predict — that's Supervised Learning, not Unsupervised Clustering.",
                    "DBSCAN doesn't predict price targets.",
                ],
                "concept_lesson": "Easy rule of thumb: Categories/Words (`Pass`/`Fail`, `Cat`/`Dog`) → Classification Tree! Continuous numbers (`Price`, `Temperature`, `Score`) → Regression Tree!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "dt10",
                "question": "What does 'Cost-Complexity Pruning' (`ccp_alpha > 0`) actually do after a deep tree is already built?",
                "options": [
                    "Post-pruning: it trims off bottom branches whose tiny impurity gain isn't worth the extra complexity penalty",
                    "It doubles the depth of every leaf automatically",
                    "It deletes the Root Node",
                    "It converts Decision Trees into Support Vector Machines",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Pruning shrinks/simplifies a tree, never expands it deeper.",
                    "Pruning starts from the bottom leaves upward; the Root Node is kept unless the whole tree collapses to 1 constant.",
                    "Pruning keeps the exact tree structure — just trimmer!",
                ],
                "concept_lesson": "Like trimming dead twigs off a garden tree: if a bottom split only rescues 1 noisy point without helping much overall, `ccp_alpha` snips it away!",
                "practice_nav": "🌲 Decision Tree",
            },
        ],
    },
    "📍 Classification (KNN, Logistic, SVM, Naive Bayes)": {
        "description": "Compare distance-based KNN, Sigmoid curves in Logistic Regression, SVM maximum margins & 3D kernels, and Bayes probabilities.",
        "default_nav": "⚡ Support Vector Machine",
        "questions": [
            {
                "id": "cl1",
                "question": "In k-Nearest Neighbors (KNN), what happens visually to the decision boundary when you set K = 1 vs K = 15 on noisy data?",
                "options": [
                    "K = 1 draws jagged isolated islands around single noisy dots (Overfitting); K = 15 draws a smooth, calm boundary",
                    "K = 1 always draws a dead-straight line; K = 15 draws jagged tiny pockets",
                    "Changing K has zero visual impact on the boundary",
                    "K = 15 throws away 15% of the dataset",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "It's the exact opposite! K=1 trusts a single closest neighbor (even if noisy!), while large K averages many neighbors smoothly.",
                    "K controls the voting neighborhood size, which dramatically changes smoothness!",
                    "KNN stores all training data; K only selects how many neighbors vote.",
                ],
                "concept_lesson": "If you ask just 1 random person for directions (K=1), a single confused person misleads you. Asking 15 neighbors (K=15) averages out the noise!",
                "practice_nav": "📍 k-Nearest Neighbors",
            },
            {
                "id": "cl2",
                "question": "Why does KNN fail badly if Feature 1 is Age (20–60) and Feature 2 is Annual Income ($20,000–$150,000) without Feature Scaling?",
                "options": [
                    "Euclidean distance gets dominated 100% by Income differences, completely ignoring Age!",
                    "KNN cannot accept integers over 1,000",
                    "Income automatically turns into the target label",
                    "KNN requires every feature to be binary 0 or 1",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "KNN computes floats cleanly regardless of magnitude, but raw magnitudes hijack distance!",
                    "Features stay features; scaling only normalizes their numerical range.",
                    "KNN handles continuous numbers nicely once scaled to a fair playing field.",
                ],
                "concept_lesson": "A difference of 10 years in Age feels huge to humans, but next to a $5,000 salary difference in Euclidean distance, Age disappears unless you scale both features!",
                "practice_nav": "📍 k-Nearest Neighbors",
            },
            {
                "id": "cl3",
                "question": "Why does Logistic Regression pass its linear score (z = w·x + b) through the S-shaped Sigmoid function?",
                "options": [
                    "To squeeze any score from -∞ to +∞ smoothly into a valid probability between 0 and 1 (0% to 100%)",
                    "To find the widest margin highway between Support Vectors",
                    "To create horizontal and vertical rectangular decision boxes",
                    "To turn regression targets into cluster IDs",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Widest margin highway belongs to SVM, not Logistic Regression.",
                    "Rectangular boxes belong to Decision Trees.",
                    "Cluster IDs belong to Unsupervised Clustering like k-Means.",
                ],
                "concept_lesson": "Probabilities cannot be -50% or +300%! The Sigmoid S-curve politely bends any wild number into the safe zone between 0.0 and 1.0.",
                "practice_nav": "📊 Logistic Regression",
            },
            {
                "id": "cl4",
                "question": "If you lower a Logistic Regression probability threshold from 0.50 down to 0.20, what happens?",
                "options": [
                    "The model flags more points as Class 1 (higher Recall / sensitivity, more positives predicted)",
                    "The model predicts Class 1 much less often",
                    "The Sigmoid S-curve flips upside down",
                    "All data points move physically on the graph",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Lowering the bar to 0.20 makes it EASIER to get labeled Class 1, so more points pass the test!",
                    "The underlying probability curve stays identical — only your cutoff rule shifts!",
                    "Data points never move when you change the decision threshold.",
                ],
                "concept_lesson": "Think of a medical screening test: setting threshold = 0.20 says 'Even a 20% risk flags Positive!' — great for catching every possible case (high Recall), at the cost of some false alarms.",
                "practice_nav": "📊 Logistic Regression",
            },
            {
                "id": "cl5",
                "question": "In a Support Vector Machine (SVM) with 500 points, if you delete 480 points far from the boundary, what happens to the separating line?",
                "options": [
                    "Nothing! The line stays 100% identical because ONLY the Support Vectors along the margin edges define it",
                    "The line shifts dramatically toward the deleted cluster center",
                    "Accuracy drops to 0% immediately",
                    "The margin doubles in width",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Unlike averages or centroids, non-support points exert zero pull on the SVM hyperplane!",
                    "Since the boundary doesn't move, predictions on remaining/unseen points stay identical.",
                    "Margin width is anchored solely by the closest perimeter Support Vectors.",
                ],
                "concept_lesson": "Picture building the widest road possible between two fences. Only the front-row fence posts (Support Vectors) decide where the road fits — houses 5 miles back don't touch the road!",
                "practice_nav": "⚡ Support Vector Machine",
            },
            {
                "id": "cl6",
                "question": "How does the SVM Kernel Trick (e.g., RBF or Polynomial Kernel) separate concentric rings (an inner circle inside an outer ring) that NO straight line in 2D can cut?",
                "options": [
                    "It lifts the 2D points into a higher 3D space (e.g., Z = X₁² + X₂²) where a simple flat 3D sheet slices them cleanly!",
                    "It throws away all inner ring points as noise",
                    "It sorts points by timestamp instead of coordinates",
                    "It computes the average of all circles",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "SVM keeps and separates both classes cleanly — it doesn't delete the inner ring.",
                    "Kernels transform spatial geometry mathematically, not timestamps.",
                    "Averaging circles doesn't separate inner vs outer regions.",
                ],
                "concept_lesson": "Check out the '3D Kernel Trick' tab in AlgoPlay's SVM studio! When points on a table can't be cut with one straight knife stroke, lifting the inner circle upward lets a flat sheet slice cleanly underneath it!",
                "practice_nav": "⚡ Support Vector Machine",
            },
            {
                "id": "cl7",
                "question": "What does lowering the Soft Margin parameter `C` (e.g., C = 0.05 instead of C = 100) do in an SVM?",
                "options": [
                    "Creates a wider, calmer margin road that tolerates a few noisy misclassifications to prevent overfitting",
                    "Forces a super strict, zig-zagging narrow margin that refuses every single error",
                    "Switches the kernel automatically from RBF to k-Means",
                    "Forces all support vectors to equal zero",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "A strict narrow margin refusing any errors happens when C is HUGE (Hard Margin), not small!",
                    "C controls error penalty strength, never switches algorithms.",
                    "Lower C actually includes MORE points inside/near the wider soft margin corridor.",
                ],
                "concept_lesson": "Small C = forgiving coach ('It's okay if 1 noisy dot steps on the road, keep the highway wide!'). Huge C = strict coach ('Zero tolerance, bend the road narrow just to avoid 1 dot!').",
                "practice_nav": "⚡ Support Vector Machine",
            },
            {
                "id": "cl8",
                "question": "Why is the Naive Bayes classifier called 'Naive'?",
                "options": [
                    "Because it assumes all input features are conditionally independent given the class (ignoring correlations between clues)",
                    "Because it ignores class labels completely",
                    "Because it guesses predictions at random 50% of the time",
                    "Because it cannot calculate probabilities",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Naive Bayes is supervised and directly computes priors and likelihoods from class labels.",
                    "It uses exact Bayes probability math, not random guessing.",
                    "It is explicitly a probabilistic model outputting posterior probabilities!",
                ],
                "concept_lesson": "Even though 'Tall height' and 'Heavy weight' often go together, Naive Bayes naively multiplies P(Tall|Athlete) × P(Heavy|Athlete) as two independent clues — and shockingly often works super fast!",
                "practice_nav": "🎲 Naive Bayes",
            },
            {
                "id": "cl9",
                "question": "If you have an imbalanced dataset (99% Benign, 1% Malignant) and your classifier always guesses 'Benign', it gets 99% Accuracy! Which metrics expose this trick immediately?",
                "options": [
                    "Confusion Matrix, Recall, and F1-Score (since Recall for Malignant is 0%!)",
                    "Training Accuracy alone",
                    "Counting total rows in the CSV",
                    "Setting K = 1000",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Accuracy looks deceptively awesome (99%) even when every cancer case is missed!",
                    "Row counts don't evaluate classifier error types.",
                    "Changing K doesn't measure performance if you still check only Accuracy.",
                ],
                "concept_lesson": "Accuracy can lie on imbalanced data! Always check the Confusion Matrix and Recall/F1-Score to make sure your model isn't just ignoring the rare class.",
                "practice_nav": "📍 k-Nearest Neighbors",
            },
            {
                "id": "cl10",
                "question": "Why does ROC-AUC evaluate a classifier better than a single hard cutoff when you haven't picked a decision threshold yet?",
                "options": [
                    "ROC-AUC tests ALL probability thresholds from 0 to 1, measuring how well the model ranks positives above negatives overall",
                    "ROC-AUC only checks threshold = 0.50",
                    "ROC-AUC measures training runtime in milliseconds",
                    "ROC-AUC converts regression numbers into strings",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Testing only 0.50 gives one single Confusion Matrix, whereas ROC sweeps every possible threshold!",
                    "AUC stands for Area Under the ROC Curve (True Positive Rate vs False Positive Rate), not runtime.",
                    "ROC-AUC works on binary classification probabilities.",
                ],
                "concept_lesson": "An AUC of 1.0 means every positive example ranked higher in probability than every negative example — no matter where you put your slider, it separates cleanly!",
                "practice_nav": "📊 Logistic Regression",
            },
        ],
    },
    "🎯 Unsupervised Clustering (k-Means & DBSCAN)": {
        "description": "Master label-free grouping: centroid gravitation in k-Means, choosing K, vs density circles and noise detection in DBSCAN.",
        "default_nav": "🎯 k-Means Clustering",
        "questions": [
            {
                "id": "clu1",
                "question": "During each iteration of Lloyd's k-Means algorithm, what are the TWO repeating steps that make centroids 'dance' into the center of groups?",
                "options": [
                    "1) Assign each dot to its nearest centroid flag, then 2) Move each flag to the average position (mean) of its claimed dots",
                    "1) Train a Decision Tree, then 2) Compute a Sigmoid curve",
                    "1) Delete outliers, then 2) Multiply coordinates by -1",
                    "1) Label every dot with Gini impurity, then 2) Prune edges",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Decision Trees and Sigmoids are supervised models that require known labels; clustering has no labels!",
                    "k-Means never deletes outliers (in fact outliers pull k-Means centroids off-center!).",
                    "Gini impurity and pruning belong to Decision Trees.",
                ],
                "concept_lesson": "Imagine placing K pizza shops on a map: first customers walk to their closest shop (Assign), then each shop relocates to the average center of its customers (Update Mean)!",
                "practice_nav": "🎯 k-Means Clustering",
            },
            {
                "id": "clu2",
                "question": "Look at an 'Interleaved Moons' or 'Concentric Circles' dataset. Why does k-Means fail to separate the two crescent moons cleanly?",
                "options": [
                    "k-Means uses straight Voronoi distance from central points, slicing blindly through curved shapes as round spheres",
                    "k-Means refuses to run on 2D coordinates",
                    "k-Means always forces K = 100 clusters",
                    "Because moons require supervised text targets",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "k-Means runs happily on 2D coordinates — the issue is geometry (circular Voronoi regions vs curved crescent moons)!",
                    "You explicitly choose K (e.g., K=2).",
                    "Clustering works purely on coordinates without targets — DBSCAN handles moons effortlessly!",
                ],
                "concept_lesson": "k-Means only draws straight perpendicular borders between flags (round territories). To follow curvy snakes or crescent moons, you need density-following DBSCAN!",
                "practice_nav": "🎯 k-Means Clustering",
            },
            {
                "id": "clu3",
                "question": "In DBSCAN, what happens to an isolated point way out in empty space that has fewer than `min_samples` neighbors inside its ε radius?",
                "options": [
                    "DBSCAN smartly refuses to include it in any group and labels it as Noise / Outlier (label -1)",
                    "DBSCAN drags the entire cluster out to chase that outlier",
                    "DBSCAN throws an infinite loop crash",
                    "It forces the point to become a Core Point anyway",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Dragging centroids toward outliers happens in k-Means, NOT DBSCAN!",
                    "DBSCAN simply skips marking it as a cluster and puts it in Noise (-1).",
                    "Only points with >= min_samples neighbors inside radius ε qualify as Core Points.",
                ],
                "concept_lesson": "Think of DBSCAN as a party finder: crowded groups become clusters, friends standing at the edge of the party are Border points, and a lone wolf far away is labeled Noise!",
                "practice_nav": "🔍 DBSCAN",
            },
            {
                "id": "clu4",
                "question": "What is the key difference between a 'Core Point' and a 'Border Point' in DBSCAN?",
                "options": [
                    "A Core Point has ≥ min_samples neighbors inside its ε circle; a Border Point has fewer neighbors itself, but sits inside a Core Point's circle",
                    "Core points are always deleted; Border points become cluster centers",
                    "Border points have infinite neighbors; Core points have zero",
                    "There is zero difference between them",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Core points are the backbone forming the cluster! Neither is deleted.",
                    "It's the opposite: Core points live in dense crowds (many neighbors); Border points sit at the quieter edges.",
                    "Only Core points can expand a cluster further outward; Border points end the chain.",
                ],
                "concept_lesson": "Core Points are popular party hubs (lots of people nearby) that keep spreading the cluster chain. Border Points just catch the edge of the hub without spreading further!",
                "practice_nav": "🔍 DBSCAN",
            },
            {
                "id": "clu5",
                "question": "If you increase DBSCAN's neighborhood radius `ε` (epsilon) way too much, what usually happens?",
                "options": [
                    "Nearby separate clusters merge together into one giant blob!",
                    "Every single point becomes Noise (-1)",
                    "The dataset turns into supervised classes",
                    "Clusters split into 1-point micro clusters",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Everything turns into Noise when ε is TOO TINY (so no point finds enough neighbors), not too big!",
                    "DBSCAN remains completely unsupervised.",
                    "Tiny ε splits/isolates points; huge ε merges everything together!",
                ],
                "concept_lesson": "Epsilon is your reach distance! If everyone holds hands across a tiny room (huge ε), separate friend groups suddenly merge into one giant circle!",
                "practice_nav": "🔍 DBSCAN",
            },
            {
                "id": "clu6",
                "question": "What major advantage does DBSCAN have over k-Means when exploring a mystery dataset?",
                "options": [
                    "You DON'T need to guess the number of clusters K in advance, AND it detects weird non-spherical shapes & noise!",
                    "DBSCAN automatically computes OLS R² accuracy",
                    "DBSCAN runs infinitely fast without checking distances",
                    "DBSCAN guarantees all clusters have the exact same sample count",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "R² is a supervised regression metric, inapplicable to unsupervised clustering.",
                    "DBSCAN checks neighborhood distances; its main superpower is shape freedom + auto-finding cluster count.",
                    "Clusters in DBSCAN can vary wildly in both size and shape.",
                ],
                "concept_lesson": "With k-Means, you must tell it K=3 or K=4 upfront. DBSCAN walks through the density neighborhoods and discovers how many clusters naturally exist on its own!",
                "practice_nav": "🔍 DBSCAN",
            },
            {
                "id": "clu7",
                "question": "How does the 'Elbow Method' help you pick a good K for k-Means Clustering?",
                "options": [
                    "You plot Inertia (within-cluster distance error) vs K and look for the 'elbow bend' where adding more clusters stops helping much",
                    "You always set K equal to the number of rows",
                    "You pick whichever K gives the highest R² training error",
                    "You choose K based on the CSV filename length",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Setting K = number of rows puts every single point in its own pointless 1-point cluster (Inertia = 0).",
                    "Inertia decreases monotonically as K grows; we look for diminishing returns at the elbow bend, not highest error.",
                    "Elbow Method relies on geometric inertia curves, not filenames.",
                ],
                "concept_lesson": "Adding clusters always lowers distance error, just like buying more pizza shops always shortens walks. The 'Elbow' is the sweet spot right before extra shops become overkill!",
                "practice_nav": "🎯 k-Means Clustering",
            },
            {
                "id": "clu8",
                "question": "Why can running k-Means twice with random initial centroids occasionally give slightly different clusters?",
                "options": [
                    "Random starting positions can trap centroids in a suboptimal local valley (solved by k-Means++ or multiple restarts `n_init`)",
                    "Because k-Means mutates the dataset randomly after each epoch",
                    "Because Python reverses lists every Tuesday",
                    "Because k-Means uses Gini Impurity",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Your input dataset coordinates stay fixed; only the initial starting flags move!",
                    "Computers are deterministic given an init seed; poor initial flag placement causes local minima.",
                    "Gini Impurity belongs to Decision Trees.",
                ],
                "concept_lesson": "If two centroids accidentally spawn right next to each other inside one big cloud, one might get stuck splitting half a cloud while two separate clouds get merged. `k-Means++` spreads initial flags smartly!",
                "practice_nav": "🎯 k-Means Clustering",
            },
            {
                "id": "clu9",
                "question": "How does Hierarchical Agglomerative Clustering build its 'Dendrogram' family tree?",
                "options": [
                    "Bottom-up: every point starts as its own tiny cluster, and the closest pairs repeatedly merge together until one big root remains",
                    "Top-down: it predicts regression targets using Sigmoid curves",
                    "It draws horizontal and vertical decision tree boxes using target labels",
                    "It drops a ball down a gradient descent valley",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Sigmoid curves are for supervised Logistic Regression.",
                    "Agglomerative clustering is unsupervised (no target labels!) and merges bottom-up by proximity.",
                    "Agglomerative clustering uses linkage distances, not gradient descent.",
                ],
                "concept_lesson": "Picture organizing a reunion photo: first stand next to your twin (closest pair merge), then join your siblings, then cousins, until the whole family forms one tree (Dendrogram)!",
                "practice_nav": "🎯 k-Means Clustering",
            },
            {
                "id": "clu10",
                "question": "True or False: In k-Means Clustering, you need a labeled target column `Y` (like Pass/Fail) before the algorithm can group points.",
                "options": [
                    "False! k-Means is Unsupervised Learning — it discovers hidden spatial groups purely from input coordinates X",
                    "True! Without Y labels k-Means throws a math error",
                    "True, unless you use a Regression Decision Tree",
                    "False only if K = 2",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Finding patterns without any Y labels is the literal definition of Unsupervised Learning!",
                    "Trees are supervised; k-Means never expects Y labels for any K.",
                    "Whether K=2 or K=10, k-Means never uses Y labels.",
                ],
                "concept_lesson": "Supervised = learning with answer flashcards (X and Y). Unsupervised (Clustering) = handing someone a box of unlabeled mixed LEGO bricks and asking them to sort similar pieces into piles!",
                "practice_nav": "🎯 k-Means Clustering",
            },
        ],
    },
    "📊 Model Evaluation, Metrics & Preprocessing": {
        "description": "Master Confusion Matrices, Precision vs Recall, F1-Score, ROC-AUC, Cross-Validation, Data Leakage, Scaling, and Missing Data.",
        "default_nav": "⚔️ Model Battle Arena",
        "questions": [
            {
                "id": "ev1",
                "question": "In a spam detector, flagging a super important job-offer email as 'Spam' (so the user misses it!) is what type of Confusion Matrix error?",
                "options": [
                    "False Positive (Type I Error): the model cried wolf on a genuine safe email",
                    "False Negative (Type II Error): spam slipped into the inbox",
                    "True Positive: correctly caught junk spam",
                    "True Negative: correctly kept real email",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "False Negative is when a real spam email sneaks through unflagged as safe.",
                    "True Positive means the predicted Spam actually WAS spam.",
                    "True Negative means the normal email stayed in the Primary inbox.",
                ],
                "concept_lesson": "False Positive = False Alarm! Positive means the alarm rang (flagged Spam); False means it shouldn't have rung. Minimize False Positives with high Precision!",
                "practice_nav": "📊 Logistic Regression",
            },
            {
                "id": "ev2",
                "question": "For a deadly disease screening test where missing a sick patient could be fatal, which metric matters MOST?",
                "options": [
                    "Recall (Sensitivity): catch as many real positive sick cases as humanly possible",
                    "Precision only",
                    "Training speed in milliseconds",
                    "Mean Squared Error (MSE)",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "High Precision alone could mean testing only 1 obvious patient carefully while missing 99 others!",
                    "Speed doesn't save lives if sick patients walk away undetected (False Negatives).",
                    "MSE evaluates continuous regression numbers, not medical disease screening.",
                ],
                "concept_lesson": "Think of Recall as 'Out of all truly sick patients, how many did we rescue?' If Recall = 100%, ZERO sick patients slipped past our test!",
                "practice_nav": "📊 Logistic Regression",
            },
            {
                "id": "ev3",
                "question": "Why does the F1-Score use the Harmonic Mean instead of a regular simple average between Precision and Recall?",
                "options": [
                    "Harmonic Mean heavily punishes extreme imbalance — you only get a high F1 if BOTH Precision AND Recall are strong!",
                    "Simple average can output negative numbers",
                    "Harmonic Mean forces Accuracy to 100%",
                    "F1-Score ignores False Positives completely",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Both Precision and Recall lie in [0, 1], so simple average can't be negative.",
                    "F1 evaluates Precision/Recall balance independently of Accuracy.",
                    "Precision directly depends on False Positives (`TP / (TP + FP)`), so F1 penalizes False Positives too!",
                ],
                "concept_lesson": "Suppose Recall = 1.0 but Precision = 0.02 (yelling 'positive!' at everyone). Simple average looks decent (0.51), while Harmonic Mean F1 exposes the cheat with a terrible ~0.04!",
                "practice_nav": "⚔️ Model Battle Arena",
            },
            {
                "id": "ev4",
                "question": "You want to fill missing values (NaNs) in Age using the median age. What is the ONLY leak-free workflow?",
                "options": [
                    "Split Train/Test first, compute median on Training data ONLY, then fill both Train and Test using that Training median!",
                    "Compute median on the entire CSV before splitting",
                    "Compute Test median separately on Test rows alone",
                    "Replace missing ages with 9999",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Using the full CSV peeks at Test rows' distribution (Data Leakage!).",
                    "In production, single incoming patients don't have a batch median — your pipeline must use the learned Training statistic!",
                    "Replacing with an extreme number like 9999 distorts means, distances, and slopes badly.",
                ],
                "concept_lesson": "Treat Test data like a sealed future exam envelope! Learn every statistic (scaler mean, imputer median) strictly inside the Training room, then apply blindly to Test.",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "ev5",
                "question": "How should you convert a nominal categorical column like `City = ['Lahore', 'Karachi', 'Islamabad']` (with NO natural order) into numbers for Linear Regression / SVM?",
                "options": [
                    "One-Hot Encoding (separate 0/1 binary columns per city) so the model doesn't invent fake math order!",
                    "Ordinal Encoding (`Lahore=1, Karachi=2, Islamabad=3`) and feed directly into Linear Regression",
                    "Multiply string lengths by 10",
                    "Drop all categorical data always",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Numbers 1, 2, 3 trick Linear Regression/SVM into thinking `Islamabad > Lahore` or `(Lahore + Islamabad)/2 = Karachi`!",
                    "Word length has nothing to do with geographic/categorical identity.",
                    "City might be one of your strongest features — One-Hot Encoding preserves it cleanly!",
                ],
                "concept_lesson": "Only use 1, 2, 3 numbers for ORDERED sizes (`Small < Medium < Large`). For unordered categories (`Red`, `Blue`, `Green`), give each its own fair on/off switch via One-Hot Encoding!",
                "practice_nav": "⚔️ Model Battle Arena",
            },
            {
                "id": "ev6",
                "question": "Which statement describes K-Fold Cross-Validation accurately?",
                "options": [
                    "Splits training data into K equal slices, rotates which slice acts as validation K times, and averages scores for reliability",
                    "Trains K different unrelated models on the exact same test set",
                    "Automatically sets K in k-Nearest Neighbors",
                    "Deletes K% of outliers from the CSV",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Cross-Validation rotates folds inside the training data to test stability across every subset.",
                    "Don't confuse K in K-Fold CV (number of splits) with K in KNN (neighbors) or K in k-Means (clusters)!",
                    "CV evaluates stability; it doesn't delete outliers.",
                ],
                "concept_lesson": "Instead of gambling on one lucky train/test split, 5-Fold Cross-Validation gives EVERY part of the data a fair turn acting as the unseen test quiz!",
                "practice_nav": "⚔️ Model Battle Arena",
            },
            {
                "id": "ev7",
                "question": "Look at a Battle Arena leaderboard: Model A gets Train Accuracy = 99% and Test Accuracy = 71%. Model B gets Train = 91% and Test = 90%. Which model should you deploy?",
                "options": [
                    "Model B! Smaller Generalization Gap (1%) and much higher unseen Test score (90%)",
                    "Model A, because 99% Train score is higher",
                    "Neither — pick whichever took longer to train",
                    "Model A, because a 28% gap means zero variance",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Model A memorized training noise (severe Overfitting) and collapses on real unseen users!",
                    "Slow training time doesn't make predictions accurate.",
                    "A big Train-minus-Test gap is the classic signature of HIGH variance (overfitting), not zero variance!",
                ],
                "concept_lesson": "Judge a model by how it performs on UNSEEN test data (and keep Train vs Test close together!). Memorizing practice sheets doesn't help on real-world users.",
                "practice_nav": "⚔️ Model Battle Arena",
            },
            {
                "id": "ev8",
                "question": "When is Min-Max Scaling `[0, 1]` sensitive compared to Standardization (`Z-score: (x - mean)/std`)?",
                "options": [
                    "Min-Max squishes all normal points into a tiny sliver near 0 if ONE extreme outlier sits way out at 10,000!",
                    "Standardization always forces values between 0 and 1",
                    "Min-Max cannot transform negative numbers",
                    "Standardization converts floats to text labels",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Z-score centers around mean=0, std=1 (unbounded tails), whereas Min-Max strictly clamps to [0, 1].",
                    "Min-Max shifts negatives smoothly cleanly using `(x - min)/(max - min)`.",
                    "Both preserve continuous floating-point values.",
                ],
                "concept_lesson": "If 99 people have salaries $2k–$5k and 1 billionaire walks in ($1B), Min-Max squeezes all 99 people into `0.000001..0.000005`! Standardization handles outliers much more gracefully.",
                "practice_nav": "📍 k-Nearest Neighbors",
            },
            {
                "id": "ev9",
                "question": "Why does Scikit-learn stratify (`stratify=y`) during `train_test_split` for classification?",
                "options": [
                    "To guarantee Train and Test splits keep the exact same class percentages (super vital when a class is rare!)",
                    "To sort rows alphabetically by target class",
                    "To balance 50/50 classes by fabricating fake duplicate rows",
                    "To convert multi-class targets to binary",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Stratification preserves proportions while still shuffling randomly.",
                    "Stratification keeps original counts untouched (no oversampling/duplication).",
                    "Stratification preserves all classes cleanly (binary or multi-class).",
                ],
                "concept_lesson": "If your dataset has only 5% rare fraud cases, a sloppy unstratified random split might put ZERO fraud cases into the test set! `stratify=y` ensures both sets have 5%.",
                "practice_nav": "⚔️ Model Battle Arena",
            },
            {
                "id": "ev10",
                "question": "On a ROC curve, what does a curve hugging the TOP-LEFT corner `(FPR=0, TPR=1)` represent?",
                "options": [
                    "An ideal near-perfect classifier (100% True Positives caught with 0% False Alarms!)",
                    "A completely broken random coin-flip model",
                    "Severe underfitting below chance",
                    "An unsupervised clustering algorithm",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "A random coin-flip runs diagonally along the center line (AUC = 0.50).",
                    "Points below the diagonal predict worse than random guessing.",
                    "ROC curves evaluate probabilistic supervised classifiers.",
                ],
                "concept_lesson": "Up is GOOD (catching real positives = TPR), Right is BAD (false alarms = FPR). So the top-left corner `(0 false alarms, 100% catches)` is perfection (`AUC = 1.0`)!",
                "practice_nav": "📊 Logistic Regression",
            },
        ],
    },
    "🏆 Full Course Mega Mix": {
        "description": "Test your complete intuition across our core studied models — Regression, Trees, Classification, Clustering, Evaluation & Ensembles!",
        "default_nav": "🏠 Home Dashboard",
        "questions": [
            {
                "id": "mx1",
                "question": "You want a model that predicts House Price ($), explains exact IF-ELSE rules to your manager, and doesn't need feature scaling. Best pick?",
                "options": [
                    "Regression Decision Tree (or Random Forest)",
                    "k-Means Clustering",
                    "DBSCAN",
                    "Logistic Regression Classifier",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "k-Means is unsupervised and cannot predict prices.",
                    "DBSCAN finds spatial density groups, not continuous prices.",
                    "Logistic Regression outputs class probabilities (0..1), not dollar prices.",
                ],
                "concept_lesson": "Decision Trees shine when you want transparent IF-ELSE rules AND don't want to worry about feature scaling, working seamlessly for both Regression and Classification!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "mx2",
                "question": "Which statement correctly links Bias, Variance, Underfitting, and Overfitting?",
                "options": [
                    "Too simple (Underfitting) = High Bias; memorizing noise (Overfitting) = High Variance",
                    "Overfitting = High Bias; Underfitting = High Variance",
                    "High Bias always gives 100% Training Score",
                    "Variance measures the mean Y value of a dataset",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Bias is rigid wrong-assumption error (too simple); Variance is wiggly sensitivity to training noise (too complex)!",
                    "High Bias causes poor accuracy even on training data.",
                    "Model Variance measures how wildly predictions wobble if trained on slightly different sample noise.",
                ],
                "concept_lesson": "Bias = stubbornness (straight ruler on a curvy road). Variance = jumpiness (rollercoaster chasing every noisy pebble). Aim right in the sweet spot between them!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "mx3",
                "question": "Why must you NEVER fit your `StandardScaler` on the combined Train + Test dataset before splitting?",
                "options": [
                    "Data Leakage! Test set mean and variance sneak into training, making test scores look artificially optimistic",
                    "Because StandardScaler deletes the test rows",
                    "Because Scikit-learn blocks calling fit() twice",
                    "It converts strings into NaNs",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "StandardScaler transforms values without deleting rows.",
                    "You fit on Train ONLY, then call transform() on Test — totally supported!",
                    "StandardScaler scales numerical arrays cleanly.",
                ],
                "concept_lesson": "Peeking at future exam data's mean/spread during study prep is cheating (Data Leakage)! Always split Train/Test FIRST, fit scaler on Train, and only transform Test.",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "mx4",
                "question": "What does an Ensemble Random Forest do to cure a single deep Decision Tree's Overfitting problem?",
                "options": [
                    "Bagging: trains many independent trees on random bootstrap subsets & random features, then averages/votes their answers to cancel out noise!",
                    "Trains one giant tree with depth = 1,000",
                    "Uses DBSCAN to erase all leaves",
                    "Replaces all trees with one Linear Regression line",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "One super-deep tree overfits badly; averaging a crowd of diverse trees cancels random errors!",
                    "Random Forest doesn't run DBSCAN.",
                    "Random Forests remain ensembles of Decision Trees.",
                ],
                "concept_lesson": "Ask 1 overconfident tree and it might chase noise. Ask a 'Forest Committee' of 100 slightly different trees to vote together, and individual mistakes cancel out!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "mx5",
                "question": "How does Boosting (e.g., XGBoost / Gradient Boosting) differ fundamentally from Bagging (Random Forest)?",
                "options": [
                    "Bagging trains trees independently in parallel; Boosting trains trees SEQUENTIALLY where each new tree focuses on fixing the previous trees' mistakes!",
                    "Boosting uses K-Means instead of trees",
                    "Bagging cannot handle classification",
                    "Boosting throws away the training set after Tree #1",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Gradient Boosting/XGBoost sequentially builds additive Decision Trees!",
                    "Bagging handles both classification and regression cleanly.",
                    "Boosting iteratively computes residuals on the training set at every step.",
                ],
                "concept_lesson": "Bagging = 50 students taking the test independently and voting. Boosting = a relay team where Student 2 studies ONLY the questions Student 1 got wrong!",
                "practice_nav": "🌲 Decision Tree",
            },
            {
                "id": "mx6",
                "question": "You want to find tightly packed customer hubs AND automatically ignore weird fake bot accounts sitting far away in empty space. Pick the best clustering algorithm:",
                "options": [
                    "DBSCAN, because isolated low-density bots automatically get flagged as Noise (-1)",
                    "k-Means with K = 2, because k-Means deletes bots",
                    "Linear Regression",
                    "Single-neuron Perceptron",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "k-Means never flags noise — worse, extreme bots drag k-Means centroids off course!",
                    "Linear Regression is supervised and expects a numeric target Y.",
                    "Perceptron requires labeled classification targets.",
                ],
                "concept_lesson": "Whenever your unlabeled dataset has weird shapes or noisy outliers that shouldn't pollute real clusters, DBSCAN's density check is your hero!",
                "practice_nav": "🔍 DBSCAN",
            },
            {
                "id": "mx7",
                "question": "Cross-Validation (e.g., 5-Fold CV) takes longer than a single train-test split. Why do ML engineers still rely on it?",
                "options": [
                    "A single random split might get lucky or unlucky; 5-Fold CV tests on every slice and averages performance for a reliable estimate",
                    "5-Fold CV automatically doubles the CSV size",
                    "It eliminates the need for algorithms",
                    "It increases training speed by 5x",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "CV splits existing rows fairly without fabricating new fake data.",
                    "You still train your algorithm 5 times across folds.",
                    "Running 5 folds takes ~5x longer, trading compute for reliable stability!",
                ],
                "concept_lesson": "Instead of judging a student on one 10-question pop quiz (which could be weirdly easy/hard), 5-Fold CV averages 5 fair quizzes covering the whole book!",
                "practice_nav": "📈 Linear Regression",
            },
            {
                "id": "mx8",
                "question": "You drop a test point onto a 2D map, and it's surrounded inside a circle by 2 Pink dots and 1 Blue dot (with K=3). Which algorithm simply counts those 3 votes?",
                "options": [
                    "k-Nearest Neighbors (KNN)",
                    "Logistic Regression",
                    "Linear Regression",
                    "Q-Learning",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Logistic Regression uses a global Sigmoid hyperplane rather than counting nearby sample votes.",
                    "Linear Regression outputs continuous numbers along a fit line/curve.",
                    "Q-Learning is sequential decision-making for rewards.",
                ],
                "concept_lesson": "'Tell me who your K closest neighbors are, and I'll tell you what class you belong to!' Pure lazy geometric voting.",
                "practice_nav": "📍 k-Nearest Neighbors",
            },
            {
                "id": "mx9",
                "question": "What transforms an impossible non-linear 2D concentric circle classification task into an easy flat plane cut in SVM?",
                "options": [
                    "An RBF or Polynomial Kernel lifting points into a higher 3D dimension",
                    "Dropping feature 2 and using only 1D",
                    "Setting Max Depth = 1 in a Decision Tree",
                    "Adding 50 outliers to the origin",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "Flattening 2D down to 1D still leaves the inner circle trapped inside the outer ring!",
                    "Depth 1 can only make one straight vertical/horizontal cut.",
                    "Adding noise makes separation harder, not linearly separable!",
                ],
                "concept_lesson": "Remember the 3D Kernel Trick: when circles overlap on a flat sheet of paper, lift the inner points up along Z = X₁² + X₂² and slice cleanly with a horizontal card!",
                "practice_nav": "⚡ Support Vector Machine",
            },
            {
                "id": "mx10",
                "question": "Which fast probabilistic classifier multiplies feature Gaussian bell-curve likelihoods with class priors under an independence assumption?",
                "options": [
                    "Gaussian Naive Bayes",
                    "OLS Linear Regression",
                    "k-Means Clustering",
                    "DBSCAN",
                ],
                "correct_idx": 0,
                "wrong_reasons": [
                    "Correct!",
                    "OLS fits continuous numbers with a straight line rather than Bayes probabilities.",
                    "k-Means groups unlabeled data by centroid distance.",
                    "DBSCAN groups unlabeled spatial data by epsilon neighborhood density.",
                ],
                "concept_lesson": "Naive Bayes treats every feature as an independent clue and applies Bayes Theorem: Posterior ∝ Prior × Likelihood(Feature 1) × Likelihood(Feature 2)!",
                "practice_nav": "🎲 Naive Bayes",
            },
        ],
    },
}


def get_topic_names() -> List[str]:
    """Returns ordered list of available quiz topics."""
    return list(QUIZ_TOPICS.keys())


def get_topic_quiz(topic_name: str) -> Dict[str, Any]:
    """Retrieves full quiz dictionary (10 questions + metadata) for a chosen topic."""
    return QUIZ_TOPICS[topic_name]


def get_quiz_algorithms() -> List[Dict[str, Any]]:
    """Returns available algorithm tags across the 60-question bank with counts."""
    counts: Dict[str, int] = {}
    for meta in QUIZ_TOPICS.values():
        for q in meta.get("questions", []):
            nav = q.get("practice_nav", "")
            if nav:
                counts[nav] = counts.get(nav, 0) + 1
    ordered = [
        "📈 Linear Regression",
        "📊 Logistic Regression",
        "🌲 Decision Tree",
        "📍 k-Nearest Neighbors",
        "⚡ Support Vector Machine",
        "🎲 Naive Bayes",
        "🎯 k-Means Clustering",
        "🔍 DBSCAN",
        "⚔️ Model Battle Arena",
    ]
    return [
        {"name": name, "count": counts.get(name, 0)}
        for name in ordered
        if counts.get(name, 0) > 0
    ]


def get_quiz_questions_filtered(
    topics: List[str] = None,
    algorithms: List[str] = None,
    limit: int = None,
) -> List[Dict[str, Any]]:
    """
    Collects questions matching any selected topics and/or algorithms without duplicates.
    """
    selected_topics = set(topics or [])
    selected_algos = set(algorithms or [])
    collected: List[Dict[str, Any]] = []
    seen_ids = set()

    for topic_name, meta in QUIZ_TOPICS.items():
        for q in meta.get("questions", []):
            qid = q["id"]
            if qid in seen_ids:
                continue
            matches_topic = topic_name in selected_topics
            matches_algo = q.get("practice_nav") in selected_algos
            if matches_topic or matches_algo:
                seen_ids.add(qid)
                item = dict(q)
                item["source_topic"] = topic_name
                collected.append(item)

    if limit and limit > 0:
        collected = collected[:limit]
    return collected


def find_question_by_id(qid: str) -> Dict[str, Any]:
    """Looks up a question dict by its unique ID across all quiz topics."""
    for topic_name, meta in QUIZ_TOPICS.items():
        for q in meta.get("questions", []):
            if q.get("id") == qid:
                item = dict(q)
                item["source_topic"] = topic_name
                return item
    raise KeyError(f"Unknown question ID: {qid}")
