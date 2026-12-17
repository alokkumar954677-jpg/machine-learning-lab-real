import { MathTopic } from '../types';

export const MATH_TOPICS: MathTopic[] = [
  // ==================== 1. ALGEBRA ====================
  {
    id: 'math-alg-linear-eq',
    branch: 'algebra',
    branchLabel: 'Algebra',
    title: 'Variables, Functions & Linear Equations',
    whyNeeded: 'Linear equations form the skeleton of Linear Regression, Logistic Regression log-odds, and SVM hyperplanes.',
    plainEnglish: 'A variable is a changing input (x) and a constant is a fixed offset (b). A linear equation y = mx + b draws a straight line whose slope m stays steady everywhere.',
    everydayExample: 'Taxi fare: ₹30 base charge (b) + ₹15 per km (m) × distance (x).',
    formulaLatex: 'y = m x + b \\quad \\text{or} \\quad f(x) = w_1 x_1 + w_2 x_2 + b',
    symbols: [
      { symbol: 'x', meaning: 'Input variable (feature)' },
      { symbol: 'm', meaning: 'Slope / rate of change' },
      { symbol: 'b', meaning: 'Constant y-intercept' },
    ],
    derivationSteps: [
      'A linear function preserves constant rate of change: Δy / Δx = m everywhere.',
      'Setting x = 0 reveals the vertical starting value y(0) = b.',
      'For d features, we generalize mx + b into the hyperplane w₁x₁ + ... + w_dx_d + b.',
    ],
    numericalExample: {
      problem: 'Given y = 4x + 10, find y at x = 3 and x = 5.',
      steps: [
        { label: 'Substitute x = 3', calculation: 'y = 4(3) + 10 = 12 + 10', meaning: 'Base 10 plus 3 steps of 4 gives 22.' },
        { label: 'Substitute x = 5', calculation: 'y = 4(5) + 10 = 20 + 10', meaning: 'Output increases by 4×2 = 8 when x grows by 2.' },
      ],
      finalAnswer: 'y(3) = 22, y(5) = 30',
    },
    mlConnection: 'Every weight in Linear/Logistic Regression acts as a slope m along its feature axis.',
    pythonCode: `def linear_fn(x, m=4, b=10):
    return m * x + b
print("x=3:", linear_fn(3), "| x=5:", linear_fn(5))`,
    pythonOutput: `x=3: 22 | x=5: 30`,
    quiz: {
      id: 'qm-alg-1',
      question: 'In f(x) = 3x + 7, how much does f(x) increase when x increases by 2?',
      options: ['3', '6', '7', '13'],
      correctIndex: 1,
      explanation: 'Slope m = 3 means every +1 in x adds +3, so +2 adds 3 × 2 = 6.',
    },
    interactiveEngineId: 'linear-regression',
  },
  {
    id: 'math-alg-quadratic',
    branch: 'algebra',
    branchLabel: 'Algebra',
    title: 'Quadratic Equations & Graphs',
    whyNeeded: 'Squared error loss (y − ŷ)² creates a U-shaped parabola (quadratic bowl) whose single bottom point is easy to optimize.',
    plainEnglish: 'A quadratic equation includes x² and traces a smooth U-shaped bowl (parabola). Because MSE squares errors, its cost curve forms a bowl whose single lowest point is the ideal model!',
    everydayExample: 'Throwing a ball upward traces a curved parabola; Polynomial Regression (degree 2) fits curved data.',
    formulaLatex: 'f(x) = ax^2 + bx + c, \\quad \\text{Vertex at } x^* = -\\frac{b}{2a}',
    symbols: [
      { symbol: 'a', meaning: 'Curvature (a > 0 opens upward like a bowl)' },
      { symbol: 'x^*', meaning: 'Vertex / minimum point when a > 0' },
    ],
    derivationSteps: [
      'Complete the square: a(x + b/2a)² + (c − b²/4a).',
      'Since (x + b/2a)² ≥ 0, minimum occurs when x + b/2a = 0 → x* = −b/(2a).',
    ],
    numericalExample: {
      problem: 'Find the minimum of cost parabola J(w) = w² − 6w + 10.',
      steps: [
        { label: 'Identify a, b, c', calculation: 'a = 1, b = -6, c = 10', meaning: 'a > 0 so parabola opens upward (convex bowl).' },
        { label: 'Find vertex w*', calculation: 'w* = -(-6) / (2 × 1) = 6 / 2 = 3', meaning: 'Minimum occurs at w = 3.' },
        { label: 'Evaluate J(3)', calculation: 'J(3) = 3² - 6(3) + 10 = 9 - 18 + 10 = 1', meaning: 'Lowest possible cost is 1.' },
      ],
      finalAnswer: 'Minimum at w* = 3 with J(3) = 1',
    },
    mlConnection: 'Convex quadratic cost functions guarantee Gradient Descent finds the single global minimum.',
    pythonCode: `a, b, c = 1, -6, 10
w_min = -b / (2 * a)
j_min = a * w_min**2 + b * w_min + c
print(f"Minimum at w={w_min}, Cost={j_min}")`,
    pythonOutput: `Minimum at w=3.0, Cost=1.0`,
    quiz: {
      id: 'qm-alg-2',
      question: 'Why does a > 0 in J(w) = aw² + bw + c matter in ML?',
      options: ['It guarantees an upward bowl with a global minimum', 'It makes accuracy zero', 'It turns classification into clustering', 'It removes outliers'],
      correctIndex: 0,
      explanation: 'a > 0 creates a convex bowl with a unique minimum vertex.',
    },
    interactiveEngineId: 'gradient-descent',
  },
  {
    id: 'math-alg-exp-log',
    branch: 'algebra',
    branchLabel: 'Algebra',
    title: 'Exponents, Logarithms & Summation Notation',
    whyNeeded: 'Exponents power Sigmoid/Gaussian curves; Logarithms power Log Loss, Entropy, and log-transforms; Summation Σ writes cost formulas cleanly.',
    plainEnglish: 'Exponents (e^x) grow rapidly, Logarithms (log) undo exponents and turn awkward multiplications into stable additions, and Sigma (Σ) simply means add up all listed values.',
    everydayExample: 'Log Loss turns tiny multiplied probabilities p₁×p₂×p₃ into summed log(p₁)+log(p₂)+log(p₃) so computers do not underflow to zero.',
    formulaLatex: '\\ln(a \\cdot b) = \\ln(a) + \\ln(b), \\quad \\sum_{i=1}^{n} x_i = x_1 + x_2 + \\dots + x_n',
    symbols: [
      { symbol: 'e^x', meaning: 'Natural exponential (e ≈ 2.71828)' },
      { symbol: '\\ln(x)', meaning: 'Natural logarithm (inverse of e^x)' },
      { symbol: '\\sum_{i=1}^n', meaning: 'Sum elements from index 1 through n' },
    ],
    derivationSteps: [
      'If e^y = x, then by definition ln(x) = y.',
      'Products become sums: ln(p₁ · p₂) = ln(p₁) + ln(p₂).',
      'As probability p → 0, −ln(p) → +∞ (heavy penalty for confident wrong predictions!).',
    ],
    numericalExample: {
      problem: 'Compute Σᵢ₌₁³ xᵢ for [2, 5, 8] and evaluate −ln(0.9) vs −ln(0.1).',
      steps: [
        { label: 'Evaluate Summation', calculation: 'Σ xᵢ = 2 + 5 + 8 = 15', meaning: 'Total sum across 3 samples.' },
        { label: 'Confident Right (−ln 0.9)', calculation: '-ln(0.9) = 0.1054', meaning: 'Tiny penalty when model is right.' },
        { label: 'Confident Wrong (−ln 0.1)', calculation: '-ln(0.1) = 2.3026', meaning: '22× larger penalty when model is wrong!' },
      ],
      finalAnswer: 'Sum = 15 | −ln(0.9) = 0.1054 | −ln(0.1) = 2.3026',
    },
    mlConnection: 'Used in Sigmoid, Log Loss, Naive Bayes log-probabilities, Entropy, and MSE summations.',
    pythonCode: `import math
xs = [2, 5, 8]
print("Sum:", sum(xs))
print("-ln(0.9):", round(-math.log(0.9), 4), "| -ln(0.1):", round(-math.log(0.1), 4))`,
    pythonOutput: `Sum: 15
-ln(0.9): 0.1054 | -ln(0.1): 2.3026`,
    quiz: {
      id: 'qm-alg-3',
      question: 'Why do Naive Bayes and Logistic Regression use log probabilities?',
      options: ['Logs convert tiny products into stable sums', 'Logs always equal zero', 'Logs remove negative numbers', 'Logs only work on integers'],
      correctIndex: 0,
      explanation: 'Multiplying many small probabilities causes floating-point underflow; logs convert products into safe sums.',
    },
    interactiveEngineId: 'logistic-regression',
  },

  // ==================== 2. LINEAR ALGEBRA ====================
  {
    id: 'math-la-vectors-dot',
    branch: 'linear-algebra',
    branchLabel: 'Linear Algebra',
    title: 'Scalars, Vectors, Norms & Dot Product',
    whyNeeded: 'Every dataset row is a Vector, model weights form a Vector, and predictions/similarity rely on Dot Products and Vector Norms.',
    plainEnglish: 'A single number is a Scalar (5). A list of numbers is a Vector ([1200, 3]). The Dot Product multiplies two vectors element-by-element and sums them, while the Norm measures a vector’s length.',
    everydayExample: 'House vector x = [1200 sqft, 3 rooms], Weights w = [0.05, 4] -> Dot Product x·w = 1200(0.05) + 3(4) = 72.',
    formulaLatex: 'a \\cdot b = \\sum_{j=1}^{d} a_j b_j, \\quad \\|v\\|_2 = \\sqrt{\\sum_{j=1}^d v_j^2}, \\quad \\|v\\|_1 = \\sum_{j=1}^d |v_j|',
    symbols: [
      { symbol: 'a \\cdot b', meaning: 'Dot product (inner product)' },
      { symbol: '\\|v\\|_2', meaning: 'L2 Euclidean norm (Ridge penalty)' },
      { symbol: '\\|v\\|_1', meaning: 'L1 Manhattan norm (Lasso penalty)' },
    ],
    derivationSteps: [
      'Dot product equals ||a|| ||b|| cos(θ), measuring both magnitude and directional alignment.',
      'If a · b = 0 (and neither is zero), the vectors are Orthogonal (90° apart, zero overlap).',
      'L2 norm squares weights (shrinks smoothly); L1 norm sums absolute weights (drives weak weights to 0).',
    ],
    numericalExample: {
      problem: 'Given w = [3, -4] and x = [2, 1], compute w · x, L1 norm ||w||₁, and L2 norm ||w||₂.',
      steps: [
        { label: 'Dot Product w · x', calculation: '(3 × 2) + (-4 × 1) = 6 - 4 = 2', meaning: 'Linear model weighted score before bias.' },
        { label: 'L1 Norm ||w||₁', calculation: '|3| + |-4| = 3 + 4 = 7', meaning: 'Manhattan penalty used by Lasso.' },
        { label: 'L2 Norm ||w||₂', calculation: '√(3² + (-4)²) = √(9 + 16) = √25 = 5', meaning: 'Euclidean length used by Ridge & SVM margin.' },
      ],
      finalAnswer: 'w · x = 2, ||w||₁ = 7, ||w||₂ = 5',
    },
    mlConnection: 'Powers Ridge (L2), Lasso (L1), SVM margin width 2/||w||₂, and cosine similarity.',
    pythonCode: `import numpy as np
w = np.array([3, -4])
x = np.array([2, 1])
print("Dot:", np.dot(w, x), "| L1:", np.linalg.norm(w, 1), "| L2:", np.linalg.norm(w, 2))`,
    pythonOutput: `Dot: 2 | L1: 7.0 | L2: 5.0`,
    quiz: {
      id: 'qm-la-1',
      question: 'If two non-zero vectors u and v have dot product u · v = 0, what are they?',
      options: ['Identical', 'Orthogonal (perpendicular)', 'Parallel', 'Collinear'],
      correctIndex: 1,
      explanation: 'Since u · v = ||u|| ||v|| cos(θ) = 0, cos(θ) = 0 so θ = 90° (orthogonal).',
    },
  },
  {
    id: 'math-la-matrices',
    branch: 'linear-algebra',
    branchLabel: 'Linear Algebra',
    title: 'Matrices, Dimensions, Addition, Multiplication & Transpose',
    whyNeeded: 'An entire tabular dataset X is a 2D Matrix (n rows × d features). Matrix multiplication computes predictions for all n rows simultaneously.',
    plainEnglish: 'A Matrix is simply a 2D table of numbers (Rows × Columns). Transpose (Xᵀ) flips rows into columns, and multiplying A × B works whenever the column count of A matches the row count of B.',
    everydayExample: 'X (100 houses × 3 features) multiplied by weights w (3 × 1) outputs 100 predictions in one operation!',
    formulaLatex: 'C_{ij} = \\sum_{k=1}^{p} A_{ik} B_{kj}, \\quad (A^T)_{ji} = A_{ij}',
    symbols: [
      { symbol: 'A_{m\\times p} B_{p\\times n}', meaning: 'Produces matrix C of shape m × n' },
      { symbol: 'A^T', meaning: 'Transpose: flips rows and columns' },
    ],
    derivationSteps: [
      'Addition/Subtraction works element-by-element when shapes match identically.',
      'Matrix product C = AB sets entry (i, j) to the dot product of row i of A with column j of B.',
    ],
    numericalExample: {
      problem: 'Multiply A = [[1, 2], [3, 4]] (2×2) by B = [[5], [6]] (2×1), and find Aᵀ.',
      steps: [
        { label: 'Row 1 · Col 1', calculation: '1×5 + 2×6 = 5 + 12 = 17', meaning: 'First output entry.' },
        { label: 'Row 2 · Col 1', calculation: '3×5 + 4×6 = 15 + 24 = 39', meaning: 'Second output entry.' },
        { label: 'Transpose Aᵀ', calculation: '[[1, 3], [2, 4]]', meaning: 'Columns of A become rows of Aᵀ.' },
      ],
      finalAnswer: 'A × B = [[17], [39]],  Aᵀ = [[1, 3], [2, 4]]',
    },
    mlConnection: 'Used in OLS Normal Equation (XᵀX)⁻¹Xᵀy and Covariance Matrix (1/(n-1)) X_cᵀ X_c.',
    pythonCode: `import numpy as np
A = np.array([[1, 2], [3, 4]])
B = np.array([[5], [6]])
print("A @ B:", (A @ B).tolist())
print("A.T:", A.T.tolist())`,
    pythonOutput: `A @ B: [[17], [39]]
A.T: [[1, 3], [2, 4]]`,
    quiz: {
      id: 'qm-la-2',
      question: 'If matrix X has shape (50, 4) and matrix W has shape (4, 1), what is the shape of X @ W?',
      options: ['(4, 50)', '(50, 1)', '(4, 4)', 'Invalid multiplication'],
      correctIndex: 1,
      explanation: '(50 × 4) multiplied by (4 × 1) yields (50 × 1).',
    },
  },
  {
    id: 'math-la-inverse-det-rank',
    branch: 'linear-algebra',
    branchLabel: 'Linear Algebra',
    title: 'Identity, Inverse, Determinant, Rank & Orthogonality',
    whyNeeded: 'Solving Multiple Linear Regression β = (XᵀX)⁻¹Xᵀy requires inverting XᵀX. Determinant = 0 (low Rank) warns of multicollinearity!',
    plainEnglish: 'The Identity matrix I acts like the number "1" (I × A = A), and the Inverse (A⁻¹) acts like "1/A". If redundant columns make the Determinant zero, no inverse exists until Ridge fixes it!',
    everydayExample: 'Having both Temperature_C and Temperature_F in your dataset makes columns linearly dependent -> low Rank -> det(XᵀX) ≈ 0 -> Ridge regularization saves the inverse!',
    formulaLatex: 'A A^{-1} = I, \\quad \\det\\begin{pmatrix} a & b \\\\ c & d \\end{pmatrix} = ad - bc, \\quad A^{-1} = \\frac{1}{ad-bc}\\begin{pmatrix} d & -b \\\\ -c & a \\end{pmatrix}',
    symbols: [
      { symbol: 'I', meaning: 'Identity matrix (1s on diagonal, 0s elsewhere)' },
      { symbol: '\\det(A)', meaning: 'Area/volume scaling factor; 0 means singular (non-invertible)' },
      { symbol: '\\text{rank}(A)', meaning: 'Number of truly independent columns' },
    ],
    derivationSteps: [
      'If two columns carry redundant linear info, rank < d and det(XᵀX) = 0.',
      'Adding Ridge λI ensures all diagonal pivots stay positive so (XᵀX + λI)⁻¹ always exists.',
    ],
    numericalExample: {
      problem: 'Compute det(A) and A⁻¹ for A = [[4, 2], [1, 3]].',
      steps: [
        { label: 'Determinant', calculation: 'det(A) = (4 × 3) − (2 × 1) = 12 − 2 = 10', meaning: 'Since 10 ≠ 0, A has full Rank 2 and is invertible.' },
        { label: 'Inverse A⁻¹', calculation: '(1/10) × [[3, -2], [-1, 4]] = [[0.3, -0.2], [-0.1, 0.4]]', meaning: 'Multiply A × A⁻¹ to verify it equals I.' },
      ],
      finalAnswer: 'det(A) = 10,  A⁻¹ = [[0.3, -0.2], [-0.1, 0.4]]',
    },
    mlConnection: 'Explains why multicollinearity breaks OLS and why Ridge adds λI to restore invertibility.',
    pythonCode: `import numpy as np
A = np.array([[4, 2], [1, 3]])
print("Det:", round(np.linalg.det(A), 2))
print("Rank:", np.linalg.matrix_rank(A))
print("Inv:\n", np.linalg.inv(A))`,
    pythonOutput: `Det: 10.0
Rank: 2
Inv:
 [[ 0.3 -0.2]
 [-0.1  0.4]]`,
    quiz: {
      id: 'qm-la-3',
      question: 'When does a square matrix have NO inverse (singular)?',
      options: ['When its determinant equals 0', 'When its determinant equals 10', 'When it is symmetric', 'When it is an Identity matrix'],
      correctIndex: 0,
      explanation: 'Inverting requires dividing by det(A); if det(A) = 0, the matrix is singular.',
    },
  },
  {
    id: 'math-la-eigen-cov-svd',
    branch: 'linear-algebra',
    branchLabel: 'Linear Algebra',
    title: 'Eigenvalues, Eigenvectors, Covariance Matrix & SVD',
    whyNeeded: 'PCA, LDA, and SVD all find special directions (Eigenvectors) where data stretches cleanly, scaled by Eigenvalues (variance).',
    plainEnglish: 'Usually multiplying by a matrix both rotates and stretches a vector. An Eigenvector is a special direction that does not rotate at all — it only stretches by its Eigenvalue λ, which PCA uses to find maximum-variance axes.',
    everydayExample: 'Looking at a tilted rugby ball of data points: the longest axis is Eigenvector 1 (biggest λ₁), perpendicular axis is Eigenvector 2.',
    formulaLatex: '\\Sigma v = \\lambda v, \\quad X = U S V^T \\;\\text{(SVD)}',
    symbols: [
      { symbol: '\\Sigma', meaning: 'Covariance matrix (1/(n-1)) X_cᵀ X_c' },
      { symbol: '\\lambda', meaning: 'Eigenvalue (variance along eigenvector direction)' },
      { symbol: 'U S V^T', meaning: 'Singular Value Decomposition into orthogonal rotations U, V and scale S' },
    ],
    derivationSteps: [
      'Solve characteristic equation det(Σ − λI) = 0 for eigenvalues λ.',
      'Plug each λ back into (Σ − λI)v = 0 to solve unit eigenvector v.',
      'SVD decomposes ANY m×n matrix X directly into U S Vᵀ without needing to square XᵀX.',
    ],
    numericalExample: {
      problem: 'For diagonal covariance Σ = [[5, 0], [0, 2]], find eigenvalues and variance ratio of PC1.',
      steps: [
        { label: 'Solve det(Σ − λI) = 0', calculation: '(5 − λ)(2 − λ) = 0 → λ₁ = 5, λ₂ = 2', meaning: 'Diagonal entries are the eigenvalues when features are uncorrelated.' },
        { label: 'Explained Variance Ratio', calculation: 'λ₁ / (λ₁ + λ₂) = 5 / (5 + 2) = 5 / 7 = 71.4%', meaning: 'PC1 captures 71.4% of total spread.' },
      ],
      finalAnswer: 'λ₁ = 5 (71.4%), λ₂ = 2 (28.6%)',
    },
    mlConnection: 'Core mathematical engine behind PCA, Kernel PCA, LDA, and SVD dimensionality reduction.',
    pythonCode: `import numpy as np
Sigma = np.array([[5.0, 0.0], [0.0, 2.0]])
vals, vecs = np.linalg.eig(Sigma)
print("Eigenvalues:", vals.tolist())
print("Variance Ratio:", (vals / vals.sum()).round(4).tolist())`,
    pythonOutput: `Eigenvalues: [5.0, 2.0]
Variance Ratio: [0.7143, 0.2857]`,
    quiz: {
      id: 'qm-la-4',
      question: 'In PCA, what does the largest Eigenvalue λ₁ represent?',
      options: ['Mean of X', 'Maximum variance captured along the 1st Principal Component', 'Number of rows', 'Minimum error'],
      correctIndex: 1,
      explanation: 'Each eigenvalue equals the variance of the data projected onto its corresponding eigenvector.',
    },
    interactiveEngineId: 'pca',
  },

  // ==================== 3. CALCULUS ====================
  {
    id: 'math-calc-limits-derivatives',
    branch: 'calculus',
    branchLabel: 'Calculus',
    title: 'Limits, Continuity, Derivatives & Differentiation Rules',
    whyNeeded: 'Derivatives measure instantaneous slope of the Cost Function so an optimizer knows which way is downhill.',
    plainEnglish: 'In plain terms, a Derivative asks: "If I nudge weight w slightly upward, how much does the Cost go up or down?" Wherever the derivative hits zero sits the flat bottom of the cost valley.',
    everydayExample: 'Speedometer reading at an exact instant is the derivative of distance with respect to time.',
    formulaLatex: 'f\'(x) = \\lim_{h \\to 0} \\frac{f(x+h) - f(x)}{h}, \\quad \\frac{d}{dx}(x^n) = n x^{n-1}',
    symbols: [
      { symbol: 'f\'(x)', meaning: 'Instantaneous rate of change (slope of tangent)' },
      { symbol: '\\lim_{h\\to 0}', meaning: 'Approaching infinitesimally close step h' },
    ],
    derivationSteps: [
      'Power rule: d/dx(xⁿ) = n·xⁿ⁻¹.',
      'Sum rule: d/dx(f + g) = f\' + g\'.',
      'Constant rule: d/dx(c) = 0.',
    ],
    numericalExample: {
      problem: 'Differentiate J(w) = 3w² − 12w + 5 and find w where slope = 0.',
      steps: [
        { label: 'Apply Power & Constant Rules', calculation: 'J\'(w) = 3(2w) − 12(1) + 0 = 6w − 12', meaning: 'Slope formula at any weight w.' },
        { label: 'Set Derivative = 0', calculation: '6w − 12 = 0 → w = 2', meaning: 'Cost stops decreasing and hits minimum at w = 2.' },
      ],
      finalAnswer: 'J\'(w) = 6w − 12,  Minimum at w = 2',
    },
    mlConnection: 'Used to derive OLS normal equations (∂MSE/∂m = 0) and Gradient Descent updates.',
    pythonCode: `# Numerical derivative check at w = 4 for J(w) = 3w^2 - 12w + 5
J = lambda w: 3*w**2 - 12*w + 5
h = 1e-6
w = 4.0
approx_deriv = (J(w + h) - J(w)) / h
print("Exact 6w-12:", 6*w - 12, "| Numerical:", round(approx_deriv, 4))`,
    pythonOutput: `Exact 6w-12: 12.0 | Numerical: 12.0`,
    quiz: {
      id: 'qm-calc-1',
      question: 'At a smooth minimum of a convex cost curve J(w), what is J\'(w)?',
      options: ['Infinity', '1', '0', '-1'],
      correctIndex: 2,
      explanation: 'At the bottom of a smooth valley, the tangent line is flat, so derivative = 0.',
    },
  },
  {
    id: 'math-calc-chain-partial-grad',
    branch: 'calculus',
    branchLabel: 'Calculus',
    title: 'Chain Rule, Partial Derivatives, Gradients & Gradient Descent',
    whyNeeded: 'Models have many weights (w₁, w₂, b) and composed functions like Sigmoid(wx+b). Partial derivatives + Chain Rule compute the exact Gradient vector.',
    plainEnglish: 'With multiple weights, differentiating one weight while holding the others fixed is a Partial Derivative. Stacking them gives the Gradient vector, and the Chain Rule differentiates nested steps like Loss → Sigmoid → wx+b.',
    everydayExample: 'Standing on a misty mountain: the Gradient points steepest uphill; taking −Gradient steps walks you smoothly to the valley (Local/Global Minima).',
    formulaLatex: '\\nabla J(w) = \\begin{bmatrix} \\frac{\\partial J}{\\partial w_1} \\\\ \\frac{\\partial J}{\\partial w_2} \\end{bmatrix}, \\quad \\frac{dz}{dx} = \\frac{dz}{dy} \\cdot \\frac{dy}{dx}, \\quad w_{t+1} = w_t - \\alpha \\nabla J(w_t)',
    symbols: [
      { symbol: '\\frac{\\partial J}{\\partial w_1}', meaning: 'Partial derivative holding other weights fixed' },
      { symbol: '\\nabla J', meaning: 'Gradient vector of all partial derivatives' },
      { symbol: '\\alpha', meaning: 'Learning rate hyperparameter' },
    ],
    derivationSteps: [
      'Compute partial derivative wrt each parameter independently.',
      'For nested prediction ŷ = g(z) where z = wx + b, Chain Rule multiplies ∂L/∂z = (∂L/∂ŷ)(∂ŷ/∂z).',
      'Local vs Global Minima: Convex losses (OLS, Ridge, Logistic, Linear SVM) have 1 global minimum.',
    ],
    numericalExample: {
      problem: 'Cost J(w₁, w₂) = w₁² + 2w₂². Start at (3, 2), learning rate α = 0.2. Compute 1 step.',
      steps: [
        { label: 'Partial Derivatives', calculation: '∂J/∂w₁ = 2w₁ = 6,  ∂J/∂w₂ = 4w₂ = 8', meaning: 'Gradient vector ∇J = [6, 8].' },
        { label: 'Update Parameters', calculation: 'w₁_new = 3 − 0.2(6) = 1.8,  w₂_new = 2 − 0.2(8) = 0.4', meaning: 'Both weights move directly toward (0, 0) minimum.' },
      ],
      finalAnswer: '∇J(3, 2) = [6, 8] → New weights = [1.8, 0.4]',
    },
    mlConnection: 'Powers Gradient Descent, SGDClassifier, LogisticRegression, and Gradient Boosting.',
    pythonCode: `w1, w2, alpha = 3.0, 2.0, 0.2
g1, g2 = 2 * w1, 4 * w2
w1_new, w2_new = w1 - alpha * g1, w2 - alpha * g2
print(f"Gradient: [{g1}, {g2}] -> New: [{w1_new}, {w2_new}]")`,
    pythonOutput: `Gradient: [6.0, 8.0] -> New: [1.8, 0.4]`,
    quiz: {
      id: 'qm-calc-2',
      question: 'Why do we subtract α · ∇J(w) instead of adding it during Gradient Descent?',
      options: ['Gradient points uphill; subtracting moves downhill to minimize cost', 'Addition causes syntax errors', 'Subtraction makes α = 0', 'To maximize loss'],
      correctIndex: 0,
      explanation: '∇J points in the direction of steepest ascent, so −∇J steps toward the minimum.',
    },
    interactiveEngineId: 'gradient-descent',
  },

  // ==================== 4. PROBABILITY ====================
  {
    id: 'math-prob-foundations-bayes',
    branch: 'probability',
    branchLabel: 'Probability',
    title: 'Sample Space, Conditional Probability, Independence & Bayes’ Theorem',
    whyNeeded: 'Classification models estimate P(Class | Features). Bayes’ Theorem turns observable feature likelihoods into posterior class probabilities.',
    plainEnglish: 'Sample Space lists every possible outcome. Conditional Probability P(A|B) asks: "Given that B already happened, what is the updated chance of A?" Bayes’ Theorem flips P(B|A) into P(A|B) to power Naive Bayes!',
    everydayExample: 'Knowing an email contains the word "Prize" (B) raises the conditional probability that it is Spam (A).',
    formulaLatex: 'P(A|B) = \\frac{P(B|A) \\cdot P(A)}{P(B)}, \\quad P(A \\cap B) = P(A)P(B) \\text{ if independent}',
    symbols: [
      { symbol: 'P(A)', meaning: 'Prior probability before seeing evidence B' },
      { symbol: 'P(B|A)', meaning: 'Likelihood of seeing feature B when class is A' },
      { symbol: 'P(A|B)', meaning: 'Posterior probability after observing evidence B' },
    ],
    derivationSteps: [
      'From conditional probability definition: P(A ∩ B) = P(A|B)P(B) = P(B|A)P(A).',
      'Divide both sides by P(B) to get Bayes’ Theorem: P(A|B) = P(B|A)P(A) / P(B).',
    ],
    numericalExample: {
      problem: '20% emails are Spam. 75% of Spam contains "Offer", while 10% of Normal emails contain "Offer". Find P(Spam | "Offer").',
      steps: [
        { label: 'Prior & Likelihoods', calculation: 'P(Spam)=0.2, P(Ham)=0.8, P(Offer|Spam)=0.75, P(Offer|Ham)=0.10', meaning: 'Known historical rates.' },
        { label: 'Total Evidence P(Offer)', calculation: 'P(Offer) = 0.75(0.2) + 0.10(0.8) = 0.15 + 0.08 = 0.23', meaning: '23% of all emails contain "Offer".' },
        { label: 'Posterior P(Spam | Offer)', calculation: '(0.75 × 0.20) / 0.23 = 0.15 / 0.23 = 0.6522', meaning: 'Seeing "Offer" jumps Spam chance from 20% to 65.2%!' },
      ],
      finalAnswer: 'P(Spam | "Offer") = 65.22%',
    },
    mlConnection: 'Direct mathematical foundation of Naive Bayes, Gaussian Mixture Models, and probabilistic classifiers.',
    pythonCode: `p_spam, p_ham = 0.20, 0.80
p_offer_spam, p_offer_ham = 0.75, 0.10
p_offer = p_offer_spam * p_spam + p_offer_ham * p_ham
posterior = (p_offer_spam * p_spam) / p_offer
print(f"P(Spam | Offer) = {posterior:.4f} ({posterior*100:.2f}%)")`,
    pythonOutput: `P(Spam | Offer) = 0.6522 (65.22%)`,
    quiz: {
      id: 'qm-prob-1',
      question: 'In Bayes’ Theorem P(A|B) = P(B|A)P(A) / P(B), what is P(A) called?',
      options: ['Posterior', 'Prior', 'Residual', 'Gradient'],
      correctIndex: 1,
      explanation: 'P(A) is the Prior belief before observing evidence B.',
    },
  },
  {
    id: 'math-prob-expected-distributions',
    branch: 'probability',
    branchLabel: 'Probability',
    title: 'Random Variables, Probability Distributions, Expected Value & Variance',
    whyNeeded: 'Gaussian Naive Bayes assumes feature likelihoods follow a Normal distribution; Expected Value E[X] formalizes average loss across samples.',
    plainEnglish: 'Expected Value E[X] is the probability-weighted long-run average of an uncertain variable, while Variance tells you how widely values scatter away from that average.',
    everydayExample: 'Rolling a fair die has Expected Value E[X] = 3.5 even though you never roll 3.5 on one throw.',
    formulaLatex: 'E[X] = \\sum x_i P(x_i), \\quad \\text{Var}(X) = E[(X - E[X])^2]',
    symbols: [
      { symbol: 'E[X]', meaning: 'Expected (long-run mean) value' },
      { symbol: '\\text{Var}(X)', meaning: 'Expected squared deviation from the mean' },
    ],
    derivationSteps: [
      'Sum each value multiplied by its probability weight.',
      'Variance shortcut: Var(X) = E[X²] − (E[X])².',
    ],
    numericalExample: {
      problem: 'A model gives +10 reward (prob 0.7) and −5 penalty (prob 0.3). Find E[X] and Var(X).',
      steps: [
        { label: 'Expected Value E[X]', calculation: '10(0.7) + (−5)(0.3) = 7.0 − 1.5 = 5.5', meaning: 'Long-run average reward per trial is +5.5.' },
        { label: 'Variance Var(X)', calculation: '0.7(10 − 5.5)² + 0.3(−5 − 5.5)² = 0.7(20.25) + 0.3(110.25) = 47.25', meaning: 'Spread around average reward.' },
      ],
      finalAnswer: 'E[X] = 5.5,  Var(X) = 47.25',
    },
    mlConnection: 'Used in Gaussian Naive Bayes, Expectation-Maximization (GMM), and Reinforcement Learning expected discounted returns.',
    pythonCode: `vals = [10, -5]
probs = [0.7, 0.3]
ex = sum(v * p for v, p in zip(vals, probs))
var = sum(p * (v - ex)**2 for v, p in zip(vals, probs))
print(f"E[X] = {ex}, Var(X) = {var:.2f}")`,
    pythonOutput: `E[X] = 5.5, Var(X) = 47.25`,
    quiz: {
      id: 'qm-prob-2',
      question: 'Which identity correctly computes Variance of random variable X?',
      options: ['E[X] + E[X²]', 'E[X²] − (E[X])²', 'E[X] / n', '1 − E[X]'],
      correctIndex: 1,
      explanation: 'Var(X) = E[(X − μ)²] simplifies algebraically to E[X²] − (E[X])².',
    },
  },

  // ==================== 5. STATISTICS ====================
  {
    id: 'math-stat-central-spread',
    branch: 'statistics',
    branchLabel: 'Statistics',
    title: 'Population vs Sample, Mean, Median, Mode, Variance, Std Dev & IQR',
    whyNeeded: 'Descriptive statistics summarize every dataset column, guide outlier detection (IQR), and compute StandardScaler z-scores.',
    plainEnglish: 'Population is the entire group; Sample is the subset we collect. Mean is the arithmetic average, Median is the outlier-safe middle value, Mode is the most common value, and Std Dev measures typical spread.',
    everydayExample: 'Median house price stays realistic even if one billionaire mansion sits in the neighborhood.',
    formulaLatex: '\\bar{x} = \\frac{1}{n}\\sum x_i, \\quad s^2 = \\frac{1}{n-1}\\sum (x_i - \\bar{x})^2, \\quad \\text{IQR} = Q_3 - Q_1',
    symbols: [
      { symbol: 's^2, s', meaning: 'Sample variance and sample standard deviation (uses n−1 Bessel correction)' },
      { symbol: 'Q_1, Q_3', meaning: '25th and 75th percentiles' },
    ],
    derivationSteps: [
      'Sample variance divides by n − 1 instead of n because 1 degree of freedom was spent estimating x̄.',
      'Standard deviation s = √s² restores the original units of the data.',
    ],
    numericalExample: {
      problem: 'For sample [10, 12, 14, 16, 18], compute Mean, Median, Sample Variance, and Std Dev.',
      steps: [
        { label: 'Mean & Median', calculation: 'Mean = (10+12+14+16+18)/5 = 14,  Median = 14', meaning: 'Symmetric data has Mean = Median.' },
        { label: 'Squared Deviations', calculation: '(-4)² + (-2)² + 0² + 2² + 4² = 16+4+0+4+16 = 40', meaning: 'Sum of squared distances from mean.' },
        { label: 'Sample Variance & Std', calculation: 's² = 40 / (5 − 1) = 10,  s = √10 = 3.1623', meaning: 'Typical spread around 14 is ~3.16.' },
      ],
      finalAnswer: 'Mean = 14, Median = 14, s² = 10, s = 3.1623',
    },
    mlConnection: 'StandardScaler uses mean and std; RobustScaler uses median and IQR; Imputers use mean, median, or mode.',
    pythonCode: `import numpy as np
x = np.array([10, 12, 14, 16, 18])
print("Mean:", x.mean(), "| Median:", np.median(x), "| Sample Std:", round(x.std(ddof=1), 4))`,
    pythonOutput: `Mean: 14.0 | Median: 14.0 | Sample Std: 3.1623`,
    quiz: {
      id: 'qm-stat-1',
      question: 'Why does sample variance divide by (n − 1) rather than n?',
      options: ['Bessel correction makes sample variance an unbiased estimator of population variance', 'To make variance smaller', 'Python requires n-1', 'Only for categorical data'],
      correctIndex: 0,
      explanation: 'Dividing by n − 1 corrects the slight downward bias from using the sample mean instead of the true population mean.',
    },
  },
  {
    id: 'math-stat-cov-corr',
    branch: 'statistics',
    branchLabel: 'Statistics',
    title: 'Covariance, Correlation, Distributions & Hypothesis Testing (P-Value)',
    whyNeeded: 'Covariance builds PCA; Correlation spots multicollinearity and useful predictors; Hypothesis Testing & P-Values test statistical significance.',
    plainEnglish: 'Covariance tells you whether two columns rise together or move in opposite directions. Correlation scales that relationship neatly between -1 and +1, while the P-value tests whether a pattern is real or lucky chance.',
    everydayExample: 'Correlation r = +0.92 between Study Hours and Exam Score; p-value < 0.05 confirms it is not a coincidence.',
    formulaLatex: '\\text{Cov}(X,Y) = \\frac{1}{n-1}\\sum (x_i - \\bar{x})(y_i - \\bar{y}), \\quad r = \\frac{\\text{Cov}(X,Y)}{s_X s_Y}',
    symbols: [
      { symbol: 'r', meaning: 'Pearson correlation coefficient in [−1, +1]' },
      { symbol: 'p\\text{-value}', meaning: 'Probability of seeing such extreme data if Null Hypothesis H₀ were true' },
    ],
    derivationSteps: [
      'Dividing Covariance by s_X · s_Y removes units (cm vs kg), bounding correlation strictly to [−1, +1].',
      'Normal Distribution (bell curve): 68%-95%-99.7% rule within 1, 2, 3 std devs.',
      'Binomial models k successes in n trials; Poisson models rare event counts per interval.',
    ],
    numericalExample: {
      problem: 'Given Cov(X, Y) = 18, s_X = 3, s_Y = 6, calculate Pearson Correlation r.',
      steps: [
        { label: 'Compute Denominator', calculation: 's_X × s_Y = 3 × 6 = 18', meaning: 'Product of individual standard deviations.' },
        { label: 'Divide Covariance', calculation: 'r = 18 / 18 = +1.0', meaning: 'Perfect positive linear relationship!' },
      ],
      finalAnswer: 'Pearson r = +1.00',
    },
    mlConnection: 'Drives Correlation Heatmaps, Feature Selection (ANOVA F-test, Chi-Square), PCA, and Linear Regression.',
    pythonCode: `import numpy as np
x = np.array([1, 2, 3, 4])
y = np.array([2, 4, 6, 8])
print("Correlation:", np.corrcoef(x, y)[0, 1])`,
    pythonOutput: `Correlation: 1.0`,
    quiz: {
      id: 'qm-stat-2',
      question: 'What is the valid range of Pearson Correlation r?',
      options: ['0 to 100', '-1 to +1', '0 to +∞', '-∞ to +∞'],
      correctIndex: 1,
      explanation: 'Pearson r is normalized between -1 (perfect negative) and +1 (perfect positive).',
    },
  },

  // ==================== 6. INFORMATION THEORY ====================
  {
    id: 'math-info-entropy-gini',
    branch: 'information-theory',
    branchLabel: 'Information Theory',
    title: 'Entropy, Information Gain, Gini Impurity, Cross-Entropy & KL Divergence',
    whyNeeded: 'Decision Trees and Random Forests split nodes using Gini Impurity or Entropy (Information Gain); Classification optimizes Cross-Entropy; t-SNE/UMAP minimize KL Divergence.',
    plainEnglish: 'Entropy and Gini both measure class mixing or disorder. A 50/50 split has maximum impurity (Entropy = 1, Gini = 0.5), whereas a 100% pure group has 0 impurity — Decision Trees pick splits that reduce this impurity the most.',
    everydayExample: 'A basket of 10 apples has 0 impurity; a basket of 5 apples + 5 oranges has maximum impurity.',
    formulaLatex: 'H(S) = -\\sum_{k} p_k \\log_2 p_k, \\quad \\text{Gini}(S) = 1 - \\sum_{k} p_k^2, \\quad D_{KL}(P \\| Q) = \\sum P(x) \\ln\\frac{P(x)}{Q(x)}',
    symbols: [
      { symbol: 'H(S)', meaning: 'Shannon Entropy (bits of surprise/disorder)' },
      { symbol: '\\text{IG}', meaning: 'Information Gain = Parent Entropy − Weighted Child Entropy' },
      { symbol: 'D_{KL}', meaning: 'Kullback–Leibler divergence measuring distance between two probability distributions' },
    ],
    derivationSteps: [
      'Information of rare event p: I(p) = −log₂(p).',
      'Entropy = Expected Information: H(S) = Σ p_k (−log₂ p_k).',
      'Cross-Entropy H(P, Q) = −Σ P(x) log Q(x) = H(P) + D_KL(P || Q).',
    ],
    numericalExample: {
      problem: 'Node S has 6 Positive and 2 Negative samples (total 8). Compute Gini(S) and Entropy H(S).',
      steps: [
        { label: 'Class Proportions', calculation: 'p₊ = 6/8 = 0.75,  p₋ = 2/8 = 0.25', meaning: '75% positive, 25% negative.' },
        { label: 'Gini Impurity', calculation: 'Gini = 1 − (0.75² + 0.25²) = 1 − (0.5625 + 0.0625) = 0.375', meaning: 'Moderate impurity.' },
        { label: 'Shannon Entropy', calculation: 'H = −[0.75 log₂(0.75) + 0.25 log₂(0.25)] = −[0.75(−0.415) + 0.25(−2)] = 0.8113 bits', meaning: '0.8113 bits of uncertainty.' },
      ],
      finalAnswer: 'Gini(S) = 0.375,  Entropy H(S) = 0.8113 bits',
    },
    mlConnection: 'Powers Decision Trees, Random Forests, Extra Trees, Logistic Regression Log Loss, and t-SNE.',
    pythonCode: `import math
p1, p0 = 6/8, 2/8
gini = 1 - (p1**2 + p0**2)
entropy = -(p1 * math.log2(p1) + p0 * math.log2(p0))
print(f"Gini: {gini:.4f}, Entropy: {entropy:.4f} bits")`,
    pythonOutput: `Gini: 0.3750, Entropy: 0.8113 bits`,
    quiz: {
      id: 'qm-info-1',
      question: 'For a binary node with 100% Class A and 0% Class B, what are Gini and Entropy?',
      options: ['Gini = 0.5, Entropy = 1.0', 'Gini = 0, Entropy = 0', 'Gini = 1, Entropy = 1', 'Gini = 0.25, Entropy = 0.5'],
      correctIndex: 1,
      explanation: 'A pure node has zero uncertainty: Gini = 1 - 1² = 0, Entropy = -1·log₂(1) = 0.',
    },
    interactiveEngineId: 'decision-tree-gini',
  },
];
